"""
The towers: one network per modality, each ending in an L2-normalised vector of size d (config.proj_dim).
The text tower is tiny-bert itself; the image and audio towers reuse tiny-bert's EBlock / norm layers.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from tiny_bert import ModelConfig as BertConfig
from tiny_bert import TinyBERT
from tiny_bert.block import EBlock
from tiny_bert.norm import build_norm


def make_proj(width, d):
    """width -> d without bias, orthogonal at the start: it keeps the angles of the pre-trained vectors."""
    if not d:
        return nn.Identity()
    proj = nn.Linear(width, d, bias=False)
    nn.init.orthogonal_(proj.weight)
    return proj


def pool_mean(X, keep):
    """Mean of the kept vectors: (b, n, e), (b, n) -> (b, e)."""
    w = keep.unsqueeze(-1).to(X.dtype)
    return (X * w).sum(1) / w.sum(1).clamp(min=1)


class TextTower(nn.Module):
    """
        tiny-bert -> pool (mean of the real tokens, or [CLS]) -> proj -> L2 norm.

        Tensor          Type            Shape
        ===========================================================================
        idx             long            (b, s)          [CLS] text [SEP], padded with [PAD]
        ---------------------------------------------------------------------------
        output          float           (b, d)          L2-normalised
        ===========================================================================
    """

    def __init__(self, bert_config, config):
        super().__init__()
        self.how = config.pool
        self.bert = TinyBERT(bert_config)
        self.proj = make_proj(bert_config.n_embd, config.proj_dim)

    def forward(self, idx):
        H = self.bert.encode(idx)  # (b, s, e)
        return F.normalize(self.proj(self.bert.pool(idx, H, self.how)), dim=-1)


class Encoder(nn.Module):
    """
        The body shared by the image and audio towers: tiny-bert EBlocks over a set of patch tokens
        (positions are already added to the tokens, so attention uses no RoPE), final norm, mean pool, proj, L2 norm.

        Tensor          Type            Shape
        ===========================================================================
        X               float           (b, n, e)       patch tokens + position vectors
        keep            bool            (b, n)          real patches (False = padding)
        ---------------------------------------------------------------------------
        output          float           (b, d)          L2-normalised
        ===========================================================================
    """

    def __init__(self, config):
        super().__init__()
        self.block_config = BertConfig(vocab_size=1, n_layer=config.enc_layer, n_embd=config.enc_embd,
                                       n_head=config.enc_head, drop_rate=config.enc_drop_rate, pos_encoding="learned")
        self.drop = nn.Dropout(config.enc_drop_rate)
        self.h = nn.ModuleList([EBlock(self.block_config, None, use_positions=False) for _ in range(config.enc_layer)])
        self.ln_f = build_norm(self.block_config)
        self.proj = None
        self.apply(self._init_weights)
        for name, p in self.named_parameters():  # scaled init of residual projections (GPT-2)
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.enc_layer))
        self.proj = make_proj(config.enc_embd, config.proj_dim)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, X, keep):
        X = self.drop(X)
        for block in self.h:
            X = block(X, keep)
        return F.normalize(self.proj(pool_mean(self.ln_f(X), keep)), dim=-1)


class ImageTower(nn.Module):
    """
        A tiny Vision Transformer: the image cut into patch_size x patch_size patches, each one a token
        (a linear map of its pixels + a learned position vector), tiny-bert EBlocks, mean of the patch vectors.

            96 x 96 pixels, 12 x 12 patches -> 8 x 8 = 64 tokens

        Tensor          Type            Shape
        ===========================================================================
        images          float           (b, 3, H, W)    normalised pixels (data.normalize_images)
        ---------------------------------------------------------------------------
        output          float           (b, d)          L2-normalised
        ===========================================================================
    """

    def __init__(self, config):
        super().__init__()
        n = (config.image_size // config.patch_size) ** 2
        self.patch = nn.Conv2d(3, config.enc_embd, config.patch_size, stride=config.patch_size)
        nn.init.normal_(self.patch.weight, std=0.02), nn.init.zeros_(self.patch.bias)
        self.pos = nn.Parameter(torch.randn(1, n, config.enc_embd) * 0.02)
        self.encoder = Encoder(config)

    def forward(self, images):
        X = self.patch(images).flatten(2).transpose(1, 2) + self.pos  # (b, n, e)
        keep = torch.ones(X.shape[:2], dtype=torch.bool, device=X.device)
        return self.encoder(X, keep)
