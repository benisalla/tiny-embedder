import inspect
import math

import torch
from torch import nn

from tiny_embedder.audio import AudioTower, LogMel
from tiny_embedder.loss import info_nce
from tiny_embedder.towers import ImageTower, TextTower


class EmbeddingModel(nn.Module):
    """
    What the three embedders share: a text tower (tiny-bert), a learnable temperature, the optimizer setup.
    Every model returns (logits, loss) so tiny-bert's training loop can run it.

        scale = exp(log_scale) = 1 / temperature, at most 100
    """

    def __init__(self, config, bert_config):
        super().__init__()
        self.config, self.bert_config = config, bert_config
        self.text = TextTower(bert_config, config)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / config.temperature)),
                                      requires_grad=config.learn_temperature)

    @property
    def scale(self):
        return self.log_scale.exp().clamp(max=100.0)

    def encode_text(self, idx):
        return self.text(idx)

    def get_num_params(self, part=None):
        module = getattr(self, part) if part else self
        return sum(p.numel() for p in module.parameters())

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        nodecay = [p for p in params if p.dim() < 2]  # biases, norms, the temperature
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": nodecay, "weight_decay": 0.0}]
        fused = "fused" in inspect.signature(torch.optim.AdamW).parameters and device_type == "cuda"
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **(dict(fused=True) if fused else {}))


class TextModel(EmbeddingModel):
    """
        Bi-encoder: queries and passages go through the SAME text tower. In-batch negatives + one hard negative
        passage per query (BM25 for MS MARCO, another paragraph of the same article for SQuAD).

        Tensor          Type            Shape
        ===========================================================================
        q               long            (b, sq)         queries
        d               long            (b, sd)         their positive passages
        neg             long            (b, sn)         optional hard negatives
        groups          long            (b,)            optional: passage id (same passage = not a negative)
        ---------------------------------------------------------------------------
        logits          float           (b, 2b)         query i vs every passage of the batch
        loss            float           ()
        ===========================================================================
    """

    def forward(self, q, d, neg=None, groups=None):
        A, B = self.text(q), self.text(d)
        N = self.text(neg) if neg is not None else None
        return info_nce(A, B, self.scale, N, groups)


class ImageTextModel(EmbeddingModel):
    """
        CLIP: an image tower and a text tower trained so an image and its caption land on the same vector.

        Tensor          Type            Shape
        ===========================================================================
        images          float           (b, 3, H, W)
        idx             long            (b, s)          one caption per image
        groups          long            (b,)            optional: image id
        ---------------------------------------------------------------------------
        logits          float           (b, b)          caption i vs image j
        loss            float           ()              (caption -> image + image -> caption) / 2
        ===========================================================================
    """

    def __init__(self, config, bert_config):
        super().__init__(config, bert_config)
        self.image = ImageTower(config)

    def encode_image(self, images):
        return self.image(images)

    def forward(self, images, idx, groups=None):
        return info_nce(self.text(idx), self.image(images), self.scale, groups=groups)


class AudioTextModel(EmbeddingModel):
    """
        CLAP: an audio tower (on log-mel patches) and a text tower trained so a sound and its caption match.

        Tensor          Type            Shape
        ===========================================================================
        mel             float           (b, n_mels, clip_frames)
        frames          long            (b,)            real frames of each clip
        idx             long            (b, s)          one caption per clip
        groups          long            (b,)            optional: clip id
        ---------------------------------------------------------------------------
        logits          float           (b, b)          caption i vs clip j
        loss            float           ()
        ===========================================================================
    """

    def __init__(self, config, bert_config):
        super().__init__(config, bert_config)
        self.audio = AudioTower(config)
        self.mel = LogMel(config)

    def encode_audio(self, mel, frames=None):
        return self.audio(mel, frames)

    def forward(self, mel, frames, idx, groups=None):
        return info_nce(self.text(idx), self.audio(mel, frames), self.scale, groups=groups)


MODELS = {"text": TextModel, "image": ImageTextModel, "audio": AudioTextModel}


def build_model(config, bert_config):
    return MODELS[config.modality](config, bert_config)
