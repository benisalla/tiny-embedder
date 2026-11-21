"""
Checkpoints: {"model": state_dict, "model_args": ModelConfig, "bert_args": tiny-bert ModelConfig,
"tokenizer": tiny-bert's byte-level BPE, ...}. A checkpoint is self-contained: loading it does not need tiny-bert's
pretrain.pt, only the tiny-bert package.
"""
import os

import torch

from tiny_bert import BPETokenizer
from tiny_bert import ModelConfig as BertConfig
from tiny_bert import save_checkpoint as _save

from tiny_embedder.config import ModelConfig
from tiny_embedder.model import build_model


def text_tower_source(config):
    """
    -> (tiny-bert config, tokenizer, tiny-bert weights or None), from config.bert_ckpt.
    bert_init=False keeps the architecture and the tokenizer but not the weights (the no-pre-training baseline);
    if the checkpoint does not exist yet, the tokenizer comes from config.tokenizer_path and the architecture
    is tiny-bert's default one.
    """
    path = os.path.expanduser(config.bert_ckpt)
    if os.path.exists(path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        bert_config = BertConfig.from_dict({**ckpt["model_args"], "n_classes": 0, "drop_rate": config.text_drop_rate})
        tokenizer = BPETokenizer.from_dict(ckpt["tokenizer"])
        return bert_config, tokenizer, (ckpt["model"] if config.bert_init else None)
    assert not config.bert_init, f"{path} does not exist: train tiny-bert first, or use --bert_init false"
    tokenizer = BPETokenizer.load(os.path.expanduser(config.tokenizer_path))
    bert_config = BertConfig(vocab_size=len(tokenizer), pad_id=tokenizer.pad_id, drop_rate=config.text_drop_rate)
    return bert_config, tokenizer, None


def new_model(config):
    """A fresh embedder: text tower from tiny-bert (pre-trained or random), other towers random."""
    bert_config, tokenizer, state = text_tower_source(config)
    model = build_model(config, bert_config)
    if state is not None:
        missing, unexpected = model.text.bert.load_state_dict(state, strict=False)
        assert not unexpected and not missing, (missing, unexpected)
    return model, tokenizer


def save_checkpoint(path, model, tokenizer, optimizer=None, iter_num=0, extra=None):
    _save(path, model, optimizer, model.config.to_dict(), iter_num,
          extra={**checkpoint_extra(model, tokenizer), **(extra or {})})


def checkpoint_extra(model, tokenizer):
    return {"bert_args": model.bert_config.to_dict(), "tokenizer": tokenizer.to_dict(), "stage": model.config.modality}


def load_checkpoint(path, device="cpu", **overrides):
    """-> (model, tokenizer, checkpoint dict), the model in eval mode on `device`."""
    ckpt = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=True)
    config = ModelConfig.from_dict({**ckpt["model_args"], **overrides})
    bert_config = BertConfig.from_dict(ckpt["bert_args"])
    model = build_model(config, bert_config)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, BPETokenizer.from_dict(ckpt["tokenizer"]), ckpt
