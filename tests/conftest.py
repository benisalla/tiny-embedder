import importlib.util
from pathlib import Path

import pytest
import torch

from tiny_bert import BPETokenizer, TinyBERT
from tiny_bert import ModelConfig as BertConfig
from tiny_bert import save_checkpoint as save_bert
from tiny_embedder import ModelConfig, new_model

ROOT = Path(__file__).resolve().parents[1]

TEXTS = [
    "The quick brown fox jumps over the lazy dog. A dog barks at a cat in the garden.",
    "Paris is the capital of France; rain falls on a metal roof while a man speaks.",
    "Water is running loudly and then it trails off, birds chirp in the distance.",
] * 40


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def tokenizer():
    return BPETokenizer.train(TEXTS, vocab_size=400, workers=1)


@pytest.fixture(scope="session")
def bert_ckpt(tokenizer, tmp_path_factory):
    """A tiny random tiny-bert checkpoint, the same format as tiny-bert's pretrain.pt."""
    torch.manual_seed(123)  # not the seed of make_model: a random tower must differ from it
    bert = TinyBERT(BertConfig(vocab_size=len(tokenizer), block_size=64, n_layer=2, n_head=4, n_embd=32, drop_rate=0.0))
    path = tmp_path_factory.mktemp("bert") / "pretrain.pt"
    save_bert(path, bert, extra={"tokenizer": tokenizer.to_dict()})
    return str(path)


def tiny_config(bert_ckpt, modality="text", **overrides):
    args = dict(modality=modality, bert_ckpt=bert_ckpt, text_max_len=48, text_drop_rate=0.0, proj_dim=16,
                enc_layer=2, enc_embd=32, enc_head=4, enc_drop_rate=0.0, image_size=32, patch_size=8,
                n_mels=32, patch_freq=8, patch_time=8, clip_frames=64)
    args.update(overrides)
    return ModelConfig(**args)


@pytest.fixture
def make_model(bert_ckpt):
    def make(modality="text", **overrides):
        torch.manual_seed(0)
        model, tok = new_model(tiny_config(bert_ckpt, modality, **overrides))
        return model.eval(), tok
    return make
