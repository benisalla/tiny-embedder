"""
Hugging Face Hub format: a model is a folder (or a Hub repo) with

    model.safetensors   the weights
    config.json         {"model_args", "bert_args", "modality", "library", ...}
    tokenizer.json      tiny-bert's byte-level BPE
    README.md           the model card

    save_pretrained(checkpoint_path, out_dir)          # a training checkpoint -> that folder
    load_pretrained("benisalla/tiny-embedder-text")    # a Hub id or a local folder -> (model, tokenizer, info)
"""
import json
import os

import torch
from tiny_bert import BPETokenizer
from tiny_bert import ModelConfig as BertConfig

from tiny_embedder.config import ModelConfig
from tiny_embedder.model import build_model

LIBRARY = "tiny-embedder"


def _build(model_args, bert_args):
    return build_model(ModelConfig.from_dict(model_args), BertConfig.from_dict(bert_args))


def save_pretrained(checkpoint_path, out_dir, extra=None):
    """A training checkpoint (.pt) -> out_dir/{model.safetensors, config.json, tokenizer.json}. -> the config dict"""
    from safetensors.torch import save_model
    ckpt = torch.load(os.path.expanduser(checkpoint_path), map_location="cpu", weights_only=True)
    os.makedirs(out_dir, exist_ok=True)
    model = _build(ckpt["model_args"], ckpt["bert_args"])
    model.load_state_dict(ckpt["model"])
    # save_model writes a tied matrix (embeddings = output layer) once
    save_model(model, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt", "library": LIBRARY})
    config = {"library": LIBRARY, "modality": ckpt["model_args"]["modality"], "model_args": ckpt["model_args"],
              "bert_args": ckpt["bert_args"], "training_steps": ckpt.get("iter_num"), **(extra or {})}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(out_dir, "tokenizer.json"), "w") as f:
        json.dump(ckpt["tokenizer"], f)
    return config


def resolve(name_or_path, revision=None):
    """A local folder as is, else a Hub repo id downloaded to the Hugging Face cache. -> local folder"""
    if os.path.isdir(os.path.expanduser(name_or_path)):
        return os.path.expanduser(name_or_path)
    from huggingface_hub import snapshot_download
    return snapshot_download(name_or_path, revision=revision,
                             allow_patterns=["model.safetensors", "config.json", "tokenizer.json"])


def load_pretrained(name_or_path, device="cpu", revision=None):
    """-> (model in eval mode on `device`, tokenizer, config dict)"""
    from safetensors.torch import load_model
    folder = resolve(name_or_path, revision)
    with open(os.path.join(folder, "config.json")) as f:
        config = json.load(f)
    assert config.get("library") == LIBRARY, f"{name_or_path} is a {config.get('library')} model, not {LIBRARY}"
    with open(os.path.join(folder, "tokenizer.json")) as f:
        tokenizer = BPETokenizer.from_dict(json.load(f))
    model = _build(config["model_args"], config["bert_args"])
    load_model(model, os.path.join(folder, "model.safetensors"))
    return model.to(device).eval(), tokenizer, config
