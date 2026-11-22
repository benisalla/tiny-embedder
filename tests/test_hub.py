import numpy as np
import pytest

from tiny_embedder import AudioEmbedder, ImageEmbedder, TextEmbedder
from tiny_embedder.checkpoint import new_model, save_checkpoint
from tiny_embedder.config import ModelConfig
from tiny_embedder.hub import load_pretrained, save_pretrained

SMALL = dict(bert_ckpt="/nonexistent.pt", bert_init=False, enc_layer=1, enc_embd=32, enc_head=2, proj_dim=16)


@pytest.mark.parametrize("modality,cls", [("text", TextEmbedder), ("image", ImageEmbedder), ("audio", AudioEmbedder)])
def test_save_and_load_pretrained_same_outputs(tmp_path, modality, cls):
    model, tok = new_model(ModelConfig(modality=modality, **SMALL))
    save_checkpoint(str(tmp_path / "m.pt"), model, tok)
    config = save_pretrained(tmp_path / "m.pt", tmp_path / "hf")
    assert config["modality"] == modality and config["library"] == "tiny-embedder"
    assert {p.name for p in (tmp_path / "hf").iterdir()} == {"model.safetensors", "config.json", "tokenizer.json"}
    a, b = cls.load(str(tmp_path / "m.pt"), "cpu"), cls.from_pretrained(str(tmp_path / "hf"), "cpu")
    texts = ["a dog on the beach", "Paris is the capital of France."]
    assert np.allclose(a.encode_texts(texts), b.encode_texts(texts), atol=1e-6)


def test_wrong_library_is_refused(tmp_path):
    import json
    model, tok = new_model(ModelConfig(modality="text", **SMALL))
    save_checkpoint(str(tmp_path / "m.pt"), model, tok)
    save_pretrained(tmp_path / "m.pt", tmp_path / "hf")
    cfg = json.loads((tmp_path / "hf/config.json").read_text())
    (tmp_path / "hf/config.json").write_text(json.dumps({**cfg, "library": "tiny-reranker"}))
    with pytest.raises(AssertionError):
        load_pretrained(str(tmp_path / "hf"))
