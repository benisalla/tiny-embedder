import numpy as np
import pytest
import torch

from conftest import tiny_config
from tiny_bert import load_checkpoint as load_bert
from tiny_embedder import (AudioEmbedder, ImageEmbedder, TextEmbedder, info_nce, load_checkpoint, new_model,
                           save_checkpoint)


def test_text_tower_shapes_and_norm(make_model):
    model, tok = make_model("text")
    idx = tok.encode_batch(["a dog barks", "paris is the capital of france"], max_len=48)
    Z = model.encode_text(idx)
    assert Z.shape == (2, 16)
    assert torch.allclose(Z.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_text_tower_starts_from_tiny_bert(make_model, bert_ckpt):
    model, _ = make_model("text")
    bert, _, _ = load_bert(bert_ckpt)
    assert torch.equal(model.text.bert.transformer.wte.weight, bert.transformer.wte.weight)
    scratch, _ = make_model("text", bert_init=False)
    assert not torch.equal(scratch.text.bert.transformer.h[0].attn.c_attn.weight, bert.transformer.h[0].attn.c_attn.weight)


def test_text_padding_does_not_change_vector(make_model):
    model, tok = make_model("text")
    ids = tok.encode_batch(["the quick brown fox"])
    padded = torch.cat([ids, torch.full((1, 7), tok.pad_id)], dim=1)
    assert torch.allclose(model.encode_text(ids), model.encode_text(padded), atol=1e-5)


def test_image_tower_shapes(make_model):
    model, tok = make_model("image")
    Z = model.encode_image(torch.randn(3, 3, 32, 32))
    assert Z.shape == (3, 16)
    assert torch.allclose(Z.norm(dim=-1), torch.ones(3), atol=1e-5)
    logits, loss = model(torch.randn(3, 3, 32, 32), tok.encode_batch(["a", "b", "c"]))
    assert logits.shape == (3, 3) and loss.item() > 0


def test_audio_padding_does_not_change_vector(make_model):
    model, tok = make_model("audio")
    mel = torch.randn(1, 32, 64)
    mel[:, :, 40:] = 0
    short = model.encode_audio(mel, torch.tensor([40]))
    other = mel.clone()
    other[:, :, 40:] = torch.randn(1, 32, 24) * 5  # garbage after the real frames: masked out
    assert torch.allclose(short, model.encode_audio(other, torch.tensor([40])), atol=1e-5)
    assert short.shape == (1, 16)


def test_info_nce_sanity():
    torch.manual_seed(0)
    A = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    _, perfect = info_nce(A, A, torch.tensor(50.0))
    _, random = info_nce(A, torch.nn.functional.normalize(torch.randn(8, 16), dim=-1), torch.tensor(50.0))
    assert perfect.item() < 0.05 < random.item()
    # uniform logits: loss = log(b)
    _, flat = info_nce(A, A, torch.tensor(0.0))
    assert abs(flat.item() - np.log(8)) < 1e-4
    # hard negatives add columns, groups mask duplicates out
    logits, _ = info_nce(A, A, torch.tensor(1.0), negatives=A[:4])
    assert logits.shape == (8, 12)
    groups = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6])
    logits, _ = info_nce(A, A, torch.tensor(1.0), groups=groups)
    assert torch.isinf(logits[0, 1]) and torch.isinf(logits[1, 0]) and not torch.isinf(logits[0, 0])


@pytest.mark.parametrize("modality", ["text", "image", "audio"])
def test_save_load_roundtrip(make_model, tmp_path, modality):
    model, tok = make_model(modality)
    path = tmp_path / f"{modality}.pt"
    save_checkpoint(path, model, tok)
    again, tok2, ckpt = load_checkpoint(path)
    assert ckpt["stage"] == modality and tok2.merges == tok.merges
    idx = tok.encode_batch(["a dog barks in the garden"])
    assert torch.allclose(model.encode_text(idx), again.encode_text(idx), atol=1e-6)


def test_api_returns_normalized_float32(make_model, tmp_path):
    for modality, cls in (("text", TextEmbedder), ("image", ImageEmbedder), ("audio", AudioEmbedder)):
        model, tok = make_model(modality)
        save_checkpoint(tmp_path / f"{modality}.pt", model, tok)
        emb = cls.load(tmp_path / f"{modality}.pt", device="cpu")
        T = emb.encode_texts(["a dog barks", "rain on a roof", "a dog barks"])
        assert T.dtype == np.float32 and T.shape == (3, 16)
        assert np.allclose(np.linalg.norm(T, axis=1), 1, atol=1e-4) and np.allclose(T[0], T[2], atol=1e-5)
    te = TextEmbedder.load(tmp_path / "text.pt", device="cpu")
    assert te.encode(["q"]).shape == (1, 16)
    ie = ImageEmbedder.load(tmp_path / "image.pt", device="cpu")
    imgs = [np.random.randint(0, 255, (50, 70, 3), dtype=np.uint8), np.zeros((40, 40, 3), np.uint8)]
    X = ie.encode_images(imgs)
    assert X.dtype == np.float32 and X.shape == (2, 16) and np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-4)
    ae = AudioEmbedder.load(tmp_path / "audio.pt", device="cpu")
    waves = [np.random.randn(48000).astype(np.float32), np.random.randn(4000).astype(np.float32)]
    Y = ae.encode_audio(waves, sr=48000)
    assert Y.dtype == np.float32 and Y.shape == (2, 16) and np.allclose(np.linalg.norm(Y, axis=1), 1, atol=1e-4)


def test_overfits_tiny_batch(make_model):
    """Text bi-encoder learns to match 8 queries with their passages."""
    model, tok = make_model("text")
    model.train()
    q = tok.encode_batch([f"question number {i} about the dog" for i in range(8)])
    d = tok.encode_batch([f"passage {i}: the {w} sat on the mat" for i, w in enumerate("cat dog fox owl bee ant cow pig".split())])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(150):
        logits, loss = model(q, d)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1
    assert (logits.argmax(1) == torch.arange(8)).all()


def test_clip_overfits_tiny_batch(make_model):
    model, tok = make_model("image")
    model.train()
    torch.manual_seed(1)
    images = torch.randn(6, 3, 32, 32)
    idx = tok.encode_batch(["a dog", "a cat", "a fox", "rain", "water", "a man"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(150):
        _, loss = model(images, idx)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1


def test_family_engines_from_model_store(make_model, tmp_path, monkeypatch):
    """tiny-nn-search builds text / image / audio engines from the models in the store (cross-modal queries)."""
    family = pytest.importorskip("tiny_nn_search.family")
    store = tmp_path / "store"
    (store / "tiny-embedder").mkdir(parents=True)
    for modality in ("text", "image", "audio"):
        model, tok = make_model(modality)
        save_checkpoint(store / "tiny-embedder" / f"{modality}.pt", model, tok)
    monkeypatch.setenv("TINY_MODELS", str(store))

    texts = family.text_engine(device="cpu")
    texts.add_texts(["a dog barks in the garden", "rain falls on the roof", "the cat sleeps"])
    assert len(texts.search("a dog barks in the garden", k=2, mode="hybrid")) == 2

    images = family.image_engine(device="cpu")
    pics = [np.random.randint(0, 255, (40, 60, 3), dtype=np.uint8) for _ in range(4)]
    images.add(pics)
    assert images.search(pics[2], k=1)[0].id == 2  # image -> the same image first
    assert len(images.search("a dog on the beach", k=3)) == 3  # text -> image

    sounds = family.audio_engine(device="cpu")
    clips = [(np.random.randn(16000).astype(np.float32), 16000) for _ in range(3)]
    sounds.add(clips)
    assert sounds.search(clips[1], k=1)[0].id == 1  # sound -> the same sound first
    assert len(sounds.search("rain on a window", k=2)) == 2  # text -> audio
