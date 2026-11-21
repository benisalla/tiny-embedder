import random

import numpy as np
import torch

from tiny_embedder.data import AudioCaptions, ImageCaptions, TextTriplets, TokenStore, crop_images, normalize_images


def test_token_store_and_cache(tokenizer, tmp_path):
    texts = ["a dog barks", "rain on a roof", ""]
    st = TokenStore(texts, tokenizer, str(tmp_path / "tok"))
    assert len(st) == 3 and st[0] == tokenizer.encode("a dog barks") and st[2] == []
    again = TokenStore(texts, tokenizer, str(tmp_path / "tok"))  # read back from the cache
    assert again[1] == st[1]
    idx = st.batch([0, 1], 48, "cpu")
    assert idx[0, 0] == tokenizer.cls_id and idx.shape[0] == 2


def test_text_triplets_mix_and_groups(tokenizer):
    rows = [{"query": f"q{i}", "pos": f"passage {i % 3}", "neg": f"other {i}", "source": "squad" if i < 4 else "msmarco"}
            for i in range(12)]
    data = TextTriplets(rows, tokenizer, mix={"squad": 0.5})
    q, d, neg, groups = data.random_batch(8, "cpu", random.Random(0))
    assert q.shape[0] == d.shape[0] == neg.shape[0] == 8 and groups.shape == (8,)
    first = data.batch(np.array([0, 3]), "cpu")
    assert first[3][0] == first[3][1]  # rows 0 and 3 share "passage 0": same group


def test_image_captions_batch(tokenizer):
    images = np.random.randint(0, 255, (5, 40, 40, 3), dtype=np.uint8)
    rows = [{"image": i, "captions": [f"a dog {i}", f"a cat {i}"]} for i in range(5)]
    data = ImageCaptions(images, rows, tokenizer, 32)
    x, idx, groups = data.random_batch(4, "cpu", random.Random(0))
    assert x.shape == (4, 3, 32, 32) and x.dtype == torch.float32 and idx.shape[0] == 4
    assert len(set(groups.tolist())) == 4
    center = crop_images(torch.from_numpy(images), 32, train=False)
    assert torch.equal(center, torch.from_numpy(images[:, 4:36, 4:36]))
    assert normalize_images(center).shape == (5, 3, 32, 32)


def test_audio_captions_windows(tokenizer):
    lengths = [100, 30]
    mels = np.random.randn(sum(lengths), 32).astype(np.float16)
    rows = [{"offset": 0, "frames": 100, "captions": ["rain falls"]}, {"offset": 100, "frames": 30, "captions": ["a dog"]}]
    data = AudioCaptions(mels, rows, tokenizer, 64)
    mel, frames, idx, groups = data.random_batch(2, "cpu", random.Random(0))
    assert mel.shape == (2, 32, 64) and sorted(frames.tolist()) == [30, 64]
    w, f = data.windows([1], train=False)
    assert f.tolist() == [30] and (w[0, :, 30:] == 0).all()
