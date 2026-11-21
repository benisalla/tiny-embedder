import random

import numpy as np
import pytest
import torch

from tiny_embedder.data import (HELD_OUT, PROMPTS, TRAIN_SOURCES, AudioCaptions, ImageCaptions, MediaMixture,
                                MixtureSampler, TextTriplets, caption_table, parse_mix, prompt_texts, training_files,
                                write_jsonl)


def test_parse_mix():
    assert parse_mix("coco:0.35, flickr30k:0.25,") == {"coco": 0.35, "flickr30k": 0.25}
    assert parse_mix("") == {}


def test_mixture_weights_respected():
    sizes = {"a": 1000, "b": 10, "c": 500}
    s = MixtureSampler(sizes, {"a": 0.5, "b": 0.3, "c": 0.2})
    rng = random.Random(0)
    total = {k: 0 for k in sizes}
    for _ in range(4000):
        c = s.counts(16, rng)
        assert sum(c.values()) == 16
        for k, n in c.items():
            assert abs(n - 16 * s.weights[k]) < 1  # never more than one row of rounding
            total[k] += n
    for k, w in s.weights.items():
        assert abs(total[k] / (16 * 4000) - w) < 0.005
    assert s.weights == pytest.approx({"a": 0.5, "b": 0.3, "c": 0.2})


def test_mixture_missing_and_unlisted_sources():
    s = MixtureSampler({"a": 100, "b": 0, "c": 300}, {"a": 0.4, "b": 0.6})  # b has no data: dropped, renormalised
    assert set(s.weights) == {"a", "c"}  # c, unlisted, gets what is left of 1
    assert s.weights["a"] == pytest.approx(0.4) and s.weights["c"] == pytest.approx(0.6)
    s = MixtureSampler({"a": 100, "c": 300})  # no weights: by size
    assert s.weights == pytest.approx({"a": 0.25, "c": 0.75})


def test_held_out_never_in_a_mixture(tmp_path):
    with pytest.raises(AssertionError):
        MixtureSampler({"coco": 10, "coco_test": 10}, None, HELD_OUT["image"])
    for modality, sources in TRAIN_SOURCES.items():
        assert not set(sources.values()) & HELD_OUT[modality]
    # every file of data/image exists: only the training ones are picked
    for stem in list(TRAIN_SOURCES["image"].values()) + list(HELD_OUT["image"]) + ["val", "coco_val"]:
        write_jsonl(tmp_path / f"{stem}.jsonl", [{"image": 0, "captions": ["x"]}])
    files = training_files("image", str(tmp_path))
    assert set(files) == set(TRAIN_SOURCES["image"])
    assert not {p.split("/")[-1][:-6] for p in files.values()} & (HELD_OUT["image"] | {"val", "coco_val"})


def test_text_mixture_samples_by_source(tokenizer):
    rows = [{"query": f"q{s}{i}", "pos": f"p{s}{i}", "neg": f"n{s}{i}", "source": s}
            for s, n in (("msmarco", 50), ("nq", 5), ("gooaq", 20)) for i in range(n)]
    data = TextTriplets(rows, tokenizer, mix={"msmarco": 0.5, "nq": 0.25, "gooaq": 0.25})
    rng, seen = random.Random(0), {"msmarco": 0, "nq": 0, "gooaq": 0}
    for _ in range(200):
        c = data.sampler.counts(8, rng)
        for k, n in c.items():
            seen[k] += n
    assert seen["nq"] / 1600 == pytest.approx(0.25, abs=0.02) and seen["msmarco"] / 1600 == pytest.approx(0.5, abs=0.02)
    q, d, neg, groups = data.random_batch(8, "cpu", random.Random(1))
    assert q.shape[0] == d.shape[0] == neg.shape[0] == groups.shape[0] == 8


def test_prompt_templates():
    for kind, templates in PROMPTS.items():
        assert len(templates) == 8 and len(set(templates)) == 8
        assert all(t.count("{}") == 1 for t in templates)
    P = prompt_texts(["golden retriever", "jazz"], "image")
    assert len(P) == 2 and len(P[0]) == 8 and all("golden retriever" in p for p in P[0])


def test_class_rows_get_prompts(tokenizer):
    rows = [{"image": i, "label": i % 3, "category": ["cat", "fire truck", "oak tree"][i % 3]} for i in range(9)]
    texts, caps_of, owner, groups = caption_table(rows, PROMPTS["image"])
    assert owner is None and len(texts) == 3 * 8 and groups.tolist() == [0, 1, 2] * 3
    assert all("fire truck" in texts[k] for k in caps_of[1]) and caps_of[1] is caps_of[4]  # shared by the class
    images = np.random.randint(0, 255, (9, 40, 40, 3), dtype=np.uint8)
    data = ImageCaptions(images, rows, tokenizer, 32, prompts=PROMPTS["image"])
    x, idx, g = data.random_batch(6, "cpu", random.Random(0))
    assert x.shape == (6, 3, 32, 32) and set(g.tolist()) <= {0, 1, 2}  # group = class: same-class pairs are masked
    assert len(data.store) == 24 and data.cap_image is None
    for k in range(6):  # each caption is a filled prompt of the image's own class
        name = {0: "cat", 1: "fire truck", 2: "oak tree"}[int(g[k])]
        assert name in tokenizer.decode(idx[k].tolist())


def test_media_mixture_batches(tokenizer):
    imgs = np.random.randint(0, 255, (12, 40, 40, 3), dtype=np.uint8)
    capt = ImageCaptions(imgs, [{"image": i, "captions": [f"a long caption about a dog number {i}"]} for i in range(6)],
                         tokenizer, 32)
    cls = ImageCaptions(imgs, [{"image": 6 + i, "label": i % 2, "category": "cat" if i % 2 else "dog"} for i in range(6)],
                        tokenizer, 32, prompts=PROMPTS["image"])
    mix = MediaMixture({"coco": capt, "cifar100": cls}, {"coco": 0.75, "cifar100": 0.25})
    x, idx, groups = mix.random_batch(8, "cpu", random.Random(0))
    assert x.shape == (8, 3, 32, 32) and idx.shape[0] == 8 and len(groups) == 8
    sources = groups >> 40
    assert sources.tolist().count(mix.offset["coco"] >> 40) == 6  # 75% of 8
    assert (idx[:, 0] == tokenizer.cls_id).all()  # every caption padded to the same length, [CLS] first
    with pytest.raises(AssertionError):
        MediaMixture({"coco": capt, "coco_test": cls}, None, HELD_OUT["image"])


def test_audio_genre_prompts(tokenizer):
    mels = np.random.randn(5 * 80, 32).astype(np.float16)
    rows = [{"offset": 80 * i, "frames": 80, "label": i % 2, "category": "rock" if i % 2 else "hip hop"} for i in range(5)]
    data = AudioCaptions(mels, rows, tokenizer, 64, prompts=PROMPTS["music"])
    mel, frames, idx, groups = data.random_batch(4, "cpu", random.Random(0))
    assert mel.shape == (4, 32, 64) and set(groups.tolist()) <= {0, 1} and idx.dtype == torch.long
    assert len(data.store) == 2 * 8 and data.cap_clip is None  # 8 music prompts per genre, no own captions
