import json
import os

import numpy as np

from conftest import load_script
from tiny_embedder.data import write_jsonl


def test_split_clotho_captions():
    prep = load_script("prepare_data")
    text = ("Keys jingle as they open a small drawer. items being rummaged through and moved, including keys "
            "A person is jiggling keys in the hands and moves them around. Someone opens the glove box")
    caps = prep.split_captions(text)
    assert caps == ["Keys jingle as they open a small drawer", "items being rummaged through and moved, including keys",
                    "A person is jiggling keys in the hands and moves them around", "Someone opens the glove box"]


def test_train_script_runs_all_modalities(bert_ckpt, tokenizer, tmp_path):
    """Two steps of scripts/train.py per modality on tiny fake data: the whole pipeline runs and saves a checkpoint."""
    data = tmp_path / "data"
    rows = [{"query": f"question {i}", "pos": f"passage about {i}", "neg": f"other {i}", "source": s}
            for i in range(40) for s in ("msmarco", "squad")]
    for name in ("train", "val_msmarco", "val_squad"):
        write_jsonl(data / "text" / f"{name}.jsonl", rows)
    os.makedirs(data / "image", exist_ok=True)
    for split in ("train", "val"):
        np.save(data / "image" / f"{split}.npy", np.random.randint(0, 255, (20, 40, 40, 3), dtype=np.uint8))
        write_jsonl(data / "image" / f"{split}.jsonl", [{"image": i, "captions": [f"a dog {i}", "a cat"]} for i in range(20)])
        os.makedirs(data / "audio", exist_ok=True)
        np.save(data / "audio" / f"{split}_mel.npy", np.random.randn(20 * 80, 32).astype(np.float16))
        write_jsonl(data / "audio" / f"{split}.jsonl",
                    [{"offset": 80 * i, "frames": 80, "captions": [f"rain {i}", "wind"]} for i in range(20)])
    json.dump({"mel_mean": 0.0, "mel_std": 1.0}, open(data / "audio" / "stats.json", "w"))
    train = load_script("train")
    common = ["--bert_ckpt", bert_ckpt, "--data_dir", str(data), "--out_dir", str(tmp_path / "ck"), "--device", "cpu",
              "--max_iters", "2", "--eval_interval", "2", "--eval_iters", "1", "--batch_size", "8", "--proj_dim", "16",
              "--enc_layer", "1", "--enc_embd", "32", "--text_max_len", "32"]
    extra = {"text": [], "image": ["--image_size", "32", "--patch_size", "8"],
             "audio": ["--n_mels", "32", "--patch_freq", "8", "--patch_time", "8", "--clip_frames", "64"]}
    for m in ("text", "image", "audio"):
        train.main(["--modality", m] + common + extra[m])
        assert (tmp_path / "ck" / f"{m}.pt").exists()


def test_sanity_check_script(bert_ckpt, tmp_path):
    """scripts/sanity_check.py on random data (no data dir): every modality overfits its batch."""
    sanity = load_script("sanity_check")
    out = tmp_path / "sanity.json"
    sanity.main(["--bert_ckpt", bert_ckpt, "--data_dir", str(tmp_path / "none"), "--batch", "8", "--steps", "120",
                 "--out", str(out)])
    assert all(r["ok"] for r in json.load(open(out)))


def test_zero_shot_and_data_tables(tmp_path):
    ev = load_script("evaluate_all")
    V = np.eye(3, dtype=np.float32)
    T = np.stack([np.eye(3, dtype=np.float32)] * 2, axis=1)  # (3 classes, 2 prompts, d)
    acc = ev.zero_shot(V, T, np.array([0, 1, 1]), ks=(1, 2))
    assert acc["top1"] == 2 / 3 and acc["top2"] >= acc["top1"]
    plot = load_script("plot_metrics")
    sources = [{"modality": "image", "source": "coco", "role": "train", "items": 10, "captions": 50},
               {"modality": "image", "source": "coco", "role": "test", "items": 5, "captions": 25},
               {"modality": "text", "source": "squad_dev", "role": "test", "rows": 3, "documents": 2}]
    md = plot.readme_data(sources)
    assert "10 images, 50 captions" in md and "5 images, 25 captions" in md and "3 queries, 2 documents" in md
    page = tmp_path / "index.html"
    page.write_text('<script id="data-sources" type="application/json">[]</script>')
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- DATA -->\nold\n<!-- /DATA -->\n")
    json.dump(sources, open(tmp_path / "sources.json", "w"))
    plot.main(["--data_only", "--sources", str(tmp_path / "sources.json"), "--page", str(page), "--readme", str(readme)])
    assert "COCO" in page.read_text() and "old" not in readme.read_text() and "50 captions" in readme.read_text()
