"""
Download and prepare every dataset (Hugging Face Hub), into data/:

    python scripts/prepare_data.py                    # everything (~15 GB of downloads, mostly Clotho audio)
    python scripts/prepare_data.py --only text        # text | image | audio

    text   train  MS MARCO triplets with a BM25 hard negative (sentence-transformers/msmarco-bm25, "triplet")
                  SQuAD v1.1 train: question -> its paragraph, hard negative = another paragraph of the same article
           eval   squad_dev   SQuAD dev questions -> their paragraph among all 2,067 dev paragraphs
                  msmarco_dev MS MARCO v1.1 dev: 2,000 queries, corpus = every passage shown for them (~16k)
                  scifact     BeIR SciFact test (300 claims, 5,183 abstracts): out of domain
    image  Flickr30k (nlphuji/flickr30k), Karpathy split 29,000 / 1,014 / 1,000 images, 5 captions each, 108 px
    audio  Clotho v2 (CLAPv2/Clotho) 3,839 / 1,045 / 1,045 clips with their captions, as 64-band log-mel
           ESC-50 (ashraq/esc50) 2,000 clips, 50 classes: zero-shot classification, never trained on
"""
import argparse
import glob
import io
import json
import os
import random
import re
import sys
import zipfile
from collections import defaultdict
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tiny_embedder.data import write_jsonl  # noqa: E402


def hub_files(repo, pattern):
    from huggingface_hub import snapshot_download
    root = snapshot_download(repo, repo_type="dataset", allow_patterns=[pattern], max_workers=8)
    return sorted(glob.glob(os.path.join(root, pattern)))


def read_parquet(files, columns=None):
    import pyarrow.parquet as pq
    return [r for f in files for r in pq.read_table(f, columns=columns).to_pylist()]


def write_eval_set(out, name, corpus, queries, qrels):
    """corpus/queries: {id: text}; qrels: {query id: {doc id: relevance}}."""
    d = os.path.join(out, "eval", name)
    write_jsonl(os.path.join(d, "corpus.jsonl"), [{"id": k, "text": v} for k, v in corpus.items()])
    write_jsonl(os.path.join(d, "queries.jsonl"), [{"id": k, "text": v} for k, v in queries.items() if k in qrels])
    with open(os.path.join(d, "qrels.json"), "w") as f:
        json.dump(qrels, f)
    print(f"  eval/{name}: {len(qrels)} queries, {len(corpus)} documents")


# ---------------------------------------------------------------------------------------------- text
def prepare_text(out, seed=0):
    rng = random.Random(seed)
    os.makedirs(out, exist_ok=True)

    # the MS MARCO dev subset first: its queries are also in the msmarco-bm25 triplets (v1.1 dev is part of
    # the v2.1 train set), so every triplet that touches it is removed from the training data
    mrows = read_parquet(hub_files("microsoft/ms_marco", "v1.1/validation-*.parquet"))
    mrows = [r for r in mrows if sum(r["passages"]["is_selected"]) > 0]
    random.Random(seed).shuffle(mrows)
    corpus, queries, qrels, pid = {}, {}, {}, {}
    for r in mrows[:2000]:
        qid = str(r["query_id"])
        queries[qid] = r["query"]
        for sel, text in zip(r["passages"]["is_selected"], r["passages"]["passage_text"]):
            if text not in pid:
                pid[text] = f"m{len(pid)}"
                corpus[pid[text]] = text
            if sel:
                qrels.setdefault(qid, {})[pid[text]] = 1
    write_eval_set(out, "msmarco_dev", corpus, queries, qrels)
    dev_queries = {q.strip().lower() for q in queries.values()}
    dev_passages = set(corpus.values())

    print("MS MARCO triplets (BM25 hard negatives)")
    rows = read_parquet(hub_files("sentence-transformers/msmarco-bm25", "triplet/*.parquet"))
    rng.shuffle(rows)
    marco = [{"query": r["query"], "pos": r["positive"], "neg": r["negative"], "source": "msmarco"} for r in rows
             if r["query"].strip().lower() not in dev_queries
             and r["positive"] not in dev_passages and r["negative"] not in dev_passages]
    print(f"  {len(rows) - len(marco)} triplets dropped: their query or passage is in the msmarco_dev benchmark")
    marco_val, marco_train = marco[:1000], marco[1000:]

    print("SQuAD")
    squad_files = hub_files("rajpurkar/squad", "plain_text/*.parquet")
    train = read_parquet([f for f in squad_files if "train" in os.path.basename(f)])
    by_title = defaultdict(list)
    for r in train:
        if r["context"] not in by_title[r["title"]]:
            by_title[r["title"]].append(r["context"])
    titles = sorted(by_title)
    rng.shuffle(titles)
    val_titles = set(titles[:8])  # ~2% of the articles, held out for model selection
    squad_train, squad_val = [], []
    for r in train:
        others = [c for c in by_title[r["title"]] if c != r["context"]]
        if not others:
            continue
        row = {"query": r["question"], "pos": r["context"], "neg": rng.choice(others), "source": "squad"}
        (squad_val if r["title"] in val_titles else squad_train).append(row)
    squad_val = squad_val[:1000]
    write_jsonl(os.path.join(out, "train.jsonl"), marco_train + squad_train)
    write_jsonl(os.path.join(out, "val_msmarco.jsonl"), marco_val)
    write_jsonl(os.path.join(out, "val_squad.jsonl"), squad_val)
    print(f"  train: {len(marco_train)} MS MARCO + {len(squad_train)} SQuAD | val: {len(marco_val)} + {len(squad_val)}")

    # ---- benchmark sets
    dev = read_parquet([f for f in squad_files if "validation" in os.path.basename(f)])
    contexts = list(dict.fromkeys(r["context"] for r in dev))
    cid = {c: f"p{i}" for i, c in enumerate(contexts)}
    write_eval_set(out, "squad_dev", {cid[c]: c for c in contexts}, {r["id"]: r["question"] for r in dev},
                   {r["id"]: {cid[r["context"]]: 1} for r in dev})


    sf_corpus = read_parquet(hub_files("BeIR/scifact", "corpus/*.parquet"))
    sf_queries = read_parquet(hub_files("BeIR/scifact", "queries/*.parquet"))
    qrels = {}
    for line in open(hub_files("BeIR/scifact-qrels", "test.tsv")[0]).read().splitlines()[1:]:
        q, d, s = line.split("\t")
        qrels.setdefault(q, {})[d] = int(s)
    write_eval_set(out, "scifact", {r["_id"]: (r["title"] + ". " + r["text"]).strip() for r in sf_corpus},
                   {r["_id"]: r["text"] for r in sf_queries}, qrels)


# ---------------------------------------------------------------------------------------------- image
STORE = 108  # stored image side: random crops of it are resized to 96 for training, the 96 center for testing


def square(img, size=STORE):
    """PIL image -> (size, size, 3) uint8: shorter side resized to `size`, then the center square."""
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def _load_images(args):
    from PIL import Image
    zip_path, names = args
    with zipfile.ZipFile(zip_path) as z:
        index = {os.path.basename(n): n for n in z.namelist() if n.endswith(".jpg")}
        return [square(Image.open(io.BytesIO(z.read(index[n])))) for n in names]


def prepare_image(out, workers=8):
    import csv
    os.makedirs(out, exist_ok=True)
    print("Flickr30k")
    csv_path = hub_files("nlphuji/flickr30k", "*.csv")[0]
    zip_path = hub_files("nlphuji/flickr30k", "*.zip")[0]
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        names = [r["filename"] for r in part]
        chunks = [(zip_path, names[i:i + 500]) for i in range(0, len(names), 500)]
        with get_context("spawn").Pool(workers) as pool:
            images = [im for chunk in pool.map(_load_images, chunks) for im in chunk]
        np.save(os.path.join(out, f"{split}.npy"), np.stack(images))
        write_jsonl(os.path.join(out, f"{split}.jsonl"),
                    [{"image": i, "file": r["filename"], "captions": json.loads(r["raw"])} for i, r in enumerate(part)])
        print(f"  {split}: {len(part)} images, {sum(len(json.loads(r['raw'])) for r in part)} captions")


def prepare_image_search(out, n=2000, seed=0):
    """
    Image -> image search: CIFAR-10 test, n images (n / 10 per class), stored like Flickr30k (108 px squares).
    Every image queries all the others; a result is right when it shows the same class (scripts/evaluate_all.py).
    """
    from PIL import Image
    path = os.path.join(out, "cifar10.npy")
    if os.path.exists(path):
        print(f"CIFAR-10: kept {path}")
        return
    os.makedirs(out, exist_ok=True)
    print("CIFAR-10 (image -> image search)")
    rows = read_parquet(hub_files("uoft-cs/cifar10", "plain_text/test-*.parquet"))
    rng = np.random.default_rng(seed)
    labels = np.array([r["label"] for r in rows])
    keep = np.sort(np.concatenate([rng.choice(np.where(labels == c)[0], n // 10, replace=False) for c in range(10)]))
    images = [square(Image.open(io.BytesIO(rows[i]["img"]["bytes"]))) for i in keep]
    np.save(path, np.stack(images))
    names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    write_jsonl(os.path.join(out, "cifar10.jsonl"),
                [{"image": j, "label": int(labels[i]), "category": names[labels[i]]} for j, i in enumerate(keep)])
    print(f"  {len(keep)} images, 10 classes")


# ---------------------------------------------------------------------------------------------- audio
def split_captions(text):
    """
    CLAPv2/Clotho joins the 5 captions of a clip with spaces. Cut them again: after a period, or where a new
    capitalised sentence starts right after a word ("... keys A person is ..."). Pieces of < 3 words are dropped.
    """
    parts = re.split(r"(?<=\.)\s+|(?<=[a-z,])\s+(?=[A-HJ-Z]|I[a-z])", text.strip())
    parts = [p.strip(" .,") for p in parts]
    return [p for p in parts if len(p.split()) >= 3]


def _mels_of_parquet(path):
    import pyarrow.parquet as pq
    import torch
    torch.set_num_threads(1)
    from tiny_embedder.audio import load_waveform, waveform_to_mel
    from tiny_embedder.config import ModelConfig
    config = ModelConfig(modality="audio")
    t = pq.read_table(path).to_pylist()
    out = []
    for r in t:
        wav, sr = load_waveform(r["audio"]["bytes"])
        meta = {k: v for k, v in r.items() if k not in ("audio", "raw_text")}
        out.append((waveform_to_mel(wav, sr, config).numpy().astype(np.float16), meta))
    return out


def save_mels(out, name, items, meta_fn):
    mels = [m for m, _ in items]
    offsets = np.cumsum([0] + [len(m) for m in mels])
    np.save(os.path.join(out, f"{name}_mel.npy"), np.concatenate(mels))
    rows = [{"offset": int(offsets[i]), "frames": len(mels[i]), **meta_fn(meta)} for i, (_, meta) in enumerate(items)]
    write_jsonl(os.path.join(out, f"{name}.jsonl"), rows)
    return mels


def prepare_audio(out, workers=8):
    os.makedirs(out, exist_ok=True)
    print("Clotho")
    stats = {}
    for split, folder in (("train", "train"), ("val", "valid"), ("test", "test")):
        files = hub_files("CLAPv2/Clotho", f"data/{folder}/*.parquet")
        with get_context("spawn").Pool(workers) as pool:
            items = [x for part in pool.map(_mels_of_parquet, files) for x in part]
        items.sort(key=lambda x: x[1]["index"])
        mels = save_mels(out, split, items, lambda m: {"id": m["index"], "seconds": round(m["audio_len"], 2),
                                                       "captions": split_captions(m["text"])})
        n_caps = sum(len(split_captions(m["text"])) for _, m in items)
        print(f"  {split}: {len(items)} clips, {n_caps} captions, {sum(len(m) for m in mels) / 100 / 3600:.1f} h")
        if split == "train":
            x = np.concatenate(mels).astype(np.float32)
            stats = {"mel_mean": float(x.mean()), "mel_std": float(x.std())}
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f)
    print(f"  log-mel mean {stats['mel_mean']:.3f}, std {stats['mel_std']:.3f} (train)")

    print("ESC-50")
    files = hub_files("ashraq/esc50", "data/*.parquet")
    with get_context("spawn").Pool(workers) as pool:
        items = [x for part in pool.map(_mels_of_parquet, files) for x in part]
    items.sort(key=lambda x: x[1]["filename"])
    save_mels(out, "esc50", items, lambda m: {"id": m["filename"], "label": m["target"], "category": m["category"],
                                               "fold": m["fold"]})
    print(f"  esc50: {len(items)} clips, {len({m['target'] for _, m in items})} classes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--only", default="text,image,audio")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    parts = args.only.split(",")
    if "text" in parts:
        prepare_text(os.path.join(args.data_dir, "text"))
    if "image" in parts:
        prepare_image(os.path.join(args.data_dir, "image"), args.workers)
    if "image" in parts or "image_search" in parts:
        prepare_image_search(os.path.join(args.data_dir, "image"))
    if "audio" in parts:
        prepare_audio(os.path.join(args.data_dir, "audio"), args.workers)


if __name__ == "__main__":
    main()
