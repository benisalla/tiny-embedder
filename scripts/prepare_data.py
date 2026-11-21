"""
Download and prepare every dataset (Hugging Face Hub), into data/. Resumable: a source whose files exist is kept.

    python scripts/prepare_data.py                    # everything (~60 GB of downloads)
    python scripts/prepare_data.py --only text        # a modality: text | image | audio
    python scripts/prepare_data.py --only coco,gtzan  # or sources (names below)
    python scripts/prepare_data.py --summary          # count what is on disk -> data/sources.json

    text   msmarco  MS MARCO triplets with a BM25 hard negative (sentence-transformers/msmarco-bm25, "triplet")
           squad    SQuAD v1.1 train: question -> its paragraph, hard negative = another paragraph of the same article
           nq       Natural Questions (sentence-transformers/natural-questions): question -> Wikipedia passage
           gooaq    GooAQ (sentence-transformers/gooaq): a seeded 300k of 3M search questions -> answer
                    nq / gooaq hard negative = the best BM25 passage that is not the answer (tiny-nn-search's BM25)
           eval     squad_dev, msmarco_dev (2,000 queries, ~16k passages), scifact (out of domain)
           Every training row whose query or passage is in a test set (or anywhere in MS MARCO v1.1 validation,
           which tiny-reranker tests on) is removed.
    image  flickr30k   Flickr30k (nlphuji/flickr30k), Karpathy split 29,000 / 1,014 / 1,000 images, 5 captions each
           coco        COCO captions (Multimodal-Fatima/COCO_captions_train), the first 14 of 38 shards: ~41k images,
                       5 captions each (1,000 held out for validation); test: the Karpathy 5k test (COCO_captions_test)
           tinyimagenet  Tiny-ImageNet (zh-plus/tiny-imagenet) 100k images, 200 classes; its 10k validation = test
           cifar100    CIFAR-100 (uoft-cs/cifar100) 50k train, 100 classes; its 10k test = test
           cifar10     CIFAR-10 test, 2,000 images: image -> image search only, never trained on
                       (class data has no captions: a prompt template is drawn per step, tiny_embedder.data.PROMPTS)
    audio  clotho      Clotho v2 (CLAPv2/Clotho) 3,839 / 1,045 / 1,045 clips with their captions, + ESC-50 (ashraq/esc50)
                       2,000 clips, 50 classes (zero-shot, never trained on)
           audiocaps   AudioCaps (CLAPv2/AudioCaps): 200 of 492 train shards (~20k clips), all of valid and test;
                       one row per caption there: rows are grouped into clips by the hash of their audio
           macs        MACS (CLAPv2/MACS) train: urban scenes, several captions each
           wavtext5k   WavText5K (CLAPv2/WavText5K) train: descriptions and titles (from "raw_text")
           musiccaps   MusicCaps (CLAPv2/MusicCaps): expert music captions; a seeded 15% of the clips = test
           songdescriber  Song Describer (renumics/song-describer-dataset): whole songs (cut at 3 min), captions
           fma         FMA (rpmon/fma-genre-classification) train + validation, ~8k clips: genre prompts ("a rock song")
           gtzan       GTZAN (marsyas/gtzan) 1,000 clips, 10 genres: zero-shot genre + music -> music, never trained on
           Every clip is stored as a 16 kHz 64-band float16 log-mel, all clips of a source one after the other.

Images are 108 px uint8 squares, memory-mapped (data/image/<source>.npy). Shards are read one at a time and
converted by --workers processes (default 4); audio is converted shard by shard into data/raw/<source>/ parts,
joined at the end, so a stopped run picks up where it was.
"""
import argparse
import ast
import glob
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tiny_embedder.data import load_jsonl, write_jsonl  # noqa: E402

TEXT_SOURCES = ["msmarco", "squad", "nq", "gooaq"]
IMAGE_SOURCES = ["flickr30k", "coco", "tinyimagenet", "cifar100", "cifar10"]
AUDIO_SOURCES = ["clotho", "audiocaps", "macs", "wavtext5k", "musiccaps", "songdescriber", "fma", "gtzan"]
MODALITIES = {"text": TEXT_SOURCES, "image": IMAGE_SOURCES, "audio": AUDIO_SOURCES}


def hub_files(repo, pattern):
    from huggingface_hub import snapshot_download
    root = snapshot_download(repo, repo_type="dataset", allow_patterns=[pattern], max_workers=8)
    return sorted(glob.glob(os.path.join(root, pattern)))


def hub_list(repo, prefix, suffix=".parquet"):
    """The files of a dataset repo under `prefix`, sorted (no download)."""
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(suffix))


def hub_download(repo, names):
    from huggingface_hub import hf_hub_download
    return [hf_hub_download(repo, n, repo_type="dataset") for n in names]


def pick(files, n, seed=0):
    """A seeded random n of the files, in their sorted order (all of them when n >= len)."""
    return sorted(random.Random(seed).sample(files, n)) if n < len(files) else list(files)


def read_parquet(files, columns=None):
    import pyarrow.parquet as pq
    return [r for f in files for r in pq.read_table(f, columns=columns).to_pylist()]


def iter_parquet(path, columns=None, batch_size=32):
    """Rows of one parquet file, a few at a time (shards of big media are never loaded whole)."""
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
        yield from b.to_pylist()


def n_rows(files):
    import pyarrow.parquet as pq
    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)


def size_of(paths):
    return sum(os.path.getsize(p) for p in paths if os.path.exists(p))


def human(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def log_files(*paths):
    print("  " + ", ".join(f"{os.path.basename(p)} {human(size_of([p]))}" for p in paths if os.path.exists(p)), flush=True)


def write_eval_set(out, name, corpus, queries, qrels):
    """corpus/queries: {id: text}; qrels: {query id: {doc id: relevance}}."""
    d = os.path.join(out, "eval", name)
    write_jsonl(os.path.join(d, "corpus.jsonl"), [{"id": k, "text": v} for k, v in corpus.items()])
    write_jsonl(os.path.join(d, "queries.jsonl"), [{"id": k, "text": v} for k, v in queries.items() if k in qrels])
    with open(os.path.join(d, "qrels.json"), "w") as f:
        json.dump(qrels, f)
    print(f"  eval/{name}: {len(qrels)} queries, {len(corpus)} documents")


# ---------------------------------------------------------------------------------------------- text
def norm_text(s):
    """The form two texts are compared in by the leak filter: lowercase, single spaces, no final '?'."""
    return " ".join(str(s).lower().split()).rstrip("?").strip()


def held_out_text(out):
    """
    Every query and every passage a test set can show: data/text/eval/* and all of MS MARCO v1.1 validation
    (tiny-reranker tests on other queries of it). -> (set of queries, set of passages), as norm_text.
    """
    queries, passages = set(), set()
    for d in sorted(glob.glob(os.path.join(out, "eval", "*"))):
        queries |= {norm_text(r["text"]) for r in load_jsonl(os.path.join(d, "queries.jsonl"))}
        passages |= {norm_text(r["text"]) for r in load_jsonl(os.path.join(d, "corpus.jsonl"))}
    for f in hub_files("microsoft/ms_marco", "v1.1/validation-*.parquet"):
        for r in read_parquet([f], ["query", "passages"]):
            queries.add(norm_text(r["query"]))
            passages |= {norm_text(t) for t in r["passages"]["passage_text"]}
    return queries, passages


def leaks(row, queries, passages):
    return (norm_text(row["query"]) in queries or norm_text(row["pos"]) in passages
            or norm_text(row["neg"]) in passages)


def filter_file(path, queries, passages):
    """Drop the rows of a triplet file that touch a test set (streamed, rewritten only when something goes)."""
    tmp, kept, dropped = path + ".tmp", 0, 0
    with open(path, encoding="utf-8") as f, open(tmp, "w", encoding="utf-8") as g:
        for line in f:
            if not line.strip():
                continue
            if leaks(json.loads(line), queries, passages):
                dropped += 1
            else:
                g.write(line)
                kept += 1
    if dropped:
        os.replace(tmp, path)
    else:
        os.remove(tmp)
    print(f"  {os.path.basename(path)}: {kept} rows kept, {dropped} removed (query or passage in a test set)")
    return kept, dropped


def prepare_text(out, seed=0):
    """MS MARCO + SQuAD -> train.jsonl, val_msmarco.jsonl, val_squad.jsonl, and the three test sets."""
    if os.path.exists(os.path.join(out, "train.jsonl")) and os.path.exists(os.path.join(out, "eval", "scifact", "qrels.json")):
        print("MS MARCO + SQuAD: kept data/text/train.jsonl and data/text/eval")
        return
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
    del mrows

    print("MS MARCO triplets (BM25 hard negatives)")
    rows = read_parquet(hub_files("sentence-transformers/msmarco-bm25", "triplet/*.parquet"))
    rng.shuffle(rows)
    marco = [{"query": r["query"], "pos": r["positive"], "neg": r["negative"], "source": "msmarco"} for r in rows
             if r["query"].strip().lower() not in dev_queries
             and r["positive"] not in dev_passages and r["negative"] not in dev_passages]
    print(f"  {len(rows) - len(marco)} triplets dropped: their query or passage is in the msmarco_dev benchmark")
    marco_val, marco_train = marco[:1000], marco[1000:]
    del rows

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


def bm25_negatives(queries, passages, pos, k=8, seed=0, chunk=20000):
    """
    For query i (answer passages[pos[i]]): the best BM25 passage that is not the answer (nor the same text),
    through tiny-nn-search's BM25 (tiny_embedder.bm25). A query with no such passage gets a random one.
    """
    from tiny_embedder.bm25 import BM25
    rng = random.Random(seed)
    t0 = time.time()
    bm25 = BM25(passages)
    normed = [norm_text(p) for p in passages]
    negs = []
    for s in range(0, len(queries), chunk):
        top = bm25.top_k(queries[s:s + chunk], k)
        for i, row in zip(range(s, s + len(top)), top):
            j = next((int(j) for j in row if j != pos[i] and normed[j] != normed[pos[i]]), None)
            while j is None or j == pos[i]:
                j = rng.randrange(len(passages))
            negs.append(j)
        print(f"  BM25 negatives: {len(negs)} / {len(queries)} ({time.time() - t0:.0f}s)", flush=True)
    return negs


def prepare_pairs(out, name, repo, pattern, qcol, acol, n=None, n_val=1000, seed=0):
    """
    (question, answer) pairs -> train_<name>.jsonl / val_<name>.jsonl {"query", "pos", "neg", "source"}, the
    negative mined with BM25 among the answers of the source. n: a seeded random n of the rows (streamed per shard).
    """
    import pyarrow.parquet as pq
    path = os.path.join(out, f"train_{name}.jsonl")
    if os.path.exists(path):
        print(f"{name}: kept {path}")
        return
    print(f"{name} ({repo})")
    files = hub_files(repo, pattern)
    total = n_rows(files)
    keep = set(random.Random(seed).sample(range(total), n)) if n and n < total else None
    pairs, seen, start = [], set(), 0
    for f in files:
        t = pq.read_table(f, columns=[qcol, acol])
        local = range(t.num_rows) if keep is None else [i - start for i in range(start, start + t.num_rows) if i in keep]
        for q, a in zip(t.column(qcol).take(list(local)).to_pylist(), t.column(acol).take(list(local)).to_pylist()):
            if q and a and q.strip() and a.strip() and norm_text(q) not in seen:
                seen.add(norm_text(q))
                pairs.append((q.strip(), a.strip()))
        start += t.num_rows
        del t
    random.Random(seed).shuffle(pairs)
    print(f"  {len(pairs)} pairs (of {total} rows), mining BM25 negatives")
    passages = list(dict.fromkeys(a for _, a in pairs))
    where = {p: i for i, p in enumerate(passages)}
    pos = [where[a] for _, a in pairs]
    negs = bm25_negatives([q for q, _ in pairs], passages, pos, seed=seed)
    rows = [{"query": q, "pos": a, "neg": passages[j], "source": name} for (q, a), j in zip(pairs, negs)]
    write_jsonl(os.path.join(out, f"val_{name}.jsonl"), rows[:n_val])
    write_jsonl(path, rows[n_val:])
    print(f"  train: {len(rows) - n_val}, val: {n_val}")
    log_files(path)


def prepare_text_sources(out, parts):
    os.makedirs(out, exist_ok=True)
    if "msmarco" in parts or "squad" in parts:
        prepare_text(out)
    if "nq" in parts:
        prepare_pairs(out, "nq", "sentence-transformers/natural-questions", "pair/*.parquet", "query", "answer")
    if "gooaq" in parts:
        prepare_pairs(out, "gooaq", "sentence-transformers/gooaq", "pair/*.parquet", "question", "answer", n=300000)
    marker = os.path.join(out, "leak_filter.json")
    files = sorted(glob.glob(os.path.join(out, "train*.jsonl")) + glob.glob(os.path.join(out, "val_*.jsonl")))
    stamp = {os.path.basename(f): os.path.getsize(f) for f in files}
    if os.path.exists(marker) and json.load(open(marker)).get("files") == stamp:
        print("leak filter: already applied to every text file")
        return
    print("leak filter: training rows that touch a test set")
    queries, passages = held_out_text(out)
    print(f"  {len(queries)} test queries, {len(passages)} test passages")
    removed = {os.path.basename(f): filter_file(f, queries, passages)[1] for f in files}
    stamp = {os.path.basename(f): os.path.getsize(f) for f in files}
    json.dump({"files": stamp, "removed": removed}, open(marker, "w"), indent=1)


# ---------------------------------------------------------------------------------------------- image
STORE = 108  # stored image side: random crops of it are resized to 96 for training, the 96 center for testing
CIFAR100_FIX = {"cra": "crab"}  # a typo in the Hub copy's label names
TINY_IMAGENET_NAMES = {  # WordNet's first lemma is sometimes not what a person would call it
    "monarch": "monarch butterfly", "brass": "brass plaque", "tabby": "tabby cat", "bannister": "banister",
    "teddy": "teddy bear", "beacon": "lighthouse", "alp": "alpine peak", "jinrikisha": "rickshaw",
    "lesser panda": "red panda", "crane": "construction crane", "chest": "wooden chest", "thatch": "thatched roof",
    "pop bottle": "soda bottle", "gasmask": "gas mask", "pay-phone": "pay phone", "cash machine": "ATM",
    "beach wagon": "station wagon", "reel": "fishing reel", "fly": "housefly", "pole": "wooden pole",
    "plate": "dinner plate", "nail": "metal nail", "chain": "metal chain", "drumstick": "chicken drumstick",
}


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


def _square_blobs(blobs):
    from PIL import Image
    return np.stack([square(Image.open(io.BytesIO(b))) for b in blobs])


def prepare_flickr(out, workers=4):
    import csv
    if os.path.exists(os.path.join(out, "test.jsonl")):
        print("Flickr30k: kept data/image/{train,val,test}")
        return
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


def write_images(out, files, image_col, meta_fn, assign, columns, workers=4, chunk=256):
    """
    Parquet shards of images -> data/image/<name>.npy (uint8 (N, 108, 108, 3), filled through a memory map,
    never in RAM) + <name>.jsonl ({"image": row, **meta_fn(row)}), for each name assign(i) gives (None = skip).
    Shards are read a few rows at a time; `workers` processes decode and resize.
    """
    from numpy.lib.format import open_memmap
    names = [assign(i) for i in range(n_rows(files))]
    counts = Counter(n for n in names if n)
    arrays = {n: open_memmap(os.path.join(out, f"{n}.npy.tmp"), mode="w+", dtype=np.uint8, shape=(c, STORE, STORE, 3))
              for n, c in counts.items()}
    rows = {n: [] for n in counts}
    t0, i = time.time(), 0

    def batches():
        nonlocal i
        blobs, metas = [], []
        for f in files:
            for r in iter_parquet(f, columns, batch_size=64):
                name = names[i]
                i += 1
                if name is None:
                    continue
                blobs.append(r[image_col]["bytes"])
                metas.append((name, meta_fn(r)))
                if len(blobs) == chunk:
                    yield blobs, metas
                    blobs, metas = [], []
        if blobs:
            yield blobs, metas

    pool = get_context("spawn").Pool(workers) if workers > 0 else None
    try:
        for window in list_window(batches(), 2 * max(1, workers)):
            blobs = [b for b, _ in window]
            images = pool.map(_square_blobs, blobs) if pool else list(map(_square_blobs, blobs))
            for ims, (_, metas) in zip(images, window):
                for im, (name, meta) in zip(ims, metas):
                    arrays[name][len(rows[name])] = im
                    rows[name].append({"image": len(rows[name]), **meta})
            n = sum(len(r) for r in rows.values())
            print(f"  {n} / {sum(counts.values())} images ({time.time() - t0:.0f}s)", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    for n, a in arrays.items():
        a.flush()
    arrays.clear()
    for n in counts:
        os.replace(os.path.join(out, f"{n}.npy.tmp"), os.path.join(out, f"{n}.npy"))
        write_jsonl(os.path.join(out, f"{n}.jsonl"), rows[n])
        log_files(os.path.join(out, f"{n}.npy"), os.path.join(out, f"{n}.jsonl"))
    return rows


def list_window(it, n):
    """Group an iterator in lists of n (the pool gets a bounded amount of work, the shard reader waits)."""
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def prepare_coco(out, workers=4, n_shards=14, n_val=1000, seed=0):
    """COCO captions: 14 train shards (~41k images, 1,000 of them -> coco_val) and the Karpathy 5k test set."""
    if os.path.exists(os.path.join(out, "coco_train.jsonl")) and os.path.exists(os.path.join(out, "coco_test.jsonl")):
        print("COCO: kept data/image/coco_{train,val,test}")
        return
    os.makedirs(out, exist_ok=True)
    cols = ["image", "sentences_raw", "cocoid", "filename"]
    meta = lambda r: {"id": r["cocoid"], "file": r["filename"], "captions": [c.strip() for c in r["sentences_raw"]]}  # noqa: E731
    print("COCO test (Karpathy 5k, never trained on)")
    test = hub_files("Multimodal-Fatima/COCO_captions_test", "data/*.parquet")
    test_rows = write_images(out, test, "image", meta, lambda i: "coco_test", cols, workers)["coco_test"]
    test_ids = {r["id"] for r in test_rows}
    print(f"  coco_test: {len(test_rows)} images, {sum(len(r['captions']) for r in test_rows)} captions")
    print(f"COCO train ({n_shards} of 38 shards)")
    names = hub_list("Multimodal-Fatima/COCO_captions_train", "data/")[:n_shards]
    files = hub_download("Multimodal-Fatima/COCO_captions_train", names)
    ids = [i for f in files for i in read_parquet([f], ["cocoid"])]
    clash = {k for k, r in enumerate(ids) if r["cocoid"] in test_ids}
    val = set(random.Random(seed).sample([k for k in range(len(ids)) if k not in clash], n_val))
    rows = write_images(out, files, "image", meta, lambda i: None if i in clash else ("coco_val" if i in val else "coco_train"),
                        cols, workers)
    for n in ("coco_train", "coco_val"):
        print(f"  {n}: {len(rows[n])} images, {sum(len(r['captions']) for r in rows[n])} captions"
              + (f" ({len(clash)} images of the test set skipped)" if n == "coco_train" else ""))


def class_names_tinyimagenet():
    d = os.path.dirname(hub_files("zh-plus/tiny-imagenet", "dataset_infos.json")[0])
    wnids = list(json.load(open(os.path.join(d, "dataset_infos.json"))).values())[0]["features"]["label"]["names"]
    hub_files("zh-plus/tiny-imagenet", "classes.py")
    src = open(os.path.join(d, "classes.py"), encoding="utf-8").read()  # a dict literal: read as data, never run
    i2d = ast.literal_eval(src.split("=", 1)[1].strip())
    names = []
    for w in wnids:
        first = i2d[w].split(",")[0].strip()
        names.append(TINY_IMAGENET_NAMES.get(first, first))
    return wnids, names


def prepare_class_images(out, name, files, image_col, label_col, names, extra=None, workers=4):
    """Labelled images -> data/image/<name>.npy + .jsonl {"image", "label", "category"} (captions come from prompts)."""
    path = os.path.join(out, f"{name}.jsonl")
    if os.path.exists(path):
        print(f"{name}: kept {path}")
        return
    print(f"{name}: {n_rows(files)} images, {len(names)} classes")
    meta = lambda r: {"label": int(r[label_col]), "category": names[int(r[label_col])], **(extra(r) if extra else {})}  # noqa: E731
    write_images(out, files, image_col, meta, lambda i: name, [image_col, label_col], workers)


def prepare_tinyimagenet(out, workers=4):
    os.makedirs(out, exist_ok=True)
    wnids, names = class_names_tinyimagenet()
    for split, name in (("train", "tinyimagenet_train"), ("valid", "tinyimagenet_val")):
        files = hub_files("zh-plus/tiny-imagenet", f"data/{split}-*.parquet")
        prepare_class_images(out, name, files, "image", "label", names,
                             lambda r: {"wnid": wnids[int(r["label"])]}, workers)


def cifar100_names(files):
    import pyarrow.parquet as pq
    meta = json.loads(pq.ParquetFile(files[0]).schema_arrow.metadata[b"huggingface"])
    names = meta["info"]["features"]["fine_label"]["names"]
    return [CIFAR100_FIX.get(n, n).replace("_", " ") for n in names]


def prepare_cifar100(out, workers=4):
    os.makedirs(out, exist_ok=True)
    for split, name in (("train", "cifar100_train"), ("test", "cifar100_test")):
        files = hub_files("uoft-cs/cifar100", f"cifar100/{split}-*.parquet")
        prepare_class_images(out, name, files, "img", "fine_label", cifar100_names(files), workers=workers)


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
MAX_SECONDS = 180  # longer recordings (whole songs) are cut: training reads random 10 s windows of them


def split_captions(text):
    """
    CLAPv2/Clotho joins the 5 captions of a clip with spaces. Cut them again: after a period, or where a new
    capitalised sentence starts right after a word ("... keys A person is ..."). Pieces of < 3 words are dropped.
    """
    parts = re.split(r"(?<=\.)\s+|(?<=[a-z,])\s+(?=[A-HJ-Z]|I[a-z])", text.strip())
    parts = [p.strip(" .,") for p in parts]
    return [p for p in parts if len(p.split()) >= 3]


def clean_captions(caps):
    """Strip, drop empty ones and duplicates, keep the order."""
    out = []
    for c in caps:
        c = " ".join(str(c).split()).strip()
        if c and c not in out:
            out.append(c)
    return out


def words(text):
    return len(str(text).split())


def clap_meta(r):
    """CLAPv2 AudioCaps / MACS: one row per caption ("text"), the clip again in each row (grouped by its audio hash)."""
    caps = clean_captions([r.get("text", "")])
    return {"captions": caps} if caps and words(caps[0]) >= 2 else None


WAVTEXT_GENERIC = "WavText5K collection consisting of"


def wavtext5k_meta(r):
    """
    CLAPv2/WavText5K: "text" is sometimes one letter; the real texts are in raw_text ("Audio_title: ...",
    "Audio_description: ...", "Description: ..."). Captions = the description(s) and the title, generic lines dropped.
    """
    fields = defaultdict(list)
    for line in r.get("raw_text") or []:
        key, _, value = str(line).partition(":")
        fields[key.strip()].append(value.strip())
    caps = [r.get("text", "")] if words(r.get("text", "")) >= 3 else []
    caps += fields["Audio_description"] + [d for d in fields["Description"] if WAVTEXT_GENERIC not in d]
    caps += fields["Audio_title"]
    caps = [c for c in clean_captions(caps) if len(c) > 2]
    return {"captions": caps} if caps else None


def musiccaps_meta(r):
    aspects = r.get("aspect_list") or ""
    try:
        aspects = ast.literal_eval(aspects) if aspects.startswith("[") else aspects.split(",")
    except (ValueError, SyntaxError):
        aspects = aspects.strip("[]").replace("'", "").split(",")
    aspects = [str(a).strip() for a in aspects if str(a).strip()]
    caps = clean_captions([r.get("caption", "")])
    if not caps:
        return None
    return {"id": os.path.splitext(str(r["index"]))[0], "captions": caps, "aspects": ", ".join(aspects)}


def songdescriber_meta(r):
    caps = clean_captions([r.get("caption", "")])
    return {"id": int(r["track_id"]), "captions": caps} if caps else None


def fma_meta(r):
    return {"id": int(r["track_id"]), "label": int(r["genre"])}


AUDIO = {  # source -> (audio column, other columns, meta function); a meta without "id" gets the audio's hash
    "audiocaps": ("audio", ["text"], clap_meta),
    "macs": ("audio", ["text"], clap_meta),
    "wavtext5k": ("audio", ["text", "raw_text"], wavtext5k_meta),
    "musiccaps": ("audio", ["index", "caption", "aspect_list"], musiccaps_meta),
    "songdescriber": ("path", ["track_id", "caption"], songdescriber_meta),
    "fma": ("audio", ["track_id", "genre"], fma_meta),
}


def _mel(blob, config):
    from tiny_embedder.audio import load_waveform, waveform_to_mel
    wav, sr = load_waveform(blob)
    wav = wav[: int(MAX_SECONDS * sr)]
    return waveform_to_mel(wav, sr, config).numpy().astype(np.float16)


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


def _mel_part(args):
    """
    One parquet shard of a source -> part files <prefix>.npy (float16 (frames, n_mels), every clip one after the
    other) + <prefix>.jsonl ({"frames", "id", "sha", **meta}). A clip seen again in the shard (one row per caption)
    is not converted twice: its row has frames 0 and only adds captions (join_parts(merge=True) groups them).
    Clips that cannot be decoded are skipped (and counted).
    """
    import hashlib
    source, path, prefix = args
    import torch
    torch.set_num_threads(1)
    from tiny_embedder.config import ModelConfig
    config = ModelConfig(modality="audio")
    col, cols, meta_fn = AUDIO[source]
    mels, rows, failed, seen = [], [], 0, set()
    for r in iter_parquet(path, [col] + cols, batch_size=4):
        meta = meta_fn(r)
        blob = (r[col] or {}).get("bytes")
        if meta is None or not blob:
            continue
        sha = hashlib.sha1(blob).hexdigest()[:16]
        meta = {"id": meta.pop("id", sha), "sha": sha, **meta}
        if meta["id"] in seen:
            rows.append({"frames": 0, **meta})
            continue
        try:
            mel = _mel(blob, config)
        except Exception:  # a broken or empty file
            failed += 1
            continue
        if len(mel) < 10:
            failed += 1
            continue
        seen.add(meta["id"])
        mels.append(mel)
        rows.append({"frames": len(mel), **meta})
    np.save(prefix + ".tmp.npy", np.concatenate(mels) if mels else np.zeros((0, config.n_mels), np.float16))
    write_jsonl(prefix + ".jsonl.tmp", rows)
    os.replace(prefix + ".tmp.npy", prefix + ".npy")
    os.replace(prefix + ".jsonl.tmp", prefix + ".jsonl")
    return len(rows), failed


def _mel_blobs(args):
    """(prefix, [(meta, audio bytes)]) -> the same part files as _mel_part (for audio that is not in parquet)."""
    prefix, items = args
    import torch
    torch.set_num_threads(1)
    from tiny_embedder.config import ModelConfig
    config = ModelConfig(modality="audio")
    mels, rows, failed = [], [], 0
    for meta, blob in items:
        try:
            mel = _mel(blob, config)
        except Exception:
            failed += 1
            continue
        mels.append(mel)
        rows.append({"frames": len(mel), **meta})
    np.save(prefix + ".npy", np.concatenate(mels) if mels else np.zeros((0, config.n_mels), np.float16))
    write_jsonl(prefix + ".jsonl", rows)
    return len(rows), failed


def pool_map(fn, jobs, workers, ordered=True):
    """fn over jobs in `workers` processes (spawned: no fork of a big parent), or inline with workers=0."""
    if workers <= 0:
        yield from map(fn, jobs)
        return
    with get_context("spawn").Pool(workers, maxtasksperchild=8) as pool:
        yield from (pool.imap if ordered else pool.imap_unordered)(fn, jobs)


def convert_shards(source, files, raw, workers=4):
    """Every shard -> data/raw/<source>/<k>.{npy,jsonl}; parts already there are kept (resumable)."""
    os.makedirs(raw, exist_ok=True)
    jobs = [(source, f, os.path.join(raw, f"{k:05d}")) for k, f in enumerate(files)]
    todo = [j for j in jobs if not os.path.exists(j[2] + ".jsonl")]
    t0, failed = time.time(), 0
    print(f"  {len(files)} shards, {len(files) - len(todo)} already converted", flush=True)
    for k, (n, bad) in enumerate(pool_map(_mel_part, todo, workers, ordered=False)):
        failed += bad
        print(f"  shard {k + 1} / {len(todo)}: {n} rows ({time.time() - t0:.0f}s)", flush=True)
    if failed:
        print(f"  {failed} clips could not be decoded: skipped")
    return [j[2] for j in jobs]


def join_parts(out, parts, route, merge=False):
    """
    Part files -> data/audio/<name>_mel.npy + <name>.jsonl ({"offset", "frames", **meta}) for every name that
    route(meta) returns (None: dropped). merge: rows with the same "id" are one clip with all their captions.
    The mels are copied through a memory map, part by part.
    """
    from numpy.lib.format import open_memmap
    rows = []  # (part, start frame in the part, meta)
    for p in parts:
        start = 0
        for r in load_jsonl(p + ".jsonl"):
            rows.append((p, start, r))
            start += r["frames"]
    if merge:
        first, caps = {}, defaultdict(list)
        for p, s, r in rows:
            caps[r["id"]] += r.get("captions", [])
            if r["frames"] and r["id"] not in first:
                first[r["id"]] = (p, s, r)
        rows = [(p, s, {**r, "captions": clean_captions(caps[r["id"]])}) for p, s, r in first.values()]
    by_name = defaultdict(list)
    for p, s, r in rows:
        name, meta = route(r)
        if name:
            by_name[name].append((p, s, meta))
    n_mels = np.load(parts[0] + ".npy", mmap_mode="r").shape[1]
    for name, items in by_name.items():
        total = sum(m["frames"] for _, _, m in items)
        mel = open_memmap(os.path.join(out, f"{name}_mel.npy.tmp"), mode="w+", dtype=np.float16, shape=(total, n_mels))
        out_rows, offset, cache = [], 0, {}
        for p, s, meta in items:
            if p not in cache:
                cache = {p: np.load(p + ".npy", mmap_mode="r")}
            n = meta["frames"]
            mel[offset:offset + n] = cache[p][s:s + n]
            out_rows.append({"offset": offset, **meta, "seconds": round(n / 100, 2)})
            offset += n
        mel.flush()
        del mel
        os.replace(os.path.join(out, f"{name}_mel.npy.tmp"), os.path.join(out, f"{name}_mel.npy"))
        write_jsonl(os.path.join(out, f"{name}.jsonl"), out_rows)
        caps = sum(len(r.get("captions", [])) for r in out_rows)
        print(f"  {name}: {len(out_rows)} clips, {caps} captions, {offset / 100 / 3600:.1f} h")
        log_files(os.path.join(out, f"{name}_mel.npy"), os.path.join(out, f"{name}.jsonl"))
    return by_name


def done(out, *names):
    return all(os.path.exists(os.path.join(out, f"{n}.jsonl")) for n in names)


def prepare_clap_source(out, raw_root, source, repo, splits, workers=4):
    """
    A CLAPv2 caption set: splits = {output name: (Hub prefix, number of shards or None for all)}.
    Shards of a split are a seeded random pick of the sorted list.
    """
    if done(out, *splits):
        print(f"{source}: kept " + ", ".join(splits))
        return
    for name, (prefix, n) in splits.items():
        if done(out, name):
            continue
        print(f"{source} -> {name} ({repo}/{prefix}, {n or 'all'} shards)")
        files = hub_download(repo, pick(hub_list(repo, prefix), n or 10 ** 9))
        parts = convert_shards(source, files, os.path.join(raw_root, name), workers)
        join_parts(out, parts, lambda r, name=name: (name, r), merge=True)


def prepare_audiocaps(out, raw_root, workers=4, n_train_shards=200):
    """
    AudioCaps: test and valid whole, a seeded 200 of the 492 train shards. CLAPv2 keeps no YouTube ids (one row per
    caption, "index" is a constant), so clips are grouped by the hash of their audio, and a train clip whose audio is
    also in test / valid (or in the MusicCaps test set) is dropped.
    """
    splits = {"audiocaps_test": "data/test/", "audiocaps_val": "data/valid/"}
    for name, prefix in splits.items():
        if done(out, name):
            continue
        print(f"audiocaps -> {name} (CLAPv2/AudioCaps/{prefix})")
        files = hub_download("CLAPv2/AudioCaps", hub_list("CLAPv2/AudioCaps", prefix))
        parts = convert_shards("audiocaps", files, os.path.join(raw_root, name), workers)
        join_parts(out, parts, lambda r, name=name: (name, r), merge=True)
    if done(out, "audiocaps_train"):
        print("audiocaps: kept audiocaps_train")
        return
    held = {r.get("sha") for n in ("audiocaps_test", "audiocaps_val", "musiccaps_test")
            if done(out, n) for r in load_jsonl(os.path.join(out, f"{n}.jsonl"))}
    print(f"audiocaps -> audiocaps_train ({n_train_shards} of 492 shards)")
    files = hub_download("CLAPv2/AudioCaps", pick(hub_list("CLAPv2/AudioCaps", "data/train/"), n_train_shards))
    parts = convert_shards("audiocaps", files, os.path.join(raw_root, "audiocaps_train"), workers)
    dropped = Counter()

    def route(r):
        if r["sha"] in held:
            dropped["held"] += 1
            return None, r
        return "audiocaps_train", r
    join_parts(out, parts, route, merge=True)
    print(f"  {dropped['held']} train clips dropped: the same audio is in a test / validation set")


def prepare_musiccaps(out, raw_root, workers=4, test_frac=0.15, seed=0):
    """MusicCaps: a seeded 15% of the clips -> musiccaps_test (expert caption only), the rest -> musiccaps_train
    (caption + its aspect list as a second, keyword-style caption)."""
    if done(out, "musiccaps_train", "musiccaps_test"):
        print("musiccaps: kept musiccaps_train, musiccaps_test")
        return
    print("musiccaps (CLAPv2/MusicCaps, 11 files)")
    files = hub_files("CLAPv2/MusicCaps", "*.parquet")
    parts = convert_shards("musiccaps", files, os.path.join(raw_root, "musiccaps"), workers)
    ids = sorted({r["id"] for p in parts for r in load_jsonl(p + ".jsonl")})
    test = set(random.Random(seed).sample(ids, round(test_frac * len(ids))))

    def route(r):
        aspects = r.pop("aspects", "")
        if r["id"] in test:
            return "musiccaps_test", r
        return "musiccaps_train", {**r, "captions": clean_captions(r["captions"] + ([aspects] if aspects else []))}
    join_parts(out, parts, route, merge=True)


def prepare_songdescriber(out, raw_root, workers=4):
    if done(out, "songdescriber_train"):
        print("songdescriber: kept songdescriber_train")
        return
    print("songdescriber (renumics/song-describer-dataset)")
    files = hub_files("renumics/song-describer-dataset", "data/*.parquet")
    parts = convert_shards("songdescriber", files, os.path.join(raw_root, "songdescriber"), workers)
    join_parts(out, parts, lambda r: ("songdescriber_train", r), merge=True)


def fma_genres(path=None):
    """genre_mapping.json {"genres": [...], "genre_to_id": {"Electronic": 0, ...}} -> {id: name}."""
    mapping = json.load(open(path or hub_files("rpmon/fma-genre-classification", "genre_mapping.json")[0]))
    return {int(v): k for k, v in mapping["genre_to_id"].items()}


def prepare_fma(out, raw_root, workers=4):
    if done(out, "fma_train"):
        print("fma: kept fma_train")
        return
    print("fma (rpmon/fma-genre-classification: train + validation, genre prompts)")
    genres = fma_genres()
    files = hub_files("rpmon/fma-genre-classification", "data/*.parquet")
    parts = convert_shards("fma", files, os.path.join(raw_root, "fma"), workers)
    join_parts(out, parts, lambda r: ("fma_train", {**r, "category": genres[r["label"]].lower().replace("-", " ")}))


GTZAN_NAMES = {"hiphop": "hip hop"}


def tar_wavs(path, per_part):
    """Lists of per_part (meta, wav bytes) from a .tar.gz, read as a stream (never extracted to disk)."""
    part = []
    with tarfile.open(path, mode="r|gz") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".wav") and "/._" not in m.name:
                genre = os.path.basename(os.path.dirname(m.name))
                part.append(({"id": os.path.basename(m.name), "genre": genre}, tar.extractfile(m).read()))
                if len(part) == per_part:
                    yield part
                    part = []
    if part:
        yield part


def prepare_gtzan(out, raw_root, workers=4, per_part=25, path=None):
    """GTZAN genres.tar.gz (genres/<genre>/<genre>.000NN.wav): streamed, `workers` parts in memory at a time."""
    if done(out, "gtzan"):
        print("gtzan: kept gtzan")
        return
    print("gtzan (marsyas/gtzan, never trained on)")
    path = path or hub_files("marsyas/gtzan", "data/genres.tar.gz")[0]
    raw = os.path.join(raw_root, "gtzan")
    os.makedirs(raw, exist_ok=True)
    prefixes, failed, k = [], 0, 0
    for window in list_window(tar_wavs(path, per_part), max(1, workers)):
        jobs = []
        for items in window:
            jobs.append((os.path.join(raw, f"{k:05d}"), items))
            k += 1
        prefixes += [j[0] for j in jobs]
        failed += sum(b for _, b in pool_map(_mel_blobs, jobs, workers))
        print(f"  {sum(len(i) for _, i in jobs)} more files ({len(prefixes)} parts)", flush=True)
        del jobs, window
    if failed:
        print(f"  {failed} files could not be decoded: skipped")
    genres = sorted({r["genre"] for p in prefixes for r in load_jsonl(p + ".jsonl")})
    join_parts(out, sorted(prefixes), lambda r: ("gtzan", {**r, "label": genres.index(r["genre"]),
                                                           "category": GTZAN_NAMES.get(r["genre"], r["genre"])}))


def save_mels(out, name, items, meta_fn):
    mels = [m for m, _ in items]
    offsets = np.cumsum([0] + [len(m) for m in mels])
    np.save(os.path.join(out, f"{name}_mel.npy"), np.concatenate(mels))
    rows = [{"offset": int(offsets[i]), "frames": len(mels[i]), **meta_fn(meta)} for i, (_, meta) in enumerate(items)]
    write_jsonl(os.path.join(out, f"{name}.jsonl"), rows)
    return mels


def prepare_audio(out, workers=4):
    """Clotho (train / val / test) and ESC-50."""
    if done(out, "train", "val", "test", "esc50") and os.path.exists(os.path.join(out, "stats.json")):
        print("Clotho + ESC-50: kept data/audio/{train,val,test,esc50}")
        return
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


# ---------------------------------------------------------------------------------------------- summary
def count_jsonl(path):
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            n += bool(line.strip())
    return n


# every prepared file: (modality, source, file stem, role); role "train" / "val" (model selection) / "test"
FILES = [
    ("text", "msmarco", "train.jsonl:msmarco", "train"), ("text", "squad", "train.jsonl:squad", "train"),
    ("text", "nq", "train_nq.jsonl", "train"), ("text", "gooaq", "train_gooaq.jsonl", "train"),
    ("text", "msmarco", "val_msmarco.jsonl", "val"), ("text", "squad", "val_squad.jsonl", "val"),
    ("text", "nq", "val_nq.jsonl", "val"), ("text", "gooaq", "val_gooaq.jsonl", "val"),
    ("image", "flickr30k", "train", "train"), ("image", "flickr30k", "val", "val"), ("image", "flickr30k", "test", "test"),
    ("image", "coco", "coco_train", "train"), ("image", "coco", "coco_val", "val"), ("image", "coco", "coco_test", "test"),
    ("image", "tinyimagenet", "tinyimagenet_train", "train"), ("image", "tinyimagenet", "tinyimagenet_val", "test"),
    ("image", "cifar100", "cifar100_train", "train"), ("image", "cifar100", "cifar100_test", "test"),
    ("image", "cifar10", "cifar10", "test"),
    ("audio", "clotho", "train", "train"), ("audio", "clotho", "val", "val"), ("audio", "clotho", "test", "test"),
    ("audio", "audiocaps", "audiocaps_train", "train"), ("audio", "audiocaps", "audiocaps_val", "val"),
    ("audio", "audiocaps", "audiocaps_test", "test"), ("audio", "macs", "macs_train", "train"),
    ("audio", "wavtext5k", "wavtext5k_train", "train"), ("audio", "musiccaps", "musiccaps_train", "train"),
    ("audio", "musiccaps", "musiccaps_test", "test"), ("audio", "songdescriber", "songdescriber_train", "train"),
    ("audio", "fma", "fma_train", "train"), ("audio", "gtzan", "gtzan", "test"), ("audio", "esc50", "esc50", "test"),
]


def summary(data_dir, path=None):
    """Count what is on disk (never estimates) -> data/sources.json: one row per prepared file."""
    out = []
    for modality, source, stem, role in FILES:
        d = os.path.join(data_dir, modality)
        if modality == "text":
            name, _, only = stem.partition(":")
            f = os.path.join(d, name)
            if not os.path.exists(f):
                continue
            n = 0
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip() and (not only or f'"source": "{only}"' in line):
                        n += 1
            out.append({"modality": modality, "source": source, "file": name, "role": role, "rows": n,
                        "bytes": size_of([f]) if not only else None})
            continue
        f = os.path.join(d, f"{stem}.jsonl")
        if not os.path.exists(f):
            continue
        rows = load_jsonl(f)
        media = os.path.join(d, f"{stem}.npy" if modality == "image" else f"{stem}_mel.npy")
        row = {"modality": modality, "source": source, "file": stem, "role": role, "items": len(rows),
               "bytes": size_of([f, media])}
        if any("captions" in r for r in rows):
            row["captions"] = sum(len(r.get("captions", [])) for r in rows)
        if any("label" in r for r in rows):
            row["classes"] = len({r["label"] for r in rows})
        if modality == "audio":
            row["hours"] = round(sum(r["frames"] for r in rows) / 100 / 3600, 1)
        out.append(row)
    for d in sorted(glob.glob(os.path.join(data_dir, "text", "eval", "*"))):
        out.append({"modality": "text", "source": os.path.basename(d), "file": f"eval/{os.path.basename(d)}",
                    "role": "test", "rows": count_jsonl(os.path.join(d, "queries.jsonl")),
                    "documents": count_jsonl(os.path.join(d, "corpus.jsonl"))})
    path = path or os.path.join(data_dir, "sources.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for r in out:
        n = r.get("items", r.get("rows"))
        print(f"  {r['modality']:5s} {r['role']:5s} {r['file']:22s} {n:>8,}" + (f"  {human(r['bytes'])}" if r.get("bytes") else ""))
    print(f"-> {path}")
    return out


def parse_only(only):
    parts = set()
    for p in only.split(","):
        p = p.strip()
        if p == "image_search":
            p = "cifar10"
        parts |= set(MODALITIES.get(p, [p]))
    unknown = parts - {s for v in MODALITIES.values() for s in v}
    assert not unknown, f"unknown source(s) {sorted(unknown)}: choose from {MODALITIES}"
    return parts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--only", default="text,image,audio", help="modalities and / or sources, comma separated")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary", action="store_true", help="only count the prepared files -> data/sources.json")
    args = parser.parse_args(argv)
    if args.summary:
        return summary(args.data_dir)
    parts = parse_only(args.only)
    text, image, audio = (os.path.join(args.data_dir, m) for m in ("text", "image", "audio"))
    raw = os.path.join(args.data_dir, "raw")
    w = args.workers
    t0 = time.time()
    if parts & set(TEXT_SOURCES):
        prepare_text_sources(text, parts)
    steps = [("flickr30k", lambda: prepare_flickr(image, w)), ("coco", lambda: prepare_coco(image, w)),
             ("tinyimagenet", lambda: prepare_tinyimagenet(image, w)), ("cifar100", lambda: prepare_cifar100(image, w)),
             ("cifar10", lambda: prepare_image_search(image)), ("clotho", lambda: prepare_audio(audio, w)),
             ("musiccaps", lambda: prepare_musiccaps(audio, raw, w)),  # before AudioCaps: its test ids are held out
             ("audiocaps", lambda: prepare_audiocaps(audio, raw, w)),
             ("macs", lambda: prepare_clap_source(audio, raw, "macs", "CLAPv2/MACS", {"macs_train": ("data/train/", None)}, w)),
             ("wavtext5k", lambda: prepare_clap_source(audio, raw, "wavtext5k", "CLAPv2/WavText5K",
                                                       {"wavtext5k_train": ("data/train/", None)}, w)),
             ("songdescriber", lambda: prepare_songdescriber(audio, raw, w)), ("fma", lambda: prepare_fma(audio, raw, w)),
             ("gtzan", lambda: prepare_gtzan(audio, raw, w))]
    for name, fn in steps:
        if name in parts:
            os.makedirs(image if name in IMAGE_SOURCES else audio, exist_ok=True)
            fn()
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    summary(args.data_dir)


if __name__ == "__main__":
    main()
