"""
The benchmark: every trained embedder on data never used for training, next to baselines.
Writes docs/assets/results.json (read by the project page and scripts/plot_metrics.py); sections already in the
file are kept, so one modality can be measured at a time.

    python scripts/evaluate_all.py                       # text, image, audio
    python scripts/evaluate_all.py --only text --minilm  # + all-MiniLM-L6-v2 as a (much bigger) reference

    text   SQuAD dev (question -> paragraph, 2,067 paragraphs), MS MARCO dev subset (2,000 queries, ~16k passages),
           SciFact (out of domain): Recall@1/5/10/100, MRR@10, nDCG@10
           BM25 | tiny-bert mean-pooled, no contrastive training | text_scratch (no pre-training) | text
    image  Flickr30k test (1,000 images, 5,000 captions): text->image and image->text Recall@1/5/10
           chance | untrained (random weights) | image_scratch (text tower not pre-trained) | image
           CIFAR-10 (2,000 images, 10 classes, never trained on): image->image class retrieval mAP and P@10:
           colour histogram + cosine | untrained | image_scratch | image
    audio  Clotho test (1,045 clips): text->audio and audio->text Recall@1/5/10
           chance | untrained | audio_scratch | audio
           ESC-50 (2,000 clips, 50 classes, never trained on): zero-shot accuracy from "the sound of <class>",
           audio->audio class retrieval mAP and P@10: log-mel statistics + cosine | untrained | audio_scratch | audio
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from tiny_bert import load_checkpoint as load_bert
from tiny_embedder.api import encode_mels, encode_pixels, encode_texts
from tiny_embedder.bm25 import BM25
from tiny_embedder.checkpoint import load_checkpoint
from tiny_embedder.config import BERT_CKPT
from tiny_embedder.data import AudioCaptions, ImageCaptions, load_jsonl
from tiny_embedder.metrics import chance_metrics, ranking_metrics, retrieval_metrics
from tiny_embedder.model import build_model
from tiny_embedder.runtime import resolve_device
from tiny_embedder.training import audio_text_eval, autocast, image_text_eval

TEXT_MODELS = {"text": "tiny-embedder text (tiny-bert init)", "text_scratch": "same model, no pre-training"}
IMAGE_MODELS = {"image": "tiny-embedder image (tiny-bert text tower)", "image_scratch": "same model, text tower not pre-trained"}
AUDIO_MODELS = {"audio": "tiny-embedder audio (tiny-bert text tower)", "audio_scratch": "same model, text tower not pre-trained"}


class RawBert:
    """tiny-bert as it comes out of pre-training: mean of the token vectors, L2-normalised."""

    def __init__(self, bert):
        self.bert = bert
        self.config = SimpleNamespace(proj_dim=bert.config.n_embd)

    def encode_text(self, idx):
        return self.bert.embed(idx, "mean", True)


def params(model):
    return sum(p.numel() for p in model.parameters())


def untrained(path, device):
    """The architecture of a checkpoint with fresh random weights (the floor: what training adds)."""
    model, tok, ckpt = load_checkpoint(path, "cpu")
    torch.manual_seed(0)
    return build_model(model.config, model.bert_config).to(device).eval(), tok, ckpt


def train_minutes(ckpt_dir, name):
    path = os.path.join(ckpt_dir, f"{name}.pt.metrics.jsonl")
    if not os.path.exists(path):
        return None
    rows = [json.loads(line) for line in open(path)]
    ms = [r["ms_per_step"] for r in rows if r["kind"] == "train"]
    steps = max((r["step"] for r in rows), default=0)
    return round(float(np.median(ms)) * steps / 60000, 1) if ms else None


# ---------------------------------------------------------------------------------------------- text
def load_eval_set(d):
    corpus = load_jsonl(os.path.join(d, "corpus.jsonl"))
    queries = load_jsonl(os.path.join(d, "queries.jsonl"))
    qrels = json.load(open(os.path.join(d, "qrels.json")))
    where = {r["id"]: i for i, r in enumerate(corpus)}
    relevant = [{where[k]: v for k, v in qrels[q["id"]].items() if k in where and v > 0} for q in queries]
    return [r["text"] for r in corpus], [q["text"] for q in queries], relevant


def eval_text(args, device):
    sets = ["squad_dev", "msmarco_dev", "scifact"]
    data = {s: load_eval_set(os.path.join(args.data_dir, "text", "eval", s)) for s in sets}
    models = {}  # name -> (label, encode function(texts, max_len) -> vectors, n params)
    for name, label in TEXT_MODELS.items():
        path = os.path.join(args.ckpt_dir, f"{name}.pt")
        if os.path.exists(path):
            m, tok, _ = load_checkpoint(path, device)
            models[name] = (label, lambda t, L, m=m, tok=tok: encode_texts(m, tok, t, device, L), params(m))
    bert_path = os.path.expanduser(args.bert_ckpt)
    if os.path.exists(bert_path):
        bert, btok, _ = load_bert(bert_path, device)
        raw = RawBert(bert)
        models["tiny_bert_raw"] = ("tiny-bert mean-pooled, no contrastive training",
                                   lambda t, L: encode_texts(raw, btok, t, device, L), params(bert))
    if args.minilm:
        try:
            from sentence_transformers import SentenceTransformer
            st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
            models["minilm"] = ("all-MiniLM-L6-v2 (reference: 22M params, pre-trained on ~1B pairs)",
                                lambda t, L: st.encode(t, batch_size=128, normalize_embeddings=True), params(st))
        except Exception as e:  # optional reference, reported if it cannot run
            print(f"all-MiniLM-L6-v2 skipped: {type(e).__name__}: {e}")

    out = {}
    for s, (corpus, queries, relevant) in data.items():
        res = {"n_queries": len(queries), "n_docs": len(corpus), "models": {}}
        t = time.time()
        res["models"]["bm25"] = {"label": "BM25", **ranking_metrics(BM25(corpus).top_k(queries, 100), relevant)}
        print(f"{s}: {len(queries)} queries, {len(corpus)} docs | BM25 R@10 {res['models']['bm25']['R@10']:.3f} "
              f"({time.time() - t:.0f}s)", flush=True)
        for name, (label, enc, n) in models.items():
            t = time.time()
            D, Q = enc(corpus, 192), enc(queries, 48 if s != "scifact" else 96)
            m = retrieval_metrics(Q, D, relevant, device=device)
            res["models"][name] = {"label": label, "params": n, **m}
            print(f"  {name:14s} R@1 {m['R@1']:.3f} R@10 {m['R@10']:.3f} R@100 {m['R@100']:.3f} "
                  f"MRR@10 {m['MRR@10']:.3f} nDCG@10 {m['nDCG@10']:.3f} ({time.time() - t:.0f}s)", flush=True)
        out[s] = res
    out["train_minutes"] = {n: train_minutes(args.ckpt_dir, n) for n in TEXT_MODELS}
    return out


# ---------------------------------------------------------------------------------------------- image / audio
def cross_modal(args, device, modality, names, make_data, measure, n_items):
    out = {"models": {}}
    first = None
    for name, label in names.items():
        path = os.path.join(args.ckpt_dir, f"{name}.pt")
        if not os.path.exists(path):
            continue
        m, tok, _ = load_checkpoint(path, device)
        data = make_data(m, tok)
        ctx = autocast(device)
        out["models"][name] = {"label": label, "params": params(m), **measure(m, data, device, ctx)}
        print(f"  {name:14s} {fmt(out['models'][name])}", flush=True)
        if first is None:
            first = (path, data)
    if first:
        path, data = first
        m, _, _ = untrained(path, device)
        out["models"]["untrained"] = {"label": "untrained (random weights)", **measure(m, data, device, autocast(device))}
        print(f"  {'untrained':14s} {fmt(out['models']['untrained'])}", flush=True)
        caps = sum(len(c) for c in data.caps_of)
        owner = [{i: 1} for i in range(len(data)) for _ in data.caps_of[i]]
        t2x = chance_metrics(len(data), owner)
        x2t = chance_metrics(caps, [{k: 1 for k in data.caps_of[i]} for i in range(len(data))])
        out["models"]["chance"] = {"label": "chance", **{f"text->{k}": v for k, v in t2x.items()},
                                   **{f"->text {k}": v for k, v in x2t.items()}}
        out.update(n_items=len(data), n_captions=caps)
    out["train_minutes"] = {n: train_minutes(args.ckpt_dir, n) for n in names}
    return out


def fmt(m):
    return " ".join(f"{k} {v:.3f}" for k, v in m.items() if "R@" in k)


def eval_image(args, device):
    d = os.path.join(args.data_dir, "image")
    images = np.load(os.path.join(d, "test.npy"), mmap_mode="r")
    rows = load_jsonl(os.path.join(d, "test.jsonl"))
    print("Flickr30k test")
    make = lambda m, tok: ImageCaptions(images, rows, tok, m.config.image_size, None, m.config.text_max_len)  # noqa: E731
    out = {"flickr30k_test": cross_modal(args, device, "image", IMAGE_MODELS, make, image_text_eval, len(rows))}
    if os.path.exists(os.path.join(d, "cifar10.npy")):
        out["cifar10"] = eval_image_search(args, device, d)
    return out


def colour_histogram(images, bins=8):
    """Joint RGB histogram (bins^3), square-rooted and L2-normalised: the classic no-learning image baseline."""
    q = (images.astype(np.int32) * bins) // 256  # (n, h, w, 3)
    codes = (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]
    H = np.stack([np.bincount(c.ravel(), minlength=bins ** 3) for c in codes]).astype(np.float32)
    H = np.sqrt(H / H.sum(1, keepdims=True))
    return H / np.linalg.norm(H, axis=1, keepdims=True)


def eval_image_search(args, device, d):
    """Image -> image: every CIFAR-10 image queries the 1,999 others; right = same class."""
    print("CIFAR-10 (image -> image)")
    images = np.load(os.path.join(d, "cifar10.npy"))  # (n, 108, 108, 3) uint8
    labels = np.array([r["label"] for r in load_jsonl(os.path.join(d, "cifar10.jsonl"))])
    n_same = (labels == labels[0]).sum() - 1
    res = {"n_images": len(labels), "n_classes": int(len(set(labels))), "models": {}}
    res["models"]["chance"] = {"label": "chance", "mAP": n_same / (len(labels) - 1), "P@10": n_same / (len(labels) - 1)}
    H = colour_histogram(images)
    mAP, p10 = average_precision(H @ H.T, labels)
    res["models"]["colour_hist"] = {"label": "colour histogram + cosine", "mAP": mAP, "P@10": p10}

    candidates = [(n, l) for n, l in IMAGE_MODELS.items() if os.path.exists(os.path.join(args.ckpt_dir, f"{n}.pt"))]
    if candidates:
        candidates.append(("untrained", "untrained (random weights)"))
    for name, label in candidates:
        if name == "untrained":
            m, _, _ = untrained(os.path.join(args.ckpt_dir, f"{candidates[0][0]}.pt"), device)
        else:
            m, _, _ = load_checkpoint(os.path.join(args.ckpt_dir, f"{name}.pt"), device)
        size = m.config.image_size
        top = (images.shape[1] - size) // 2  # the center crop the model was tested on
        V = encode_pixels(m, np.ascontiguousarray(images[:, top:top + size, top:top + size]), device)
        mAP, p10 = average_precision(V @ V.T, labels)
        res["models"][name] = {"label": label, "mAP": mAP, "P@10": p10}
    for name, m in res["models"].items():
        print(f"  {name:14s} " + " ".join(f"{k} {v:.3f}" for k, v in m.items() if k != "label"), flush=True)
    return res


def average_precision(sims, labels):
    """Leave-one-out class retrieval: every clip queries all the others. -> (mAP, P@10)"""
    n = len(labels)
    sims = sims.copy()
    np.fill_diagonal(sims, -np.inf)
    order = np.argsort(-sims, axis=1)[:, :n - 1]
    rel = labels[order] == labels[:, None]  # (n, n - 1)
    hits = np.cumsum(rel, axis=1)
    prec = hits / np.arange(1, n)
    ap = (prec * rel).sum(1) / rel.sum(1).clip(min=1)
    return float(ap.mean()), float(rel[:, :10].mean())


def eval_audio(args, device):
    d = os.path.join(args.data_dir, "audio")
    out = {}
    mels = np.load(os.path.join(d, "test_mel.npy"), mmap_mode="r")
    rows = load_jsonl(os.path.join(d, "test.jsonl"))
    print("Clotho test")
    make = lambda m, tok: AudioCaptions(mels, rows, tok, m.config.clip_frames, None, m.config.text_max_len)  # noqa: E731
    out["clotho_test"] = cross_modal(args, device, "audio", AUDIO_MODELS, make, audio_text_eval, len(rows))

    print("ESC-50 (zero-shot)")
    emels = np.load(os.path.join(d, "esc50_mel.npy"), mmap_mode="r")
    erows = load_jsonl(os.path.join(d, "esc50.jsonl"))
    labels = np.array([r["label"] for r in erows])
    classes = {r["label"]: r["category"].replace("_", " ") for r in erows}
    names = [classes[k] for k in sorted(classes)]
    clips = [np.asarray(emels[r["offset"]:r["offset"] + r["frames"]], dtype=np.float32) for r in erows]
    res = {"n_clips": len(erows), "n_classes": len(names), "models": {}}

    # log-mel statistics: mean and std of every mel band over time, z-scored over the dataset, cosine
    stats = np.stack([np.concatenate([c.mean(0), c.std(0)]) for c in clips])
    stats = (stats - stats.mean(0)) / (stats.std(0) + 1e-6)
    stats /= np.linalg.norm(stats, axis=1, keepdims=True)
    mAP, p10 = average_precision(stats @ stats.T, labels)
    res["models"]["mel_stats"] = {"label": "log-mel statistics + cosine", "mAP": mAP, "P@10": p10}
    res["models"]["chance"] = {"label": "chance", "zero_shot_acc": 1 / len(names), "mAP": 39 / 1999, "P@10": 39 / 1999}

    candidates = [(n, l) for n, l in AUDIO_MODELS.items() if os.path.exists(os.path.join(args.ckpt_dir, f"{n}.pt"))]
    if candidates:
        candidates.append(("untrained", "untrained (random weights)"))
    for name, label in candidates:
        if name == "untrained":
            m, tok, _ = untrained(os.path.join(args.ckpt_dir, f"{candidates[0][0]}.pt"), device)
        else:
            m, tok, _ = load_checkpoint(os.path.join(args.ckpt_dir, f"{name}.pt"), device)
        A = encode_mels(m, clips, device)
        T = encode_texts(m, tok, [f"the sound of {c}" for c in names], device, m.config.text_max_len)
        acc = float(((A @ T.T).argmax(1) == labels).mean())
        mAP, p10 = average_precision(A @ A.T, labels)
        res["models"][name] = {"label": label, "zero_shot_acc": acc, "mAP": mAP, "P@10": p10}
    for name, m in res["models"].items():
        print(f"  {name:14s} " + " ".join(f"{k} {v:.3f}" for k, v in m.items() if k != "label"), flush=True)
    out["esc50"] = res
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--bert_ckpt", default=BERT_CKPT, help="the raw tiny-bert baseline")
    parser.add_argument("--only", default="text,image,audio")
    parser.add_argument("--minilm", action="store_true", help="also all-MiniLM-L6-v2 (needs sentence-transformers)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="docs/assets/results.json")
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for part, fn in (("text", eval_text), ("image", eval_image), ("audio", eval_audio)):
        if part in args.only.split(","):
            print(f"== {part}")
            results[part] = fn(args, device)
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            json.dump(results, open(args.out, "w"), indent=1)
    print(f"-> {args.out}")
    return results


if __name__ == "__main__":
    main()
