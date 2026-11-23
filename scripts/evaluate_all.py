"""
The benchmark: every trained embedder on data never used for training, next to baselines.
Writes docs/assets/results.json (read by the project page and scripts/plot_metrics.py); sections already in the
file are kept, so one modality can be measured at a time.

    python scripts/evaluate_all.py                       # text, image, audio
    python scripts/evaluate_all.py --only text --minilm  # + all-MiniLM-L6-v2 as a (much bigger) reference

    text   SQuAD dev (question -> paragraph, 2,067 paragraphs), MS MARCO dev subset (2,000 queries, ~16k passages),
           SciFact (out of domain): Recall@1/5/10/100, MRR@10, nDCG@10
           BM25 | tiny-bert mean-pooled, no contrastive training | text_scratch (no pre-training) | text
    image  Flickr30k test (1,000 images, 5,000 captions) and COCO Karpathy test (5,000 images, 25,000 captions):
           text->image and image->text Recall@1/5/10
           chance | untrained (random weights) | image_scratch (text tower not pre-trained) | image
           CIFAR-100 test (10,000 images, 100 classes) and Tiny-ImageNet validation (10,000 images, 200 classes):
           zero-shot classification from text prompts (the mean vector of the 8 PROMPTS["image"]), top-1 / top-5
           CIFAR-10 (2,000 images, 10 classes, never trained on): image->image class retrieval mAP and P@10:
           colour histogram + cosine | untrained | image_scratch | image
    audio  Clotho test (1,045 clips), AudioCaps test and MusicCaps held-out 15%: text->audio and audio->text
           Recall@1/5/10:  chance | untrained | audio_scratch | audio
           ESC-50 (2,000 clips, 50 classes, never trained on): zero-shot accuracy from "the sound of <class>",
           audio->audio class retrieval mAP and P@10: log-mel statistics + cosine | untrained | audio_scratch | audio
           GTZAN (1,000 clips, 10 genres, never trained on): zero-shot genre (PROMPTS["music"]), music->music mAP, P@10

    --limit N  caps every image / audio test set to its first N items (a quick check, not the benchmark)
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
from tiny_embedder.data import AudioCaptions, ImageCaptions, load_jsonl, prompt_texts
from tiny_embedder.metrics import chance_metrics, ranking_metrics, retrieval_metrics
from tiny_embedder.model import build_model
from tiny_embedder.runtime import resolve_device
from tiny_embedder.training import audio_text_eval, autocast, image_text_eval

# NO_BERT=1 (tiny-bert not trained yet): the "main" models start from random weights
INIT = "random init" if os.environ.get("NO_BERT") == "1" else "tiny-bert init"

TEXT_MODELS = {"text": f"tiny-embedder text ({INIT})", "text_scratch": "same model, no pre-training"}
TOWER = "random init" if os.environ.get("NO_BERT") == "1" else "tiny-bert text tower"
IMAGE_MODELS = {"image": f"tiny-embedder image ({TOWER})", "image_scratch": "same model, text tower not pre-trained"}
AUDIO_MODELS = {"audio": f"tiny-embedder audio ({TOWER})", "audio_scratch": "same model, text tower not pre-trained"}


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


def limited(rows, args):
    return rows[:args.limit] if args.limit else rows


def models_for(args, names, device):
    """(name, label, model, tokenizer) of every checkpoint found, + the untrained architecture of the first one."""
    found = [(n, l) for n, l in names.items() if os.path.exists(os.path.join(args.ckpt_dir, f"{n}.pt"))]
    for name, label in found:
        m, tok, _ = load_checkpoint(os.path.join(args.ckpt_dir, f"{name}.pt"), device)
        yield name, label, m, tok
    if found:
        m, tok, _ = untrained(os.path.join(args.ckpt_dir, f"{found[0][0]}.pt"), device)
        yield "untrained", "untrained (random weights)", m, tok


def caption_set(args, device, d, stem, names, Data, measure, label):
    """A held-out captioned test set (<stem>.jsonl + its media) -> text <-> media Recall@k of every model."""
    if not os.path.exists(os.path.join(d, f"{stem}.jsonl")):
        return None
    rows = limited(load_jsonl(os.path.join(d, f"{stem}.jsonl")), args)
    media = np.load(os.path.join(d, f"{stem}.npy" if Data is ImageCaptions else f"{stem}_mel.npy"), mmap_mode="r")
    print(label)
    size = (lambda m: m.config.image_size) if Data is ImageCaptions else (lambda m: m.config.clip_frames)
    make = lambda m, tok: Data(media, rows, tok, size(m), None, m.config.text_max_len)  # noqa: E731
    return cross_modal(args, device, Data.__name__, names, make, measure, len(rows))


def zero_shot(V, T_prompts, labels, ks=(1, 5)):
    """V (n, d) media vectors, T_prompts (C, P, d) prompt vectors per class (averaged, renormalised) -> top-k accuracy."""
    T = T_prompts.mean(1)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    order = np.argsort(-(V @ T.T), axis=1)
    return {f"top{k}": float((order[:, :k] == labels[:, None]).any(1).mean()) for k in ks}


def encode_prompts(m, tok, names, kind, device):
    P = prompt_texts(names, kind)
    T = encode_texts(m, tok, [p for ps in P for p in ps], device, m.config.text_max_len)
    return T.reshape(len(P), len(P[0]), -1)


def class_names(rows):
    classes = {r["label"]: r["category"].replace("_", " ") for r in rows}
    return [classes[k] for k in sorted(classes)]


def eval_image_classes(args, device, d, stem):
    """Zero-shot classification of a held-out class set (CIFAR-100 test, Tiny-ImageNet val): top-1 / top-5."""
    if not os.path.exists(os.path.join(d, f"{stem}.jsonl")):
        return None
    rows = limited(load_jsonl(os.path.join(d, f"{stem}.jsonl")), args)
    images = np.load(os.path.join(d, f"{stem}.npy"), mmap_mode="r")
    labels = np.array([r["label"] for r in rows])
    names = class_names(load_jsonl(os.path.join(d, f"{stem}.jsonl")))
    print(f"{stem}: zero-shot, {len(rows)} images, {len(names)} classes")
    res = {"n_images": len(rows), "n_classes": len(names), "models": {
        "chance": {"label": "chance", "top1": 1 / len(names), "top5": min(5, len(names)) / len(names)}}}
    for name, label, m, tok in models_for(args, IMAGE_MODELS, device):
        size = m.config.image_size
        top = (images.shape[1] - size) // 2
        V = encode_pixels(m, np.ascontiguousarray(images[:len(rows), top:top + size, top:top + size]), device)
        res["models"][name] = {"label": label, **zero_shot(V, encode_prompts(m, tok, names, "image", device), labels)}
    for name, m in res["models"].items():
        print(f"  {name:14s} top1 {m['top1']:.3f} top5 {m['top5']:.3f}", flush=True)
    return res


def eval_image(args, device):
    d = os.path.join(args.data_dir, "image")
    out = {}
    for key, stem, label in (("flickr30k_test", "test", "Flickr30k test"), ("coco_test", "coco_test", "COCO test (Karpathy 5k)")):
        r = caption_set(args, device, d, stem, IMAGE_MODELS, ImageCaptions, image_text_eval, label)
        if r is not None:
            out[key] = r
    for key, stem in (("cifar100", "cifar100_test"), ("tinyimagenet", "tinyimagenet_val")):
        r = eval_image_classes(args, device, d, stem)
        if r is not None:
            out[key] = r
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
    if args.limit:
        images, labels = images[:args.limit], labels[:args.limit]
    n_same = (labels == labels[0]).sum() - 1
    res = {"n_images": len(labels), "n_classes": int(len(set(labels))), "models": {}}
    res["models"]["chance"] = {"label": "chance", "mAP": n_same / (len(labels) - 1), "P@10": n_same / (len(labels) - 1)}
    H = colour_histogram(images)
    mAP, p10 = average_precision(H @ H.T, labels)
    res["models"]["colour_hist"] = {"label": "colour histogram + cosine", "mAP": mAP, "P@10": p10}
    for name, label, m, _ in models_for(args, IMAGE_MODELS, device):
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


def eval_audio_classes(args, device, d, stem, prompt):
    """
    A held-out class set of clips (ESC-50 sounds, GTZAN genres): zero-shot accuracy (the class whose prompt is
    closest; prompt = a template, or "music" for the mean of PROMPTS["music"]) and clip -> clip mAP / P@10.
    """
    if not os.path.exists(os.path.join(d, f"{stem}.jsonl")):
        return None
    mels = np.load(os.path.join(d, f"{stem}_mel.npy"), mmap_mode="r")
    all_rows = load_jsonl(os.path.join(d, f"{stem}.jsonl"))
    rows = limited(all_rows, args)
    labels = np.array([r["label"] for r in rows])
    names = class_names(all_rows)
    clips = [np.asarray(mels[r["offset"]:r["offset"] + r["frames"]], dtype=np.float32) for r in rows]
    res = {"n_clips": len(rows), "n_classes": len(names), "models": {}}

    # log-mel statistics: mean and std of every mel band over time, z-scored over the dataset, cosine
    stats = np.stack([np.concatenate([c.mean(0), c.std(0)]) for c in clips])
    stats = (stats - stats.mean(0)) / (stats.std(0) + 1e-6)
    stats /= np.linalg.norm(stats, axis=1, keepdims=True)
    mAP, p10 = average_precision(stats @ stats.T, labels)
    res["models"]["mel_stats"] = {"label": "log-mel statistics + cosine", "mAP": mAP, "P@10": p10}
    same = float(np.mean([(labels == y).sum() - 1 for y in labels]) / max(1, len(labels) - 1))
    res["models"]["chance"] = {"label": "chance", "zero_shot_acc": 1 / len(names), "mAP": same, "P@10": same}

    for name, label, m, tok in models_for(args, AUDIO_MODELS, device):
        A = encode_mels(m, clips, device)
        if prompt == "music":
            acc = zero_shot(A, encode_prompts(m, tok, names, "music", device), labels, ks=(1,))["top1"]
        else:
            T = encode_texts(m, tok, [prompt.format(c) for c in names], device, m.config.text_max_len)
            acc = float(((A @ T.T).argmax(1) == labels).mean())
        mAP, p10 = average_precision(A @ A.T, labels)
        res["models"][name] = {"label": label, "zero_shot_acc": acc, "mAP": mAP, "P@10": p10}
    for name, m in res["models"].items():
        print(f"  {name:14s} " + " ".join(f"{k} {v:.3f}" for k, v in m.items() if k != "label"), flush=True)
    return res


def eval_audio(args, device):
    d = os.path.join(args.data_dir, "audio")
    out = {}
    for key, stem, label in (("clotho_test", "test", "Clotho test"), ("audiocaps_test", "audiocaps_test", "AudioCaps test"),
                             ("musiccaps_test", "musiccaps_test", "MusicCaps held-out 15% (music)")):
        r = caption_set(args, device, d, stem, AUDIO_MODELS, AudioCaptions, audio_text_eval, label)
        if r is not None:
            out[key] = r
    print("ESC-50 (zero-shot)")
    r = eval_audio_classes(args, device, d, "esc50", "the sound of {}")
    if r is not None:
        out["esc50"] = r
    print("GTZAN (zero-shot genre, music -> music)")
    r = eval_audio_classes(args, device, d, "gtzan", "music")
    if r is not None:
        out["gtzan"] = r
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--bert_ckpt", default=BERT_CKPT, help="the raw tiny-bert baseline")
    parser.add_argument("--only", default="text,image,audio")
    parser.add_argument("--minilm", action="store_true", help="also all-MiniLM-L6-v2 (needs sentence-transformers)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=0, help="at most this many items per image / audio test set")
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
