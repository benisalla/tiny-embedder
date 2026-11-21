"""
Sanity check, on the CPU in seconds: each embedder (text, image, audio) learns to match one small batch of REAL pairs
from data/ (prepared by scripts/prepare_data.py), with tiny towers. If a model cannot overfit 16 pairs, something
is broken (loss, masking, pooling, data). Falls back to random data for a modality whose data is missing.

    python scripts/sanity_check.py                       # text tower from checkpoints/dev/bert_dev.pt
    python scripts/sanity_check.py --bert_ckpt ~/personal/tiny-bert/checkpoints/pretrain.pt

    prints, per modality: contrastive loss and in-batch Recall@1 (both ways) before / after; chance = 1 / b
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tiny_embedder.checkpoint import new_model  # noqa: E402
from tiny_embedder.config import ModelConfig  # noqa: E402
from tiny_embedder.data import load_jsonl, normalize_images  # noqa: E402

TINY = dict(proj_dim=64, enc_layer=2, enc_embd=64, enc_head=4, enc_drop_rate=0.0, text_drop_rate=0.0, text_max_len=64)


def text_batch(data_dir, tok, b, rng):
    path = os.path.join(data_dir, "text", "val_squad.jsonl")
    if os.path.exists(path):
        rows = rng.sample(load_jsonl(path), b)
        q, d = [r["query"] for r in rows], [r["pos"] for r in rows]
    else:
        q = [f"question number {i}" for i in range(b)]
        d = [f"passage {i} about topic {i * 7}" for i in range(b)]
    return tok.encode_batch(q, max_len=32), tok.encode_batch(d, max_len=64)


def image_batch(data_dir, tok, b, rng, size):
    d = os.path.join(data_dir, "image")
    if os.path.exists(os.path.join(d, "val.npy")):
        images = np.load(os.path.join(d, "val.npy"), mmap_mode="r")
        rows = load_jsonl(os.path.join(d, "val.jsonl"))
        ix = rng.sample(range(len(rows)), b)
        x = torch.from_numpy(np.stack([images[rows[i]["image"]] for i in ix]))
        x = F.interpolate(normalize_images(x), size=(size, size), mode="bilinear", antialias=True)
        caps = [rows[i]["captions"][0] for i in ix]
    else:
        x, caps = torch.randn(b, 3, size, size), [f"a photo of thing {i}" for i in range(b)]
    return x, tok.encode_batch(caps, max_len=48)


def audio_batch(data_dir, tok, b, rng, frames):
    d = os.path.join(data_dir, "audio")
    if os.path.exists(os.path.join(d, "val_mel.npy")):
        mels = np.load(os.path.join(d, "val_mel.npy"), mmap_mode="r")
        rows = load_jsonl(os.path.join(d, "val.jsonl"))
        stats = json.load(open(os.path.join(d, "stats.json")))
        ix = rng.sample(range(len(rows)), b)
        x = torch.from_numpy(np.stack([np.asarray(mels[rows[i]["offset"]:rows[i]["offset"] + frames], np.float32)
                                       for i in ix])).transpose(1, 2)
        caps = [rows[i]["captions"][0] for i in ix]
    else:
        stats = {"mel_mean": 0.0, "mel_std": 1.0}
        x, caps = torch.randn(b, 64, frames), [f"the sound of thing {i}" for i in range(b)]
    return x, torch.full((b,), frames), tok.encode_batch(caps, max_len=48), stats


@torch.no_grad()
def recall_at_1(logits):
    target = torch.arange(logits.size(0))
    b = logits.size(0)
    return (logits[:, :b].argmax(1) == target).float().mean().item(), (logits[:, :b].argmax(0) == target).float().mean().item()


def overfit(name, model, batch, steps, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.eval()
    with torch.no_grad():
        logits, loss0 = model(*batch)
    r0 = recall_at_1(logits)
    model.train()
    t = time.time()
    for _ in range(steps):
        _, loss = model(*batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        logits, loss1 = model(*batch)
    r1 = recall_at_1(logits)
    b = logits.size(0)
    ok = loss1.item() < 0.1 and min(r1) == 1.0
    print(f"{name:6s} b={b} chance R@1 {1 / b:.3f} | before: loss {loss0.item():.3f} R@1 {r0[0]:.2f}/{r0[1]:.2f} | "
          f"after {steps} steps: loss {loss1.item():.4f} R@1 {r1[0]:.2f}/{r1[1]:.2f} | {time.time() - t:.1f}s | "
          f"{'OK' if ok else 'FAILED'}", flush=True)
    return {"modality": name, "batch": b, "steps": steps, "loss_before": loss0.item(), "loss_after": loss1.item(),
            "recall1_before": r0, "recall1_after": r1, "ok": ok}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bert_ckpt", default="checkpoints/dev/bert_dev.pt", help="text tower (tiny-bert checkpoint)")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--only", default="text,image,audio")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="", help="optional json file for the results")
    args = parser.parse_args(argv)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = random.Random(0)
    results = []
    for m in args.only.split(","):
        extra = {}
        if m == "image":
            extra = dict(image_size=32, patch_size=8)
        if m == "audio":
            extra = dict(clip_frames=64, patch_freq=16, patch_time=16)
        cfg = ModelConfig(modality=m, bert_ckpt=args.bert_ckpt, **TINY, **extra)
        if m == "text":
            model, tok = new_model(cfg)
            batch = text_batch(args.data_dir, tok, args.batch, rng)
        elif m == "image":
            model, tok = new_model(cfg)
            batch = image_batch(args.data_dir, tok, args.batch, rng, cfg.image_size)
        else:
            _, tok = new_model(cfg)
            mel, frames, idx, stats = audio_batch(args.data_dir, tok, args.batch, rng, cfg.clip_frames)
            cfg.mel_mean, cfg.mel_std = stats["mel_mean"], stats["mel_std"]
            model, tok = new_model(cfg)
            batch = (mel, frames, idx)
        results.append(overfit(m, model.cpu(), batch, args.steps, args.lr))
    if args.out:
        json.dump(results, open(args.out, "w"), indent=1)
    if not all(r["ok"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
