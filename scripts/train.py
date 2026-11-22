"""
Train one embedder with a contrastive loss (data from scripts/prepare_data.py, text tower from tiny-bert).

    python scripts/train.py --modality text     # MS MARCO + NQ + GooAQ + SQuAD bi-encoder          -> checkpoints/text.pt
    python scripts/train.py --modality image    # CLIP: COCO + Flickr30k + Tiny-ImageNet + CIFAR-100   -> checkpoints/image.pt
    python scripts/train.py --modality audio    # CLAP: AudioCaps, Clotho, MACS, WavText5K, MusicCaps,
                                                #       Song Describer, FMA genres                     -> checkpoints/audio.pt
    python scripts/train.py --modality text --bert_init false --ckpt_name text_scratch.pt   # no tiny-bert pre-training

Each batch mixes the training sources found in data/ by --text_mix / --image_mix / --audio_mix
("coco:0.35,flickr30k:0.25,..."); validation: the held-out val split of each source (never its test set).
Every field of ModelConfig / TrainConfig is a flag (--max_iters 2000 --proj_dim 128 --bert_ckpt path ...).
"""
import json
import os
import random
import sys

import numpy as np
import torch
from tiny_bert import set_grad_checkpointing

from tiny_embedder.checkpoint import new_model
from tiny_embedder.config import ModelConfig, TrainConfig
from tiny_embedder.data import (HELD_OUT, PROMPT_KIND, PROMPTS, VAL_SETS, AudioCaptions, ImageCaptions, MediaMixture,
                                TextTriplets, data_stamp, load_jsonl, parse_mix, training_files)
from tiny_embedder.runtime import parse_config_args, resolve_device, setup_torch
from tiny_embedder.training import (Prefetch, audio_text_eval, autocast, build_optimizer, image_text_eval,
                                    text_retrieval_eval, train)

DEFAULTS = {
    "text": dict(learning_rate=1e-4, min_lr=1e-5, batch_size=128, max_iters=8000, lr_decay_iters=8000),
    "image": dict(learning_rate=5e-4, min_lr=2e-5, batch_size=256, max_iters=6000, lr_decay_iters=6000,
                  weight_decay=0.1, warmup_iters=500, temperature=0.07, text_max_len=64),
    "audio": dict(learning_rate=5e-4, min_lr=2e-5, batch_size=128, max_iters=6000, lr_decay_iters=6000,
                  weight_decay=0.1, warmup_iters=500, temperature=0.07, text_max_len=64),
}
TEXT_LR_SCALE = {"text": 1.0, "image": 0.2, "audio": 0.2}  # the pre-trained text tower of CLIP / CLAP learns slower


def peek(argv, flag, default):
    return argv[argv.index(flag) + 1] if flag in argv else default


def to_device(batch, device):
    return tuple(x.to(device) if torch.is_tensor(x) else x for x in batch)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    modality = peek(argv, "--modality", "text")
    cfg, mcfg = parse_config_args(TrainConfig, ModelConfig, description=__doc__, argv=argv, defaults=DEFAULTS[modality])
    cfg.ckpt_name = cfg.ckpt_name or f"{modality}.pt"
    setup_torch(cfg.seed)
    set_grad_checkpointing(cfg.grad_checkpoint)
    device = resolve_device(cfg.device)
    data_dir = os.path.join(cfg.data_dir, modality)
    if modality == "audio":  # log-mel normalisation measured on the training clips
        stats = json.load(open(os.path.join(data_dir, "stats.json")))
        mcfg.mel_mean, mcfg.mel_std = stats["mel_mean"], stats["mel_std"]

    model, tokenizer = new_model(mcfg)
    model.to(device)
    ctx = autocast(device, cfg.dtype)
    rng, val_rng = random.Random(cfg.seed), random.Random(0)
    cache = lambda name: os.path.join(data_dir, f"tokens_{name}")  # noqa: E731

    if modality == "text":
        lens = dict(query_max_len=cfg.query_max_len, doc_max_len=mcfg.text_max_len)
        files = sorted(set(training_files("text", data_dir).values()))
        train_data = TextTriplets.from_jsonl(files, tokenizer, cache(f"train.{data_stamp(*files)}"),
                                             mix=parse_mix(cfg.text_mix), **lens)
        vals = {}
        for s in ("msmarco", "squad", "nq", "gooaq"):
            path = os.path.join(data_dir, f"val_{s}.jsonl")
            if os.path.exists(path):
                vals[s] = TextTriplets.from_jsonl(path, tokenizer, cache(f"val_{s}.{data_stamp(path)}"), **lens)
        val_rows = [r for s in vals for r in load_jsonl(os.path.join(data_dir, f"val_{s}.jsonl"))]
        val_all = TextTriplets(val_rows, tokenizer, None, **lens)
        hn = cfg.hard_negatives
        get_train = lambda: train_data.random_batch(cfg.batch_size, "cpu", rng, hn)  # noqa: E731
        get_val = lambda: val_all.random_batch(cfg.batch_size, device, val_rng, hn)  # noqa: E731

        def eval_fn(m):
            out = {}
            for s, v in vals.items():
                out.update(text_retrieval_eval(m, v, device, ctx, name=s))
            return out
        mix = train_data.sampler.weights
    else:
        Data = ImageCaptions if modality == "image" else AudioCaptions
        arg = mcfg.image_size if modality == "image" else mcfg.clip_frames

        def load(stem, source=None):
            path = os.path.join(data_dir, f"{stem}.jsonl")
            media = np.load(os.path.join(data_dir, f"{stem}.npy" if modality == "image" else f"{stem}_mel.npy"),
                            mmap_mode="r")
            prompts = PROMPTS[PROMPT_KIND[source]] if source in PROMPT_KIND else None
            return Data(media, load_jsonl(path), tokenizer, arg, cache(f"{stem}.{data_stamp(path)}"), mcfg.text_max_len,
                        prompts=prompts)
        parts = {s: load(os.path.basename(p)[:-len(".jsonl")], s) for s, p in training_files(modality, data_dir).items()}
        train_data = MediaMixture(parts, parse_mix(cfg.image_mix if modality == "image" else cfg.audio_mix),
                                  HELD_OUT[modality], text_pos=1 if modality == "image" else 2)
        vals = {s: load(stem) for s, stem in VAL_SETS[modality].items()
                if os.path.exists(os.path.join(data_dir, f"{stem}.jsonl"))}
        first_val = next(iter(vals.values()))
        get_train = lambda: train_data.random_batch(cfg.batch_size, "cpu", rng, train=True)  # noqa: E731
        get_val = lambda: first_val.random_batch(cfg.batch_size, device, val_rng, train=False)  # noqa: E731
        measure = image_text_eval if modality == "image" else audio_text_eval

        def eval_fn(m):
            r = {}
            for s, v in vals.items():
                r.update({f"val/{s} {k}": x for k, x in measure(m, v, device, ctx, n=1000).items()})
            for s in vals:  # mean of R@1/5/10 both ways, per validation set, then over the sets
                r[f"val/{s}_mean_recall"] = float(np.mean([x for k, x in r.items() if k.startswith(f"val/{s} ")]))
            r["val_acc/mean_recall"] = float(np.mean([r[f"val/{s}_mean_recall"] for s in vals]))
            return r
        mix = train_data.sampler.weights
    size = f"{len(train_data)} train items, mixture " + ", ".join(f"{s} {w:.0%}" for s, w in mix.items())

    prefetch = Prefetch(get_train)
    get_batch_fns = {"train": lambda: to_device(prefetch(), device), "val": get_val}
    n_text = model.get_num_params("text")
    print(f"{modality} embedder | {model.get_num_params() / 1e6:.2f}M params (text tower {n_text / 1e6:.2f}M, "
          f"{'pre-trained' if mcfg.bert_init else 'random init'}) | {size} | device {device}", flush=True)

    optimizer = build_optimizer(model, cfg, device, TEXT_LR_SCALE[modality])
    if cfg.compile:
        model = torch.compile(model)
    best = train(model, tokenizer, optimizer, cfg, get_batch_fns, eval_fn=eval_fn, ctx=ctx,
                 extra={"train_args": {k: v for k, v in vars(cfg).items()}})
    print(f"done, best validation score {best:.4f} -> {os.path.join(cfg.out_dir, cfg.ckpt_name)}")
    return {"best_score": best}


if __name__ == "__main__":
    main()
