"""
Training: the same optimisation loop as tiny-bert (warmup + cosine lr, grad clipping, periodic evaluation, keep
the best checkpoint, MetricsLog jsonl), plus a learning-rate scale per parameter group (the pre-trained text tower
of CLIP / CLAP learns slower than the new towers), a background thread that prepares the next batches, and the
validation measures used to pick the best checkpoint.
"""
import contextlib
import gc
import os
import queue
import threading
import time

import numpy as np
import torch

from tiny_bert.training import MetricsLog, autocast, estimate_loss, get_lr
from tiny_embedder.checkpoint import save_checkpoint
from tiny_embedder.api import encode_mels, encode_pixels, encode_texts
from tiny_embedder.data import crop_images
from tiny_embedder.metrics import retrieval_metrics

__all__ = ["MetricsLog", "autocast", "build_optimizer", "get_lr", "train", "Prefetch", "text_retrieval_eval",
           "image_text_eval", "audio_text_eval", "cross_modal_metrics"]


def build_optimizer(model, cfg, device, text_lr_scale=1.0):
    """AdamW; with text_lr_scale != 1 the text tower gets its own groups with lr * text_lr_scale."""
    if text_lr_scale == 1.0:
        return model.configure_optimizers(cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2),
                                          torch.device(device).type)
    text = {id(p) for p in model.text.parameters()}
    groups = []
    for is_text, scale in ((True, text_lr_scale), (False, 1.0)):
        params = [p for p in model.parameters() if p.requires_grad and (id(p) in text) == is_text]
        groups += [{"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay, "lr_scale": scale},
                   {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0, "lr_scale": scale}]
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2))


class Prefetch:
    """Calls `fn` in a background thread and keeps `n` results ready (batch building overlaps the GPU step)."""

    def __init__(self, fn, n=3):
        self.q = queue.Queue(maxsize=n)
        self.fn = fn
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self.q.put(self.fn())

    def __call__(self):
        return self.q.get()


def free_device_cache():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def device_memory_gb():
    """Memory the GPU driver holds for this process (MPS / CUDA), in GB, else 0."""
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 1e9
    if torch.cuda.is_available():
        return torch.cuda.memory_reserved() / 1e9
    return 0.0


def train(model, tokenizer, optimizer, cfg, get_batch_fns, eval_fn=None, ctx=contextlib.nullcontext(), extra=None):
    """
    The optimisation loop (tiny-bert's, see tiny_bert.training.train): gradient accumulation, grad clipping,
    lr schedule, evaluation every eval_interval steps, the best model -> `{out_dir}/{ckpt_name}` (by the mean of
    the "val_acc/..." numbers of eval_fn, else the lowest validation loss), everything in
    `{out_dir}/{ckpt_name}.metrics.jsonl`. Returns the best score.
    """
    ckpt_path = os.path.join(cfg.out_dir, cfg.ckpt_name)
    log = MetricsLog(ckpt_path + ".metrics.jsonl")
    best_score, best_val_loss, iter_num = -1.0, float("inf"), 0
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.train()
    batch = get_batch_fns["train"]()
    t0 = time.time()
    while True:
        lr = get_lr(iter_num, cfg) if cfg.decay_lr else cfg.learning_rate
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)

        if iter_num % cfg.eval_interval == 0 or iter_num == cfg.max_iters:
            losses = estimate_loss(model, get_batch_fns, cfg.eval_iters, ctx)
            numbers = eval_fn(model) if eval_fn else {}
            print(f"Val-Step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
                  + "".join(f", {k} {v:.3f}" for k, v in numbers.items()), flush=True)
            log.write(kind="eval", step=iter_num, train_loss=losses["train"], val_loss=losses["val"],
                      temperature=1.0 / model.scale.item(), **numbers)
            accs = [v for k, v in numbers.items() if k.startswith("val_acc/")]
            score = sum(accs) / len(accs) if accs else -losses["val"]
            improved = score > best_score
            best_score = max(best_score, score)
            best_val_loss = min(best_val_loss, losses["val"])
            if (improved or cfg.always_save_checkpoint) and iter_num > 0:
                save_checkpoint(ckpt_path, model, tokenizer, None, iter_num,
                                extra={"best_val_loss": best_val_loss, "val": numbers, **(extra or {})})
                print(f"  kept the model of step {iter_num} (score {score:.4f})", flush=True)

        if iter_num % cfg.eval_interval == 0:
            free_device_cache()  # give back the evaluation's batches

        if iter_num >= cfg.max_iters:
            break

        for _ in range(cfg.grad_accum_steps):
            with ctx:
                _, loss = model(*batch)
            loss = loss / cfg.grad_accum_steps
            batch = get_batch_fns["train"]()
            loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip if cfg.grad_clip else float("inf"))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt, t0 = t1 - t0, t1
        if iter_num % cfg.log_interval == 0:
            lossf = loss.item() * cfg.grad_accum_steps
            print(f"iter {iter_num}: loss {lossf:.4f}, lr {lr:.2e}, grad norm {grad_norm.item():.2f}, "
                  f"temperature {1.0 / model.scale.item():.4f}, time {dt * 1000:.2f}ms, mem {device_memory_gb():.1f} GB", flush=True)
            log.write(kind="train", step=iter_num, loss=lossf, lr=lr, grad_norm=grad_norm.item(),
                      temperature=1.0 / model.scale.item(), ms_per_step=dt * 1000)
        iter_num += 1

    if not os.path.exists(ckpt_path):
        save_checkpoint(ckpt_path, model, tokenizer, None, iter_num, extra=extra)
    return best_score


@torch.no_grad()
def text_retrieval_eval(model, triplets, device, ctx, n=1000, name="val"):
    """
    Validation for the text embedder: the first n held-out queries must find their positive passage among all
    the positives and hard negatives of those n rows (2n passages). -> {"val_acc/<name>_mrr10": ...}
    """
    was_training = model.training
    model.eval()
    ix = np.arange(min(n, len(triplets)))
    docs = list(dict.fromkeys(np.concatenate([triplets.p[ix], triplets.n[ix]]).tolist()))
    where = {d: k for k, d in enumerate(docs)}
    st = triplets.store
    Q = encode_texts(model, st.tokenizer, None, device, triplets.qlen, ctx=ctx, ids=[st[i] for i in triplets.q[ix]])
    D = encode_texts(model, st.tokenizer, None, device, triplets.dlen, ctx=ctx, ids=[st[i] for i in docs])
    m = retrieval_metrics(Q, D, [{where[p]: 1} for p in triplets.p[ix]], ks=(1, 10))
    model.train(was_training)
    return {f"val_acc/{name}_mrr10": m["MRR@10"], f"val/{name}_R@1": m["R@1"]}


def cross_modal_metrics(T, X, cap_owner, ks=(1, 5, 10)):
    """
    T (n_captions, d) caption vectors, X (n_items, d) image / audio vectors, cap_owner[c] = item of caption c.
    text -> item: each caption has one right item.  item -> text: each item has several right captions (hit).
    """
    t2x = retrieval_metrics(T, X, [{int(o): 1} for o in cap_owner], ks, hit=True)
    caps_of = [dict() for _ in range(len(X))]
    for c, o in enumerate(cap_owner):
        caps_of[int(o)][c] = 1
    x2t = retrieval_metrics(X, T, caps_of, ks, hit=True)
    out = {f"text->{k}": v for k, v in t2x.items() if k.startswith("R@")}
    out.update({f"->text {k}": v for k, v in x2t.items() if k.startswith("R@")})
    return out


@torch.no_grad()
def image_text_eval(model, data, device, ctx, n=None):
    """Recall@k both ways on a held-out split (center crops). -> {"text->R@1": ..., "->text R@1": ...}"""
    was_training = model.training
    model.eval()
    n = min(n or len(data), len(data))
    x = np.stack([data.images[data.rows[i]["image"]] for i in range(n)])
    X = encode_pixels(model, crop_images(torch.from_numpy(x), data.size, train=False).numpy(), device, ctx=ctx)
    caps = [k for i in range(n) for k in data.caps_of[i]]
    T = encode_texts(model, data.store.tokenizer, None, device, data.max_len, ctx=ctx, ids=[data.store[k] for k in caps])
    out = cross_modal_metrics(T, X, data.cap_image[caps])
    model.train(was_training)
    return out


@torch.no_grad()
def audio_text_eval(model, data, device, ctx, n=None):
    """Recall@k both ways on a held-out split (whole clips: the mean of their 10 s windows)."""
    was_training = model.training
    model.eval()
    n = min(n or len(data), len(data))
    X = encode_mels(model, [data.clip(i) for i in range(n)], device, ctx=ctx)
    caps = [k for i in range(n) for k in data.caps_of[i]]
    owner = [i for i in range(n) for _ in data.caps_of[i]]
    T = encode_texts(model, data.store.tokenizer, None, device, data.max_len, ctx=ctx, ids=[data.store[k] for k in caps])
    out = cross_modal_metrics(T, X, owner)
    model.train(was_training)
    return out
