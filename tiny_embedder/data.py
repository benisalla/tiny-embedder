"""
Training data, already prepared on disk by scripts/prepare_data.py:

    data/text/train.jsonl        {"query", "pos", "neg", "source"}   MS MARCO (BM25 negative) + SQuAD (same-article negative)
    data/text/val.jsonl          the same, held out (model selection)
    data/text/eval/<name>/       corpus.jsonl, queries.jsonl, qrels.json  (the benchmark, never trained on)
    data/image/<split>.npy       uint8 (N, S, S, 3) images, S = stored size (cropped to image_size when used)
    data/image/<split>.jsonl     {"image": row of the .npy, "captions": [...]}
    data/audio/<split>_mel.npy   float16 (total frames, n_mels): every clip's log-mel, one after the other
    data/audio/<split>.jsonl     {"offset", "frames", "captions": [...]} (+ "label", "fold" for ESC-50)

Texts are tokenized once with tiny-bert's tokenizer and cached next to the data (TokenStore).
"""
import hashlib
import json
import os
import random

import numpy as np
import torch
from torch.nn import functional as F

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tokenizer_fingerprint(tokenizer):
    return hashlib.sha1(json.dumps(tokenizer.merges).encode()).hexdigest()[:10]


class TokenStore:
    """
    A list of texts, each tokenized once (no [CLS] / [SEP]), stored flat: ids[offsets[i]:offsets[i + 1]].
    `cache` (a path prefix) keeps the result on disk as .npy files for the next run with the same tokenizer;
    they are memory-mapped, not loaded (uint16 ids: the vocabulary has < 65536 tokens).
    """

    def __init__(self, texts, tokenizer, cache=None, max_tokens=256):
        if cache:
            cache = f"{cache}.{tokenizer_fingerprint(tokenizer)}"
        if cache and os.path.exists(cache + ".offsets.npy"):
            self.ids = np.load(cache + ".ids.npy", mmap_mode="r")
            self.offsets = np.load(cache + ".offsets.npy", mmap_mode="r")
            assert texts is None or len(self.offsets) == len(texts) + 1, f"stale cache {cache}"
        else:
            seqs = [s[:max_tokens] for s in tokenizer.encode_many(texts)]
            self.offsets = np.cumsum([0] + [len(s) for s in seqs]).astype(np.int64)
            dtype = np.uint16 if len(tokenizer) < 65536 else np.int32
            self.ids = np.fromiter((t for s in seqs for t in s), dtype=dtype, count=int(self.offsets[-1]))
            if cache:
                np.save(cache + ".ids.npy", self.ids), np.save(cache + ".offsets.npy", self.offsets)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.ids[self.offsets[i]:self.offsets[i + 1]].tolist()

    def batch(self, ix, max_len, device):
        """[CLS] text [SEP] for each index, padded: (b, s) long."""
        tok = self.tokenizer
        return tok.pad([tok.build_input(self[i], None, max_len) for i in ix], device)


class TextTriplets:
    """
        (query, positive passage, hard negative passage) rows, texts deduplicated in one TokenStore.
        The group of a row is the id of its positive passage: two queries with the same passage in a batch
        are not negatives of each other.

        Tensor          Type            Shape        (random_batch)
        ===========================================================================
        q               long            (b, sq)
        d, neg          long            (b, sd)
        groups          long            (b,)
        ===========================================================================
    """

    def __init__(self, rows, tokenizer, cache=None, query_max_len=48, doc_max_len=192, mix=None, index=None):
        if index is None:  # rows: a list of {"query", "pos", "neg", "source"} (or an iterator over them)
            text_id, q, p, n, source = {}, [], [], [], []
            for r in rows:
                for k, col in (("query", q), ("pos", p), ("neg", n)):
                    col.append(text_id.setdefault(r[k], len(text_id)))
                source.append(r.get("source", ""))
            index = dict(q=np.array(q), p=np.array(p), n=np.array(n), source=np.array(source))
            self.store = TokenStore(list(text_id), tokenizer, cache)
            del text_id
        else:
            self.store = TokenStore(None, tokenizer, cache)
        self.q, self.p, self.n, self.source = index["q"], index["p"], index["n"], index["source"]
        self.qlen, self.dlen = query_max_len, doc_max_len
        self.mix = mix or {}
        self.pools = {s: np.flatnonzero(self.source == s) for s in np.unique(self.source)}
        rest = [p for s, p in self.pools.items() if s not in self.mix]
        self.rest = np.concatenate(rest) if rest else np.arange(len(self))

    @classmethod
    def from_jsonl(cls, path, tokenizer, cache, **kwargs):
        """
        Read a (big) jsonl once, streaming it; the row -> text index arrays and the token ids are cached next to
        `cache`, so later runs only memory-map numpy arrays (no strings in RAM).
        """
        index_path = f"{cache}.{tokenizer_fingerprint(tokenizer)}.index.npz"
        if os.path.exists(index_path):
            return cls(None, tokenizer, cache, index=dict(np.load(index_path)), **kwargs)

        def rows():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        data = cls(rows(), tokenizer, cache, **kwargs)
        np.savez(index_path, q=data.q, p=data.p, n=data.n, source=data.source)
        return data

    def __len__(self):
        return len(self.q)

    def batch(self, ix, device, hard_negatives=True):
        q = self.store.batch(self.q[ix], self.qlen, device)
        d = self.store.batch(self.p[ix], self.dlen, device)
        neg = self.store.batch(self.n[ix], self.dlen, device) if hard_negatives else None
        return q, d, neg, torch.as_tensor(self.p[ix], device=device)

    def random_batch(self, batch_size, device, rng=random, hard_negatives=True):
        """b random rows; with `mix` = {"squad": 0.3}, that share of the rows comes from that source."""
        ix = []
        for s, frac in self.mix.items():
            pool = self.pools.get(s)
            if pool is not None and len(pool):
                ix += [int(pool[rng.randrange(len(pool))]) for _ in range(int(round(batch_size * frac)))]
        ix += [int(self.rest[rng.randrange(len(self.rest))]) for _ in range(batch_size - len(ix))]
        return self.batch(np.array(ix), device, hard_negatives)


# ---------------------------------------------------------------------------------------------- images
def normalize_images(x):
    """uint8 (b, H, W, 3) -> float (b, 3, H, W), ImageNet mean / std."""
    x = x.permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGE_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def crop_images(x, size, train, rng=random):
    """
    uint8 (b, S, S, 3) -> (b, size, size, 3). Training: a random crop of a random scale (0.6 to 1 of the side,
    resized to `size`) + a random horizontal flip. Evaluation: the center crop.
    """
    b, S = x.size(0), x.size(1)
    if not train:
        o = (S - size) // 2
        return x[:, o:o + size, o:o + size]
    out = []
    for i in range(b):
        c = rng.randint(int(0.6 * S), S)
        top, left = rng.randint(0, S - c), rng.randint(0, S - c)
        crop = x[i:i + 1, top:top + c, left:left + c].permute(0, 3, 1, 2).float()
        crop = F.interpolate(crop, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
        if rng.random() < 0.5:
            crop = crop.flip(-1)
        out.append(crop.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1))
    return torch.cat(out)


class ImageCaptions:
    """
        Images (uint8, stored at S x S) and their captions (Flickr30k: 5 per image).
        A batch has b different images, one random caption each.

        Tensor          Type            Shape        (random_batch)
        ===========================================================================
        images          float           (b, 3, size, size)
        idx             long            (b, s)       captions
        groups          long            (b,)         image id
        ===========================================================================
    """

    def __init__(self, images, rows, tokenizer, image_size, cache=None, caption_max_len=64):
        self.images = images
        self.rows = rows
        caps = [(i, c) for i, r in enumerate(rows) for c in r["captions"]]
        self.cap_image = np.array([i for i, _ in caps])
        self.store = TokenStore([c for _, c in caps], tokenizer, cache)
        self.caps_of = [[] for _ in rows]
        for k, i in enumerate(self.cap_image):
            self.caps_of[i].append(k)
        self.size, self.max_len = image_size, caption_max_len

    def __len__(self):
        return len(self.rows)

    def pixels(self, ix, device, train=False, rng=random):
        x = torch.from_numpy(np.stack([self.images[self.rows[i]["image"]] for i in ix]))
        return normalize_images(crop_images(x, self.size, train, rng).to(device))

    def random_batch(self, batch_size, device, rng=random, train=True):
        ix = rng.sample(range(len(self)), min(batch_size, len(self)))
        caps = [rng.choice(self.caps_of[i]) for i in ix]
        idx = self.store.batch(caps, self.max_len, device)
        return self.pixels(ix, device, train, rng), idx, torch.tensor(ix, device=device)


# ---------------------------------------------------------------------------------------------- audio
def spec_augment(mel, frames, rng=random, max_freq=8, max_time=64):
    """One random band of mels and one random stretch of time set to the clip's mean (training only)."""
    mel = mel.clone()
    for i in range(mel.size(0)):
        f = rng.randint(0, max_freq)
        f0 = rng.randint(0, mel.size(1) - f)
        t = rng.randint(0, max_time)
        t0 = rng.randint(0, max(0, int(frames[i]) - t))
        fill = mel[i, :, :int(frames[i])].mean()
        mel[i, f0:f0 + f] = fill
        mel[i, :, t0:t0 + t] = fill
    return mel


class AudioCaptions:
    """
        Log-mel clips (float16, all clips in one array) and their captions.
        A batch has b different clips, one random window of clip_frames each, one random caption each.

        Tensor          Type            Shape        (random_batch)
        ===========================================================================
        mel             float           (b, n_mels, clip_frames)
        frames          long            (b,)         real frames (shorter clips are padded)
        idx             long            (b, s)       captions
        groups          long            (b,)         clip id
        ===========================================================================
    """

    def __init__(self, mels, rows, tokenizer, clip_frames, cache=None, caption_max_len=64):
        self.mels, self.rows, self.clip_frames, self.max_len = mels, rows, clip_frames, caption_max_len
        caps = [(i, c) for i, r in enumerate(rows) for c in r.get("captions", [])]
        self.store = TokenStore([c for _, c in caps], tokenizer, cache) if caps else None
        self.caps_of = [[] for _ in rows]
        for k, (i, _) in enumerate(caps):
            self.caps_of[i].append(k)

    def __len__(self):
        return len(self.rows)

    def clip(self, i):
        r = self.rows[i]
        return self.mels[r["offset"]:r["offset"] + r["frames"]]  # (frames, n_mels)

    def windows(self, ix, rng=random, train=True):
        """One window per clip: random (train) or the first one. -> float (b, n_mels, clip_frames), (b,) frames"""
        T = self.clip_frames
        out, frames = [], []
        for i in ix:
            m = self.clip(i)
            start = rng.randint(0, len(m) - T) if train and len(m) > T else 0
            w = np.asarray(m[start:start + T], dtype=np.float32)
            frames.append(len(w))
            out.append(np.pad(w, ((0, T - len(w)), (0, 0))))
        return torch.from_numpy(np.stack(out)).transpose(1, 2), torch.tensor(frames)

    def random_batch(self, batch_size, device, rng=random, train=True):
        ix = rng.sample(range(len(self)), min(batch_size, len(self)))
        mel, frames = self.windows(ix, rng, train)
        if train:
            mel = spec_augment(mel, frames, rng)
        caps = [rng.choice(self.caps_of[i]) for i in ix]
        idx = self.store.batch(caps, self.max_len, device)
        return mel.to(device), frames.to(device), idx, torch.tensor(ix, device=device)
