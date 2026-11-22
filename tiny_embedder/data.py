"""
Training data, already prepared on disk by scripts/prepare_data.py:

    data/text/train.jsonl        {"query", "pos", "neg", "source"}   MS MARCO (BM25 negative) + SQuAD (same-article negative)
    data/text/train_<src>.jsonl  the same for Natural Questions and GooAQ (BM25 negatives)
    data/text/val_<src>.jsonl    the same, held out (model selection)
    data/text/eval/<name>/       corpus.jsonl, queries.jsonl, qrels.json  (the benchmark, never trained on)
    data/image/<split>.npy       uint8 (N, S, S, 3) images, S = stored size (cropped to image_size when used)
    data/image/<split>.jsonl     {"image": row of the .npy, "captions": [...]}  or  {"image", "label", "category"}
    data/audio/<split>_mel.npy   float16 (total frames, n_mels): every clip's log-mel, one after the other
    data/audio/<split>.jsonl     {"offset", "frames", "captions": [...]}  or  {"offset", "frames", "label", "category"}

Class sets (Tiny-ImageNet, CIFAR-100, FMA genres) have no captions: their caption is one of PROMPTS filled with the
class name, drawn again at every step. Training batches mix the sources by sampling weights (MixtureSampler,
TrainConfig.{text,image,audio}_mix); the test sets (HELD_OUT) are never part of a mixture.
Texts are tokenized once with tiny-bert's tokenizer and cached next to the data (TokenStore), under a name that
holds the data files' stamp and the tokenizer's hash: new data or a new tokenizer = a new cache.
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


def data_stamp(*paths):
    """A short id of data files (name, size, modification time): a token cache made from other files is not reused."""
    key = [(os.path.basename(p), os.path.getsize(p), os.stat(p).st_mtime_ns) for p in paths]
    return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------------------------- sources
# training sources -> their prepared file (data/<modality>/<file>.jsonl); everything in HELD_OUT is a test set
TEXT_TRAIN = {"msmarco": "train", "squad": "train", "nq": "train_nq", "gooaq": "train_gooaq"}
IMAGE_TRAIN = {"coco": "coco_train", "flickr30k": "train", "tinyimagenet": "tinyimagenet_train",
               "cifar100": "cifar100_train"}
AUDIO_TRAIN = {"audiocaps": "audiocaps_train", "clotho": "train", "macs": "macs_train", "wavtext5k": "wavtext5k_train",
               "musiccaps": "musiccaps_train", "songdescriber": "songdescriber_train", "fma": "fma_train"}
TRAIN_SOURCES = {"text": TEXT_TRAIN, "image": IMAGE_TRAIN, "audio": AUDIO_TRAIN}
VAL_SETS = {"image": {"flickr30k": "val", "coco": "coco_val"}, "audio": {"clotho": "val", "audiocaps": "audiocaps_val"}}
HELD_OUT = {
    "text": {"eval/squad_dev", "eval/msmarco_dev", "eval/scifact"},
    "image": {"test", "coco_test", "cifar10", "cifar100_test", "tinyimagenet_val"},
    "audio": {"test", "esc50", "gtzan", "audiocaps_test", "musiccaps_test"},
}

# captions of class sets: one template, filled with the class name, drawn per step
PROMPTS = {
    "image": ["a photo of a {}.", "a {} in the wild.", "a close-up photo of the {}.", "a picture of a {}.",
              "a blurry photo of a {}.", "a cropped photo of the {}.", "a bright photo of a {}.", "a good photo of the {}."],
    "music": ["a {} song.", "{} music.", "a {} track.", "a piece of {} music.", "a {} recording.",
              "the sound of {} music.", "a {} tune.", "music in the {} style."],
}
PROMPT_KIND = {"tinyimagenet": "image", "cifar100": "image", "fma": "music"}


def prompt_texts(names, kind):
    """Every prompt of `kind` for every class name: (n_classes, n_prompts) list of lists."""
    return [[t.format(n) for t in PROMPTS[kind]] for n in names]


def parse_mix(spec):
    """ "coco:0.35,flickr30k:0.25" -> {"coco": 0.35, "flickr30k": 0.25} """
    out = {}
    for part in filter(None, (p.strip() for p in str(spec).split(","))):
        name, _, w = part.partition(":")
        out[name.strip()] = float(w) if w else 1.0
    return out


def training_files(modality, data_dir):
    """{source: path of its .jsonl} for the training sources prepared on disk (never a HELD_OUT file)."""
    out = {}
    for source, stem in TRAIN_SOURCES[modality].items():
        assert stem not in HELD_OUT[modality], (source, stem)
        path = os.path.join(data_dir, f"{stem}.jsonl")
        if os.path.exists(path):
            out[source] = path
    return out


class MixtureSampler:
    """
        How many rows of a batch each source gives, by sampling weights.

        weights   {source: w}: sources without data are dropped and the rest renormalised; sources with data but
                  no weight share what is left of 1 (in proportion to their size); None = proportional to size.
        counts    floor(b * p) rows each, the b - sum(floor) remaining rows by systematic sampling on the fractional
                  parts: every source gets b * p rows on average, exactly, and never more than one row of rounding.
        held_out  names that must never be sampled (a test set passed by mistake is an error, not a warning).
    """

    def __init__(self, sizes, weights=None, held_out=()):
        sizes = {s: int(n) for s, n in sizes.items() if n > 0}
        bad = set(sizes) & set(held_out)
        assert not bad, f"held-out set(s) in a training mixture: {sorted(bad)}"
        assert sizes, "no training data"
        total = sum(sizes.values())
        if not weights:
            w = {s: n / total for s, n in sizes.items()}
        else:
            w = {s: float(v) for s, v in weights.items() if s in sizes and v > 0}
            rest = [s for s in sizes if s not in weights]
            left = max(0.0, 1.0 - sum(w.values()))
            if rest and left > 0:
                n_rest = sum(sizes[s] for s in rest)
                w.update({s: left * sizes[s] / n_rest for s in rest})
            if not w:
                w = {s: n / total for s, n in sizes.items()}
        z = sum(w.values())
        self.sources = sorted(w)
        self.p = np.array([w[s] / z for s in self.sources])
        self.sizes = sizes

    @property
    def weights(self):
        return dict(zip(self.sources, self.p.tolist()))

    def counts(self, b, rng=random):
        """-> {source: rows} summing to b."""
        exact = b * self.p
        base = np.floor(exact).astype(int)
        frac = exact - base
        r = b - int(base.sum())
        if r > 0:  # systematic sampling: r points u, u + 1, ... on the cumulative fractional parts
            edges = np.cumsum(frac)
            u = rng.random()
            for k in range(r):
                base[min(int(np.searchsorted(edges, u + k, side="right")), len(base) - 1)] += 1
        return {s: int(n) for s, n in zip(self.sources, base) if n > 0}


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
            seqs = [s[:max_tokens] for s in tokenizer.encode_many(texts, workers=4)]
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
        ids = tok.pad([tok.build_input(self[i], None, max_len) for i in ix])
        return pad_to_bucket(ids, max_len, tok.pad_id).to(device)


def pad_to_bucket(ids, max_len, pad_id, bucket=16):
    """
    Pads (b, s) to the next multiple of `bucket` (at most max_len): a handful of shapes instead of one per length,
    so the MPS / CUDA allocator reuses its blocks instead of caching a new set for every batch (it grew to 11 GB).
    """
    s = ids.size(1)
    target = min(max(s, max_len), -(-s // bucket) * bucket)
    return F.pad(ids, (0, target - s), value=pad_id) if target > s else ids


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
        self.pools = {s: np.flatnonzero(self.source == s) for s in np.unique(self.source)}
        self.sampler = MixtureSampler({s: len(p) for s, p in self.pools.items()}, mix or None, HELD_OUT["text"])

    @classmethod
    def from_jsonl(cls, path, tokenizer, cache, **kwargs):
        """
        Read (big) jsonl files once, streaming them (`path`: one path or a list); the row -> text index arrays and
        the token ids are cached next to `cache`, so later runs only memory-map numpy arrays (no strings in RAM).
        """
        paths = [path] if isinstance(path, str) else list(path)
        index_path = f"{cache}.{tokenizer_fingerprint(tokenizer)}.index.npz"
        if os.path.exists(index_path):
            return cls(None, tokenizer, cache, index=dict(np.load(index_path)), **kwargs)

        def rows():
            for p in paths:
                with open(p, encoding="utf-8") as f:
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
        """b random rows, taken from the sources by the mixture weights (`mix` = {"msmarco": 0.4, ...})."""
        ix = []
        for s, k in self.sampler.counts(batch_size, rng).items():
            pool = self.pools[s]
            ix += [int(pool[rng.randrange(len(pool))]) for _ in range(k)]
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


def caption_table(rows, prompts=None):
    """
    The captions of a set of rows -> (texts, caps_of, owner, groups).
        captioned rows   their own captions; owner[c] = the row of caption c; group of a row = the row
        class rows       (no "captions", a "label" and a "category", and `prompts` given): every prompt filled with
                         the class name, shared by all the rows of the class; owner = None; group = the class
    caps_of[i]: the caption indices of row i (a random one is drawn each time row i is in a batch).
    """
    if prompts is not None and rows and "captions" not in rows[0]:
        names = dict(sorted({(r["label"], r["category"]) for r in rows}))
        texts, of_class = [], {}
        for label, name in names.items():
            of_class[label] = list(range(len(texts), len(texts) + len(prompts)))
            texts += [t.format(name) for t in prompts]
        return texts, [of_class[r["label"]] for r in rows], None, np.array([r["label"] for r in rows])
    caps = [(i, c) for i, r in enumerate(rows) for c in r.get("captions", [])]
    caps_of = [[] for _ in rows]
    for k, (i, _) in enumerate(caps):
        caps_of[i].append(k)
    return [c for _, c in caps], caps_of, np.array([i for i, _ in caps], dtype=np.int64), np.arange(len(rows))


class ImageCaptions:
    """
        Images (uint8, stored at S x S) and their captions (Flickr30k / COCO: 5 per image), or class prompts
        (Tiny-ImageNet, CIFAR-100: rows with a "category", `prompts` = PROMPTS["image"]).
        A batch has b different images, one random caption each.

        Tensor          Type            Shape        (random_batch)
        ===========================================================================
        images          float           (b, 3, size, size)
        idx             long            (b, s)       captions
        groups          long            (b,)         image id (class id for class prompts)
        ===========================================================================
    """

    def __init__(self, images, rows, tokenizer, image_size, cache=None, caption_max_len=64, prompts=None):
        self.images = images
        self.rows = rows
        texts, self.caps_of, self.cap_image, self.groups = caption_table(rows, prompts)
        self.store = TokenStore(texts, tokenizer, cache if self.cap_image is not None else None)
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
        return self.pixels(ix, device, train, rng), idx, torch.as_tensor(self.groups[ix], device=device)


class MediaMixture:
    """
        Several image-caption (or audio-caption) sets as one training set: each batch takes rows from every
        source by the mixture weights (MixtureSampler), then the parts are concatenated. Captions are padded to the
        longest one; group ids get an offset per source (two sources never share a group).

        parts       {source: ImageCaptions or AudioCaptions}
        text_pos    position of the caption ids in the parts' batches (1 for images, 2 for audio)
    """

    def __init__(self, parts, weights=None, held_out=(), text_pos=1):
        self.parts = parts
        self.sampler = MixtureSampler({s: len(p) for s, p in parts.items()}, weights, held_out)
        self.offset = {s: k << 40 for k, s in enumerate(sorted(parts))}
        self.text_pos = text_pos

    def __len__(self):
        return sum(len(p) for p in self.parts.values())

    def random_batch(self, batch_size, device, rng=random, train=True):
        batches = []
        for s, k in self.sampler.counts(batch_size, rng).items():
            b = list(self.parts[s].random_batch(k, "cpu", rng, train=train))
            b[-1] = b[-1] + self.offset[s]
            batches.append(b)
        pad = next(iter(self.parts.values())).store.tokenizer.pad_id
        s_max = max(b[self.text_pos].size(1) for b in batches)
        for b in batches:
            b[self.text_pos] = F.pad(b[self.text_pos], (0, s_max - b[self.text_pos].size(1)), value=pad)
        return tuple(torch.cat([b[j] for b in batches]).to(device) for j in range(len(batches[0])))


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
        groups          long            (b,)         clip id (genre id for genre prompts)
        ===========================================================================

    Captions: the clip's own (Clotho, AudioCaps, MusicCaps, ...) or, for class rows (FMA genres), one of `prompts`
    (PROMPTS["music"]) with the class name. Clips longer than clip_frames give a random window while training.
    """

    def __init__(self, mels, rows, tokenizer, clip_frames, cache=None, caption_max_len=64, prompts=None):
        self.mels, self.rows, self.clip_frames, self.max_len = mels, rows, clip_frames, caption_max_len
        texts, self.caps_of, self.cap_clip, self.groups = caption_table(rows, prompts)
        self.store = TokenStore(texts, tokenizer, cache if self.cap_clip is not None else None) if texts else None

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
        return mel.to(device), frames.to(device), idx, torch.as_tensor(self.groups[ix], device=device)
