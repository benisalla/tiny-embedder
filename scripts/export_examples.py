"""
Examples for the website -> docs/assets/examples/ (small thumbnails and clips) + docs/assets/examples.{json,js}.

    python scripts/export_examples.py                 # data samples, + the outputs of every finished model
    python scripts/export_examples.py --no-models     # data samples only

Always exported: real samples of the test sets prepared by scripts/prepare_data.py (never trained on):
    image_text   6 Flickr30k test pictures with their 5 captions (text -> image for the first 3)
    image_image  3 CIFAR-10 queries with 5 other pictures of the same class
    audio        4 Clotho test clips (the first 6 s, 16 kHz mono, OGG Vorbis + MP3) with their captions
    esc50        4 ESC-50 clips with their class
    music        4 MusicCaps held-out clips with their expert caption, and the first GTZAN clip of 4 genres
    text         2 SQuAD dev and 2 MS MARCO dev queries with their right passage

Model outputs are added only for a finished model: checkpoints/<name>.pt next to checkpoints/<name>.DONE, or the
model store ($TINY_MODELS, default ~/.cache/tiny-models)/tiny-embedder/<name>.pt. They are computed here, on the CPU
(seconds to a minute), against the whole test set: the top-3 captions / pictures / sounds / passages with their cosine
score, the zero-shot class of the ESC-50 clips and of the GTZAN songs, the top-5 CIFAR-10 neighbours. Without a model the page says
"model results appear here after training"; nothing is ever made up.

Full-size pictures and the audio come from the Hugging Face cache that prepare_data.py filled (no download; without
it, pictures fall back to the 108 px copies in data/ and clips are skipped).
"""
import argparse
import datetime
import glob
import io
import json
import os
import random
import shutil
import sys
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from tiny_embedder.data import load_jsonl  # noqa: E402

DOCS = os.path.join(ROOT, "docs")
OUT = os.path.join(DOCS, "assets", "examples")
REL = "assets/examples"  # media paths as the page sees them
HF = os.path.expanduser(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub"))

FLICKR = [0, 1, 2, 3, 4, 5]  # the first six test pictures, not picked by hand
CLOTHO = [4, 2, 26, 32]  # rain, insects and a bird, bees, waves: four different scenes
ESC50 = ["dog", "rain", "rooster", "church_bells"]  # the first clip of each
CIFAR = ["cat", "ship", "airplane"]  # the first test picture of each
GTZAN = ["classical", "jazz", "reggae", "metal"]  # the first clip of each
N_MUSICCAPS = 4  # a fixed random draw of the held-out clips
CLIP_SECONDS = 6
SR = 16000
THUMB = 192


# ---------------------------------------------------------------------------------------------- models
def find_model(name, ckpt_dir, store):
    """A finished checkpoint: checkpoints/<name>.pt with its .DONE marker, else the model store. None if neither."""
    local = os.path.join(ckpt_dir, f"{name}.pt")
    if os.path.exists(local) and os.path.exists(os.path.join(ckpt_dir, f"{name}.DONE")):
        return local
    published = os.path.join(store, "tiny-embedder", f"{name}.pt")
    return published if os.path.exists(published) else None


def load_model(path, device):
    from tiny_embedder.checkpoint import load_checkpoint
    model, tok, ck = load_checkpoint(path, device)
    model.eval()
    return model, tok, {"file": os.path.basename(path), "steps": ck.get("iter_num")}


def texts_vec(model, tok, texts, device):
    from tiny_embedder.api import encode_texts
    return encode_texts(model, tok, list(texts), device, model.config.text_max_len)


def top(scores, k):
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), round(float(scores[i]), 3)) for i in order]


# ---------------------------------------------------------------------------------------------- media
def hub_file(repo, pattern):
    """Files of a dataset already in the Hugging Face cache (no download)."""
    root = os.path.join(HF, "datasets--" + repo.replace("/", "--"), "snapshots")
    return sorted(glob.glob(os.path.join(root, "*", pattern)))


def save_image(img, name, size=THUMB):
    """PIL image -> center square of `size` px, WebP. Returns the path the page uses."""
    from PIL import Image
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.LANCZOS)
    w, h = img.size
    left, top_ = (w - size) // 2, (h - size) // 2
    img.crop((left, top_, left + size, top_ + size)).save(os.path.join(OUT, name + ".webp"), "WEBP", quality=72, method=6)
    return f"{REL}/{name}.webp"


class Flickr:
    """Flickr30k test pictures: full size from the cached zip, or the 108 px copies of data/image/test.npy."""

    def __init__(self, data):
        self.rows = load_jsonl(os.path.join(data, "image", "test.jsonl"))
        self.small = np.load(os.path.join(data, "image", "test.npy"), mmap_mode="r")
        zips = hub_file("nlphuji/flickr30k", "*.zip")
        self.zip = zipfile.ZipFile(zips[0]) if zips else None
        self.index = {os.path.basename(n): n for n in self.zip.namelist()} if self.zip else {}

    def thumb(self, i):
        from PIL import Image
        name = self.rows[i]["file"]
        if name in self.index:
            img = Image.open(io.BytesIO(self.zip.read(self.index[name])))
        else:
            img = Image.fromarray(np.asarray(self.small[i]))
        return save_image(img, f"flickr_{os.path.splitext(name)[0]}")


def write_clip(wav, sr, name):
    """Float mono waveform -> the first CLIP_SECONDS at 16 kHz, OGG Vorbis + MP3 (Safari). Returns {ogg, mp3} paths."""
    import soundfile as sf
    import torch

    from tiny_embedder.audio import resample
    x = resample(torch.as_tensor(wav, dtype=torch.float32), sr, SR).numpy()[: SR * CLIP_SECONDS]
    x = x / max(float(np.abs(x).max()), 1e-6) * 0.89  # same loudness for every clip
    fade = min(len(x), SR // 20)
    x[-fade:] *= np.linspace(1, 0, fade)  # no click at the cut
    out = {"seconds": round(len(x) / SR, 1)}
    for ext, fmt, sub in (("ogg", "OGG", "VORBIS"), ("mp3", "MP3", "MPEG_LAYER_III")):
        path = os.path.join(OUT, f"{name}.{ext}")
        try:
            sf.write(path, x, SR, format=fmt, subtype=sub)
            out[ext] = f"{REL}/{name}.{ext}"
        except Exception as e:  # this libsndfile cannot write it
            print(f"  {name}.{ext}: {e}")
    if "ogg" not in out and "mp3" not in out:
        sf.write(os.path.join(OUT, f"{name}.wav"), x, SR, subtype="PCM_16")
        out["wav"] = f"{REL}/{name}.wav"
    return out


def read_audio(raw):
    import soundfile as sf
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return data.mean(1), sr


def clotho_audio(ids):
    """Clotho test clips (wav bytes) by id, from the cached CLAPv2/Clotho parquet files."""
    import pyarrow.parquet as pq
    want, found = set(ids), {}
    for f in hub_file("CLAPv2/Clotho", "data/test/*.parquet"):
        names = pq.read_table(f, columns=["index"]).column("index").to_pylist()
        hit = [j for j, n in enumerate(names) if n in want and n not in found]
        if hit:
            t = pq.read_table(f, columns=["index", "audio"])
            for j in hit:
                found[names[j]] = t.slice(j, 1).to_pylist()[0]["audio"]["bytes"]
        if len(found) == len(want):
            break
    return found


def esc50_audio(names):
    import pyarrow.parquet as pq
    want, found = set(names), {}
    for f in hub_file("ashraq/esc50", "data/*.parquet"):
        t = pq.read_table(f, columns=["filename", "audio"])
        files = t.column("filename").to_pylist()
        for j, n in enumerate(files):
            if n in want:
                found[n] = t.slice(j, 1).to_pylist()[0]["audio"]["bytes"]
    return found


# ---------------------------------------------------------------------------------------------- sections
def image_text(data, model, device):
    """Flickr30k test: image -> its captions, and text -> image; with a model, the top-3 of the whole test set."""
    fl = Flickr(data)
    rows = fl.rows
    items = [{"img": fl.thumb(i), "file": rows[i]["file"], "captions": rows[i]["captions"]} for i in FLICKR]
    queries = [{"query": rows[i]["captions"][0], "answer": items[k]["img"]} for k, i in enumerate(FLICKR[:3])]
    if model:
        from tiny_embedder.api import encode_pixels
        m, tok, _ = model
        I = encode_pixels(m, center(fl.small, m.config.image_size), device)
        caps = [(c, i) for i, r in enumerate(rows) for c in r["captions"]]
        T = texts_vec(m, tok, [c for c, _ in caps], device)
        for it, i in zip(items, FLICKR):
            it["top"] = [{"text": caps[j][0], "score": s, "match": caps[j][1] == i} for j, s in top(T @ I[i], 3)]
        for q, i in zip(queries, FLICKR):
            qv = texts_vec(m, tok, [q["query"]], device)[0]
            q["top"] = [{"img": fl.thumb(j), "score": s, "match": j == i} for j, s in top(I @ qv, 3)]
        print(f"  image <-> text: top-3 of {len(rows)} pictures / {len(caps)} captions")
    return {"items": items, "queries": queries, "n_images": len(rows),
            "n_captions": sum(len(r["captions"]) for r in rows)}


def center(images, size):
    """(n, 108, 108, 3) -> the (n, size, size, 3) center, what the model sees when testing."""
    off = (images.shape[1] - size) // 2
    return np.ascontiguousarray(images[:, off:off + size, off:off + size])


def image_image(data, model, device):
    """CIFAR-10 (2,000 test pictures): a query and 5 other pictures of its class; with a model, its top-5."""
    from PIL import Image
    images = np.load(os.path.join(data, "image", "cifar10.npy"), mmap_mode="r")
    rows = load_jsonl(os.path.join(data, "image", "cifar10.jsonl"))
    labels = np.array([r["label"] for r in rows])
    thumb = lambda j: save_image(Image.fromarray(np.asarray(images[j])), f"cifar_{j}", 96)  # noqa: E731
    out = []
    for cat in CIFAR:
        same = [r["image"] for r in rows if r["category"] == cat]
        q = same[0]
        out.append({"img": thumb(q), "label": cat, "query": q,
                    "same_class": [{"img": thumb(j), "label": cat} for j in same[1:6]]})
    if model:
        from tiny_embedder.api import encode_pixels
        m, _, _ = model
        V = encode_pixels(m, center(images, m.config.image_size), device)
        for o in out:
            q = o["query"]
            s = V @ V[q]
            s[q] = -np.inf  # not itself
            o["top"] = [{"img": thumb(j), "label": rows[j]["category"], "score": sc, "match": bool(labels[j] == labels[q])}
                        for j, sc in top(s, 5)]
        print(f"  image -> image: top-5 of {len(rows)} CIFAR-10 pictures")
    for o in out:
        o.pop("query")
    return {"items": out, "n_images": len(rows)}


def audio_text(data, model, device):
    """Clotho test: 4 clips with their captions; with a model, sound -> top-3 captions and caption -> top-3 sounds."""
    rows = load_jsonl(os.path.join(data, "audio", "test.jsonl"))
    raw = clotho_audio([rows[i]["id"] for i in CLOTHO])
    if not raw:
        print("  Clotho audio not in the Hugging Face cache: clips skipped (run scripts/prepare_data.py --only audio)")

    def clip(i):
        b = raw.get(rows[i]["id"])
        return write_clip(*read_audio(b), f"clotho_{i}") if b else None

    items = [{"audio": clip(i), "full_seconds": rows[i]["seconds"], "captions": rows[i]["captions"]} for i in CLOTHO]
    if model and raw:
        from tiny_embedder.api import encode_mels
        m, tok, _ = model
        mels = np.load(os.path.join(data, "audio", "test_mel.npy"), mmap_mode="r")
        A = encode_mels(m, [np.asarray(mels[r["offset"]:r["offset"] + r["frames"]], np.float32) for r in rows], device)
        caps = [(c, i) for i, r in enumerate(rows) for c in r["captions"]]
        T = texts_vec(m, tok, [c for c, _ in caps], device)
        hits = {}
        for it, i in zip(items, CLOTHO):
            it["top"] = [{"text": caps[j][0], "score": s, "match": caps[j][1] == i} for j, s in top(T @ A[i], 3)]
            qv = texts_vec(m, tok, [rows[i]["captions"][0]], device)[0]
            it["top_audio"] = [{"clip": j, "score": s, "match": j == i, "caption": rows[j]["captions"][0]} for j, s in top(A @ qv, 3)]
            hits.update({h["clip"]: None for h in it["top_audio"]})
        more = clotho_audio([rows[j]["id"] for j in hits])
        for it in items:
            for h in it["top_audio"]:
                b = more.get(rows[h["clip"]]["id"])
                h["audio"] = write_clip(*read_audio(b), f"clotho_{h['clip']}") if b else None
        print(f"  audio <-> text: top-3 of {len(rows)} clips / {len(caps)} captions")
    return {"items": items, "n_clips": len(rows), "n_captions": sum(len(r["captions"]) for r in rows)}


def esc50(data, model, device):
    """ESC-50: 4 clips with their class; with a model, the top-3 of the 50 classes, zero-shot ("the sound of ...")."""
    rows = load_jsonl(os.path.join(data, "audio", "esc50.jsonl"))
    picks = [next(i for i, r in enumerate(rows) if r["category"] == c) for c in ESC50]
    raw = esc50_audio([rows[i]["id"] for i in picks])
    items = [{"audio": write_clip(*read_audio(raw[rows[i]["id"]]), f"esc50_{rows[i]['category']}") if rows[i]["id"] in raw else None,
              "label": rows[i]["category"].replace("_", " ")} for i in picks]
    if model:
        from tiny_embedder.api import encode_mels
        m, tok, _ = model
        mels = np.load(os.path.join(data, "audio", "esc50_mel.npy"), mmap_mode="r")
        classes = {r["label"]: r["category"].replace("_", " ") for r in rows}
        names = [classes[k] for k in sorted(classes)]
        T = texts_vec(m, tok, [f"the sound of {c}" for c in names], device)
        A = encode_mels(m, [np.asarray(mels[rows[i]["offset"]:rows[i]["offset"] + rows[i]["frames"]], np.float32)
                            for i in picks], device)
        for it, a in zip(items, A):
            it["top"] = [{"text": names[j], "score": s, "match": names[j] == it["label"]} for j, s in top(T @ a, 3)]
        print(f"  ESC-50: zero-shot top-3 of {len(names)} classes")
    return {"items": items, "n_classes": 50}


def musiccaps_audio(ids):
    """MusicCaps clips (audio bytes) by id ("<YouTube id>"), from the cached CLAPv2/MusicCaps parquet files."""
    import pyarrow.parquet as pq
    want, found = {f"{i}.wav": i for i in ids}, {}
    for f in hub_file("CLAPv2/MusicCaps", "*.parquet"):
        names = pq.read_table(f, columns=["index"]).column("index").to_pylist()
        hit = [j for j, n in enumerate(names) if n in want]
        if hit:
            pf = pq.ParquetFile(f)
            rows, start = {}, 0
            for g in range(pf.num_row_groups):  # only the row groups that hold a wanted clip
                n = pf.metadata.row_group(g).num_rows
                local = [j - start for j in hit if start <= j < start + n]
                if local:
                    t = pf.read_row_group(g, columns=["index", "audio"])
                    for j in local:
                        r = t.slice(j, 1).to_pylist()[0]
                        rows[want[r["index"]]] = r["audio"]["bytes"]
                start += n
            found.update(rows)
        if len(found) == len(want):
            break
    return found


def gtzan_audio(names):
    """GTZAN clips by file name, streamed from the cached genres.tar.gz (never extracted)."""
    import tarfile
    paths = hub_file("marsyas/gtzan", "data/genres.tar.gz")
    want, found = set(names), {}
    if not paths:
        return found
    with tarfile.open(paths[0], mode="r|gz") as tar:
        for m in tar:
            if m.isfile() and os.path.basename(m.name) in want:
                found[os.path.basename(m.name)] = tar.extractfile(m).read()
                if len(found) == len(want):
                    break
    return found


def music(data, model, device):
    """MusicCaps held-out: clips with their expert caption (+ the model's top-3 captions); GTZAN: zero-shot genre."""
    d = os.path.join(data, "audio")
    if not os.path.exists(os.path.join(d, "musiccaps_test.jsonl")):
        return None
    rows = load_jsonl(os.path.join(d, "musiccaps_test.jsonl"))
    picks = sorted(random.Random(0).sample(range(len(rows)), N_MUSICCAPS))
    raw = musiccaps_audio([rows[i]["id"] for i in picks])
    items = [{"audio": write_clip(*read_audio(raw[rows[i]["id"]]), f"musiccaps_{i}") if rows[i]["id"] in raw else None,
              "full_seconds": rows[i]["seconds"], "captions": rows[i]["captions"]} for i in picks]
    genres = []
    if os.path.exists(os.path.join(d, "gtzan.jsonl")):
        grows = load_jsonl(os.path.join(d, "gtzan.jsonl"))
        gpicks = [next(i for i, r in enumerate(grows) if r["category"] == g) for g in GTZAN if any(r["category"] == g for r in grows)]
        graw = gtzan_audio([grows[i]["id"] for i in gpicks])
        genres = [{"audio": write_clip(*read_audio(graw[grows[i]["id"]]), f"gtzan_{grows[i]['category'].replace(' ', '_')}")
                   if grows[i]["id"] in graw else None, "label": grows[i]["category"]} for i in gpicks]
    if model:
        from tiny_embedder.api import encode_mels
        from tiny_embedder.data import prompt_texts
        m, tok, _ = model
        mels = np.load(os.path.join(d, "musiccaps_test_mel.npy"), mmap_mode="r")
        A = encode_mels(m, [np.asarray(mels[r["offset"]:r["offset"] + r["frames"]], np.float32) for r in rows], device)
        caps = [(c, i) for i, r in enumerate(rows) for c in r["captions"]]
        T = texts_vec(m, tok, [c for c, _ in caps], device)
        for it, i in zip(items, picks):
            it["top"] = [{"text": caps[j][0], "score": s, "match": caps[j][1] == i} for j, s in top(T @ A[i], 3)]
        if genres:
            gmels = np.load(os.path.join(d, "gtzan_mel.npy"), mmap_mode="r")
            names = sorted({r["label"]: r["category"] for r in grows}.items())
            P = prompt_texts([n for _, n in names], "music")
            G = texts_vec(m, tok, [p for ps in P for p in ps], device).reshape(len(P), len(P[0]), -1).mean(1)
            G /= np.linalg.norm(G, axis=1, keepdims=True)
            V = encode_mels(m, [np.asarray(gmels[grows[i]["offset"]:grows[i]["offset"] + grows[i]["frames"]], np.float32)
                                for i in gpicks], device)
            for it, v in zip(genres, V):
                it["top"] = [{"text": names[j][1], "score": s, "match": names[j][1] == it["label"]} for j, s in top(G @ v, 3)]
        print(f"  music: top-3 of {len(caps)} MusicCaps captions, GTZAN zero-shot of {len(genres)} clips")
    return {"items": items, "genres": genres, "n_clips": len(rows), "n_captions": sum(len(r["captions"]) for r in rows),
            "n_genres": 10}


def text(data, model, device, k_chars=420):
    """SQuAD dev and MS MARCO dev: a query and its right passage; with a model, the top-3 of the whole corpus."""
    out = []
    for name, label, n in (("squad_dev", "SQuAD dev", 2), ("msmarco_dev", "MS MARCO dev", 2)):
        d = os.path.join(data, "text", "eval", name)
        corpus = {r["id"]: r["text"] for r in load_jsonl(os.path.join(d, "corpus.jsonl"))}
        queries = load_jsonl(os.path.join(d, "queries.jsonl"))
        qrels = json.load(open(os.path.join(d, "qrels.json")))
        picks = random.Random(0).sample(queries, n)  # a fixed random draw, not picked by hand
        items = [{"dataset": label, "query": q["text"],
                  "answer": [corpus[p][:k_chars] for p in qrels[q["id"]]][0]} for q in picks]
        if model:
            m, tok, _ = model
            ids = list(corpus)
            P = texts_vec(m, tok, [corpus[p] for p in ids], device)
            Q = texts_vec(m, tok, [q["text"] for q in picks], device)
            for it, q, qv in zip(items, picks, Q):
                it["top"] = [{"text": corpus[ids[j]][:k_chars], "score": s, "match": ids[j] in qrels[q["id"]]}
                             for j, s in top(P @ qv, 3)]
            print(f"  {label}: top-3 of {len(ids):,} passages")
        for it in items:
            it["corpus"] = len(corpus)
        out += items
    return {"items": out}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--store", default=os.path.expanduser(os.environ.get("TINY_MODELS", "~/.cache/tiny-models")))
    p.add_argument("--device", default="cpu", help="cpu (default: the GPU may be training), mps, cuda")
    p.add_argument("--no-models", dest="models", action="store_false", help="data samples only")
    p.add_argument("--docs", default=DOCS, help="the site folder (another one for a dry run)")
    args = p.parse_args(argv)

    global OUT
    OUT = os.path.join(args.docs, "assets", "examples")

    import torch
    torch.set_grad_enabled(False)
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    models, loaded = {}, {}
    for name in ("text", "image", "audio"):
        path = find_model(name, args.ckpt_dir, args.store) if args.models else None
        if path:
            loaded[name] = load_model(path, args.device)
            models[name] = loaded[name][2]
        print(f"{name} model: {path or 'not trained yet (data samples only)'}")

    out = {"generated": datetime.date.today().isoformat(), "models": models}
    out["image_text"] = image_text(args.data_dir, loaded.get("image"), args.device)
    out["image_image"] = image_image(args.data_dir, loaded.get("image"), args.device)
    out["audio"] = audio_text(args.data_dir, loaded.get("audio"), args.device)
    out["esc50"] = esc50(args.data_dir, loaded.get("audio"), args.device)
    out["music"] = music(args.data_dir, loaded.get("audio"), args.device)
    out["text"] = text(args.data_dir, loaded.get("text"), args.device)

    path = os.path.join(args.docs, "assets", "examples.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    with open(path.replace(".json", ".js"), "w", encoding="utf-8") as f:  # examples.js: the page reads it without a server too
        f.write("window.EXAMPLES = " + json.dumps(out, ensure_ascii=False) + ";\n")
    size = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print(f"-> {path} (+ .js), {OUT}/: {len(os.listdir(OUT))} files, {size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
