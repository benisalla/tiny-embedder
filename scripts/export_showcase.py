"""
The data of the website (docs/index.html) and the pictures of the README, computed by the trained models.

    python scripts/export_showcase.py               # -> docs/assets/showcase.js, showcase/ and readme/

Everything comes from test sets that were never used for training. Samples are the first items of a seeded random
draw (seed 0), never picked after looking at the results, so wrong answers are shown too.
"""
import argparse
import json
import os
import random
import shutil
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import export_examples as ex  # noqa: E402
from tiny_embedder.api import encode_mels, encode_pixels  # noqa: E402
from tiny_embedder.data import load_jsonl, prompt_texts  # noqa: E402

DOCS = os.path.join(ROOT, "docs")
MEDIA = os.path.join(DOCS, "assets", "showcase")
README_DIR = os.path.join(DOCS, "assets", "readme")
N_MATRIX, N_SIMILAR, TOP = 5, 5, 5
ESC_GROUPS = ["Animals", "Nature and water", "Human, not speech", "Indoor", "Outdoor and city"]  # ESC-50 order


def pct(v):
    return f"{100 * v:.1f}%"


def cut(text, n):
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def draw(n_items, k, seed=0):
    return random.Random(seed).sample(range(n_items), k)


def matrix(rows, cols, values, note):
    """rows[i] goes with cols[i]; hits = rows whose highest score is their own pair."""
    v = np.asarray(values, np.float32)
    return {"rows": rows, "cols": cols, "values": [[round(float(x), 3) for x in r] for r in v],
            "hits": int((v.argmax(1) == np.arange(len(v))).sum()), "note": note}


def table(title, note, columns, rows):
    """rows = [(name, [cell, ...], is_ours)]"""
    return {"title": title, "note": note, "columns": columns,
            "rows": [{"name": n, "cells": c, "ours": o} for n, c, o in rows]}


def benchmark_table(results, sets, modality, metrics, headers, title, note):
    """One row per (test set, model) of docs/assets/results.json."""
    rows = []
    for key, label in sets:
        models = results[modality][key]["models"]
        for name in (modality, "bm25", "colour_hist", "mel_stats", "chance"):
            if name not in models or (name == "chance" and modality == "text"):
                continue
            m = models[name]
            who = "tiny-embedder" if name == modality else m["label"]
            cells = [who] + [pct(m[k]) if k in m else "–" for k in metrics]
            rows.append((label, cells, name == modality))
    return table(title, note, ["Test set", "Model"] + headers, rows)


# ---------------------------------------------------------------------------------------------- text
def text_section(data, model, device, results):
    m, tok, _ = model
    d = os.path.join(data, "text", "eval", "squad_dev")
    corpus = load_jsonl(os.path.join(d, "corpus.jsonl"))
    ids = [r["id"] for r in corpus]
    queries = load_jsonl(os.path.join(d, "queries.jsonl"))
    qrels = json.load(open(os.path.join(d, "qrels.json")))
    P = ex.texts_vec(m, tok, [r["text"] for r in corpus], device)
    order = random.Random(0).sample(range(len(queries)), len(queries))

    # matrix: the first N drawn questions whose right passages differ
    picked, seen = [], set()
    for i in order:
        right = next(iter(qrels[queries[i]["id"]]))
        if right not in seen:
            picked.append((i, ids.index(right)))
            seen.add(right)
        if len(picked) == N_MATRIX:
            break
    Q = ex.texts_vec(m, tok, [queries[i]["text"] for i, _ in picked], device)
    mat = matrix([{"text": queries[i]["text"]} for i, _ in picked],
                 [{"text": cut(corpus[p]["text"], 90), "full": cut(corpus[p]["text"], 400)} for _, p in picked],
                 Q @ P[[p for _, p in picked]].T,
                 f"{N_MATRIX} questions (rows) against their {N_MATRIX} passages (columns). The right pair is on the diagonal.")

    # search: the next drawn questions, over the whole corpus
    search = []
    for i in order[40:40 + 4]:
        q = queries[i]
        s = P @ ex.texts_vec(m, tok, [q["text"]], device)[0]
        right = {ids.index(r) for r in qrels[q["id"]]}
        ranking = np.argsort(-s, kind="stable")
        search.append({"query": q["text"], "right_rank": int(min(np.where(ranking == r)[0][0] for r in right)) + 1,
                       "top": [{"text": cut(corpus[j]["text"], 220), "score": round(float(s[j]), 3), "match": int(j) in right}
                               for j in ranking[:3]]})
    acc = [benchmark_table(results, [("squad_dev", "SQuAD dev"), ("msmarco_dev", "MS MARCO dev"), ("scifact", "SciFact")],
                           "text", ["R@1", "R@10", "MRR@10"], ["Right in top 1", "Right in top 10", "MRR@10"],
                           "Question → passage, whole test sets",
                           "BM25 (keyword search) is the baseline to beat, and it is still ahead of this small model.")]
    return {"matrix": mat, "search": search, "n_passages": len(corpus), "accuracy": acc}


# ---------------------------------------------------------------------------------------------- image
def image_section(data, model, device, results):
    from PIL import Image
    m, tok, _ = model
    d = os.path.join(data, "image")
    fl = ex.Flickr(data)
    I = encode_pixels(m, ex.center(fl.small, m.config.image_size), device)

    picks = draw(len(fl.rows), N_MATRIX)
    caps = [fl.rows[i]["captions"][0] for i in picks]
    mat = matrix([{"img": fl.thumb(i), "alt": c} for i, c in zip(picks, caps)], [{"text": cut(c, 75), "full": c} for c in caps],
                 I[picks] @ ex.texts_vec(m, tok, caps, device).T,
                 f"{N_MATRIX} test photos (rows) against their {N_MATRIX} captions (columns). The right pair is on the diagonal.")

    similar = []
    for i in draw(len(fl.rows), N_SIMILAR, seed=1):
        s = I @ I[i]
        s[i] = -np.inf
        similar.append({"img": fl.thumb(i), "alt": fl.rows[i]["captions"][0],
                        "top": [{"img": fl.thumb(j), "alt": fl.rows[j]["captions"][0], "score": sc}
                                for j, sc in ex.top(s, TOP)]})

    # CIFAR-10: precision of the 10 nearest pictures, per class (same method as evaluate_all.py)
    images = np.load(os.path.join(d, "cifar10.npy"))
    rows = load_jsonl(os.path.join(d, "cifar10.jsonl"))
    labels = np.array([r["label"] for r in rows])
    V = encode_pixels(m, ex.center(images, m.config.image_size), device)
    p10 = precision_at_10(V, labels)
    names = {r["label"]: r["category"] for r in rows}
    labelled = []
    for i in draw(len(rows), 4, seed=2):
        s = V @ V[i]
        s[i] = -np.inf
        thumb = lambda j: ex.save_image(Image.fromarray(images[j]), f"cifar_{j}", 96)  # noqa: E731
        labelled.append({"img": thumb(i), "label": names[labels[i]],
                         "top": [{"img": thumb(j), "label": names[labels[j]], "score": sc,
                                  "match": bool(labels[j] == labels[i])} for j, sc in ex.top(s, TOP)]})
    per_class = sorted(names, key=lambda c: -p10[labels == c].mean())
    acc = [table("Picture → similar pictures, per class (CIFAR-10, never trained on)",
                 f"Of the 10 nearest pictures, how many show the same thing. All {len(rows):,} pictures; chance is 10%. "
                 f"Overall: {pct(p10.mean())}.", ["Class", "Same class in the top 10"],
                 [(names[c], [pct(p10[labels == c].mean())], False) for c in per_class]),
           zero_shot_table(d, m, tok, device),
           benchmark_table(results, [("flickr30k_test", "Flickr30k (1,000 photos)"), ("coco_test", "COCO (5,000 photos)")],
                           "image", ["text->R@1", "text->R@5", "text->R@10"], ["Right in top 1", "top 5", "top 10"],
                           "Caption → photo, whole test sets", "How often the right photo is among the first results.")]
    return {"matrix": mat, "similar": similar, "labelled": labelled, "n_images": len(fl.rows),
            "n_labelled": len(rows), "accuracy": acc}


def precision_at_10(V, labels):
    S = V @ V.T
    np.fill_diagonal(S, -np.inf)
    nearest = np.argsort(-S, axis=1, kind="stable")[:, :10]
    return (labels[nearest] == labels[:, None]).mean(1)


def zero_shot_table(d, m, tok, device):
    """CIFAR-100: the best and worst classes when the class is chosen from text prompts alone."""
    rows = load_jsonl(os.path.join(d, "cifar100_test.jsonl"))
    images = np.load(os.path.join(d, "cifar100_test.npy"), mmap_mode="r")
    labels = np.array([r["label"] for r in rows])
    classes = {r["label"]: r["category"].replace("_", " ") for r in rows}
    names = [classes[k] for k in sorted(classes)]
    acc = zero_shot_hits(encode_pixels(m, ex.center(images, m.config.image_size), device),
                         prompt_texts(names, "image"), labels, m, tok, device)
    per = np.array([acc[labels == c].mean() for c in range(len(names))])
    order = np.argsort(-per, kind="stable")
    cells = [(names[c], [pct(per[c])], False) for c in list(order[:5]) + list(order[-5:])]
    return table("Naming a picture without training on its classes: 5 best and 5 worst of 100 (CIFAR-100)",
                 f"The model picks the class whose sentence is closest to the picture. Overall: {pct(acc.mean())}; "
                 "chance is 1%.", ["Class", "Named correctly"], cells)


def zero_shot_hits(V, prompts, labels, m, tok, device):
    """-> bool (n,): the nearest class (mean of its prompts) is the right one."""
    T = ex.texts_vec(m, tok, [p for ps in prompts for p in ps], device).reshape(len(prompts), len(prompts[0]), -1).mean(1)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    return (V @ T.T).argmax(1) == labels


# ---------------------------------------------------------------------------------------------- audio
def mel_rows(data, stem, rows):
    mels = np.load(os.path.join(data, "audio", f"{stem}_mel.npy"), mmap_mode="r")
    return [np.asarray(mels[r["offset"]:r["offset"] + r["frames"]], np.float32) for r in rows]


def audio_section(data, model, device, results):
    m, tok, _ = model
    d = os.path.join(data, "audio")

    rows = load_jsonl(os.path.join(d, "test.jsonl"))
    picks = draw(len(rows), N_MATRIX)
    A = encode_mels(m, mel_rows(data, "test", [rows[i] for i in picks]), device)
    caps = [rows[i]["captions"][0] for i in picks]
    raw = ex.clotho_audio([rows[i]["id"] for i in picks])
    clips = [{"audio": ex.write_clip(*ex.read_audio(raw[rows[i]["id"]]), f"clotho_{i}"), "label": f"clip {k + 1}"}
             for k, i in enumerate(picks)]
    mat = matrix(clips, [{"text": c} for c in caps], A @ ex.texts_vec(m, tok, caps, device).T,
                 f"{N_MATRIX} test sounds (rows) against their {N_MATRIX} captions (columns). The right pair is on the diagonal.")

    esc = load_jsonl(os.path.join(d, "esc50.jsonl"))
    labels = np.array([r["label"] for r in esc])
    names = {r["label"]: r["category"].replace("_", " ") for r in esc}
    V = encode_mels(m, mel_rows(data, "esc50", esc), device)
    queries = draw(len(esc), N_SIMILAR, seed=1)
    found = []
    for i in queries:
        s = V @ V[i]
        s[i] = -np.inf
        found.append((i, ex.top(s, 3)))
    raw = ex.esc50_audio([esc[j]["id"] for i, hits in found for j in [i] + [h for h, _ in hits]])

    def clip(j):
        return ex.write_clip(*ex.read_audio(raw[esc[j]["id"]]), f"esc50_{j}")

    similar = [{"audio": clip(i), "label": names[labels[i]],
                "top": [{"audio": clip(j), "label": names[labels[j]], "score": sc,
                         "match": bool(labels[j] == labels[i])} for j, sc in hits]} for i, hits in found]

    p10 = precision_at_10(V, labels)
    hit = zero_shot_hits(V, [[f"the sound of {names[c]}"] for c in range(50)], labels, m, tok, device)
    groups = labels // 10
    esc_table = table("Everyday sounds, per group (ESC-50, 2,000 clips, never trained on)",
                      f"Named correctly = the model picks the right one of 50 classes (chance 2%). Overall: "
                      f"{pct(hit.mean())} named, {pct(p10.mean())} same class in the 10 nearest sounds.",
                      ["Group", "Named correctly", "Same class in the top 10"],
                      [(g, [pct(hit[groups == k].mean()), pct(p10[groups == k].mean())], False)
                       for k, g in enumerate(ESC_GROUPS)])

    gtzan = load_jsonl(os.path.join(d, "gtzan.jsonl"))
    gl = np.array([r["label"] for r in gtzan])
    genres = {r["label"]: r["category"] for r in gtzan}
    G = encode_mels(m, mel_rows(data, "gtzan", gtzan), device)
    gp = precision_at_10(G, gl)
    gh = zero_shot_hits(G, prompt_texts([genres[c] for c in sorted(genres)], "music"), gl, m, tok, device)
    gtzan_table = table("Music genres (GTZAN, 999 songs, never trained on)",
                        f"Chance is 10%. Overall: {pct(gh.mean())} named, {pct(gp.mean())} same genre in the top 10.",
                        ["Genre", "Named correctly", "Same genre in the top 10"],
                        [(genres[c], [pct(gh[gl == c].mean()), pct(gp[gl == c].mean())], False)
                         for c in sorted(genres, key=lambda c: -gh[gl == c].mean())])
    acc = [esc_table, gtzan_table,
           benchmark_table(results, [("clotho_test", "Clotho (1,045 clips)"), ("audiocaps_test", "AudioCaps (957 clips)"),
                                     ("musiccaps_test", "MusicCaps (803 clips)")],
                           "audio", ["text->R@1", "text->R@5", "text->R@10"], ["Right in top 1", "top 5", "top 10"],
                           "Caption → sound, whole test sets", "How often the right sound is among the first results.")]
    return {"matrix": mat, "similar": similar, "n_clips": len(esc), "accuracy": acc}


# ---------------------------------------------------------------------------------------------- README pictures
def figures(out):
    """Static PNGs of the same examples, for the README (GitHub cannot run the page)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image
    blues = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    load = lambda p: Image.open(os.path.join(DOCS, p))  # noqa: E731
    wrap = lambda t, w: "\n".join(__import__("textwrap").wrap(cut(t, w * 3 - 4), w))  # noqa: E731

    def heatmap(sec, name, row_label):
        v = np.array(sec["matrix"]["values"])
        n = len(v)
        pics = "img" in sec["matrix"]["rows"][0]
        fig = plt.figure(figsize=(11, 5.9), dpi=150)
        H = 0.84  # the grid's share of the height; the captions sit above it
        ax = fig.add_axes([0.24, 0.02, 0.74, H])
        ax.imshow(v, cmap=blues, vmin=min(0, v.min()), vmax=max(v.max(), 0.6), aspect="auto")
        ax.set_xticks(range(n), [wrap(c["text"], 22) for c in sec["matrix"]["cols"]], fontsize=8.5)
        ax.xaxis.tick_top()
        ax.set_yticks([])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=12,
                        color="white" if v[i, j] > 0.36 else "#0b0b0b", fontweight="bold" if i == j else "normal")
            ax.plot([i - .48, i + .48, i + .48, i - .48, i - .48], [i - .47, i - .47, i + .47, i + .47, i - .47],
                    color="#eb6834", lw=2)
        for i, r in enumerate(sec["matrix"]["rows"]):
            y = 0.02 + H * (n - 1 - i) / n
            if pics:
                a = fig.add_axes([0.11, y + 0.006, 0.115, H / n - 0.012])
                a.imshow(load(r["img"]))
                a.axis("off")
            else:
                label = r.get("text") or row_label.format(i + 1)
                fig.text(0.23, y + H / 2 / n, wrap(label, 30), ha="right", va="center", fontsize=9)
        fig.savefig(os.path.join(README_DIR, f"{name}_matrix.png"), facecolor="white")
        plt.close(fig)

    def strip(items, name, caption):
        n, k = len(items), len(items[0]["top"])
        fig, axes = plt.subplots(n, k + 1, figsize=((k + 1) * 1.7, n * 1.95), dpi=140)
        for row, it in zip(axes, items):
            for j, (a, x) in enumerate(zip(row, [it] + it["top"])):
                a.imshow(load(x["img"]), interpolation="lanczos")
                a.set_xticks([])
                a.set_yticks([])
                color = "#6a4ae8" if j == 0 else {True: "#1a8f5a", False: "#d04545", None: "#cccccc"}[x.get("match")]
                for s in a.spines.values():
                    s.set_color(color)
                    s.set_linewidth(3)
                a.set_title(caption(x, j), fontsize=9, color="#0b0b0b")
        fig.tight_layout(w_pad=0.6, h_pad=0.8)
        fig.savefig(os.path.join(README_DIR, f"{name}.jpg"), facecolor="white", pil_kwargs={"quality": 88})
        plt.close(fig)

    heatmap(out["text"], "text", "question {}")
    heatmap(out["image"], "image", "photo {}")
    heatmap(out["audio"], "audio", "clip {}")
    strip(out["image"]["similar"], "image_similar", lambda x, j: "query" if j == 0 else f"{x['score']:.2f}")
    strip(out["image"]["labelled"], "image_labelled",
          lambda x, j: f"query: {x['label']}" if j == 0 else f"{x['label']} {x['score']:.2f}")


def readme_block(out):
    """The Markdown between <!-- EXAMPLES --> marks."""
    def md(t):
        head = "| " + " | ".join(t["columns"]) + " |"
        lines = [f"**{t['title']}**", "", t["note"], "", head, "|---" * len(t["columns"]) + "|"]
        for r in t["rows"]:
            cells = [r["name"]] + r["cells"]
            if r["ours"]:
                cells = [f"**{c}**" for c in cells]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    T, I, A = out["text"], out["image"], out["audio"]
    img = lambda n, alt, ext="png": f'<img src="docs/assets/readme/{n}.{ext}" alt="{alt}" width="900">'  # noqa: E731
    parts = ["### Pictures", "",
             f"**How close is each photo to each caption?** Cosine similarity, higher is closer. Right answer on top for "
             f"{I['matrix']['hits']} of {N_MATRIX} photos.", "", img("image_matrix", "photo against caption similarity"), "",
             f"**Similar photos.** Left: the query. Then the {TOP} nearest of {I['n_images']:,} test photos.", "",
             img("image_similar", "similar photos", "jpg"), "",
             "**Same test with labels** (CIFAR-10, tiny 32 px pictures). Green = same class, red = another class.", "",
             img("image_labelled", "similar pictures with their class", "jpg"), "", md(I["accuracy"][0]), "",
             md(I["accuracy"][2]), "",
             "### Sounds", "",
             f"Right caption on top for {A['matrix']['hits']} of {N_MATRIX} sounds. Listen to the clips on the website.",
             "", img("audio_matrix", "sound against caption similarity"), "",
             "**Similar sounds** (ESC-50): the 3 nearest clips of each query.", "",
             "| Query | 1st | 2nd | 3rd |", "|---|---|---|---|"]
    link = lambda x: f"[{x['label']}](docs/{x['audio']['mp3']})"  # noqa: E731
    for q in A["similar"]:
        parts.append(f"| {link(q)} | " + " | ".join(
            f"{'✅' if h['match'] else '❌'} {link(h)} {h['score']:.2f}" for h in q["top"]) + " |")
    parts += ["", md(A["accuracy"][0]), "", md(A["accuracy"][1]), "", "### Text", "",
              f"Right passage on top for {T['matrix']['hits']} of {N_MATRIX} questions.", "",
              img("text_matrix", "question against passage similarity"), "",
              f"**Search in {T['n_passages']:,} passages**", "", "| Question | Best passage found | Score | Right one at rank |",
              "|---|---|---|---|"]
    for s in T["search"]:
        b = s["top"][0]
        parts.append(f"| {s['query']} | {'✅' if b['match'] else '❌'} {cut(b['text'], 110)} | {b['score']:.2f} | {s['right_rank']} |")
    parts += ["", md(T["accuracy"][0])]
    return "\n".join(parts).replace("\r", "")


def fill_readme(path, body):
    text = open(path, encoding="utf-8").read()
    start, end = "<!-- EXAMPLES -->", "<!-- /EXAMPLES -->"
    if start not in text or end not in text:
        raise SystemExit(f"{path} has no {start} marks")
    head, rest = text.split(start, 1)
    tail = rest.split(end, 1)[1]
    open(path, "w", encoding="utf-8").write(f"{head}{start}\n{body}\n{end}{tail}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--store", default=os.path.expanduser(os.environ.get("TINY_MODELS", "~/.cache/tiny-models")))
    p.add_argument("--device", default="cpu")
    p.add_argument("--readme", default=os.path.join(ROOT, "README.md"))
    args = p.parse_args(argv)

    import torch
    torch.set_grad_enabled(False)
    for folder in (MEDIA, README_DIR):
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
    ex.OUT, ex.REL = MEDIA, "assets/showcase"
    results = json.load(open(os.path.join(DOCS, "assets", "results.json")))
    models = {}
    for name in ("text", "image", "audio"):
        path = ex.find_model(name, args.ckpt_dir, args.store)
        if not path:
            raise SystemExit(f"no finished {name} model")
        models[name] = ex.load_model(path, args.device)
    out = {}
    for name, section in (("text", text_section), ("image", image_section), ("audio", audio_section)):
        out[name] = section(args.data_dir, models[name], args.device, results)
        print(f"{name}: right pair on top for {out[name]['matrix']['hits']}/{N_MATRIX} matrix rows", flush=True)
    with open(os.path.join(DOCS, "assets", "showcase.js"), "w", encoding="utf-8") as f:
        f.write("window.SHOWCASE = " + json.dumps(out, ensure_ascii=False) + ";\n")
    figures(out)
    fill_readme(args.readme, readme_block(out))
    print("-> docs/assets/showcase.js, showcase/, readme/, README.md")


if __name__ == "__main__":
    main()
