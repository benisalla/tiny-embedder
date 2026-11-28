"""
Graphs from the training metrics (checkpoints/*.metrics.jsonl) and the benchmark (docs/assets/results.json).

    python scripts/plot_metrics.py                  # -> docs/assets/plots/*.png

    training.png   loss and validation score of every run, with vs without tiny-bert pre-training
    text.png       Recall@10 / nDCG@10 on SQuAD dev, MS MARCO dev, SciFact for every model and baseline
    image.png      Flickr30k / COCO test Recall@1/5/10 both directions, CIFAR-100 / Tiny-ImageNet zero-shot, CIFAR-10
    audio.png      Clotho / AudioCaps / MusicCaps test Recall@1/5/10 both directions, ESC-50 and GTZAN zero-shot + mAP
and copies results.json into docs/details.html (the page reads it from there, no server needed), the README tables
between <!-- RESULTS --> marks, and the data table (data/sources.json, real counts) between <!-- DATA --> marks.

    python scripts/plot_metrics.py --data_only      # only the data tables (README + page) from data/sources.json
"""
import argparse
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# NO_BERT=1 (tiny-bert not trained yet): the "main" models start from random weights
INIT = "random init" if os.environ.get("NO_BERT") == "1" else "tiny-bert init"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a8984"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
COLORS = {"text": BLUE, "image": BLUE, "audio": BLUE, "text_scratch": ORANGE, "image_scratch": ORANGE,
          "audio_scratch": ORANGE, "bm25": AQUA, "tiny_bert_raw": YELLOW, "minilm": MAGENTA, "untrained": GRAY,
          "chance": "#c9c8c3", "mel_stats": AQUA, "colour_hist": AQUA}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "axes.titlesize": 11,
    "axes.titlecolor": INK, "legend.frameon": False, "axes.axisbelow": True,
})


def read(path):
    if not os.path.exists(path):
        return [], []
    rows = [json.loads(line) for line in open(path)]
    return [r for r in rows if r["kind"] == "train"], [r for r in rows if r["kind"] == "eval"]


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)
    print(f"-> {os.path.join(out, name)}")


def bars(ax, models, keys, title, order):
    names = [n for n in order if n in models]
    w = 0.8 / max(1, len(names))
    for j, n in enumerate(names):
        xs = [i + (j - (len(names) - 1) / 2) * w for i in range(len(keys))]
        ys = [models[n].get(k, 0) for k in keys]
        ax.bar(xs, ys, w * 0.92, color=COLORS.get(n, GRAY), label=models[n]["label"])
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylim(0, 1.05 * max([models[n].get(k, 0) for n in names for k in keys] + [0.05]) + 0.05)
    ax.set_title(title)


def plot_training(ckpt_dir, out):
    runs = [("text", "val_acc/msmarco_mrr10", "MS MARCO val MRR@10"), ("image", "val_acc/mean_recall", "Flickr30k val mean recall"),
            ("audio", "val_acc/mean_recall", "Clotho val mean recall")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for c, (m, key, title) in enumerate(runs):
        for name, color, lab in ((m, BLUE, INIT), (f"{m}_scratch", ORANGE, "no pre-training")):
            tr, ev = read(os.path.join(ckpt_dir, f"{name}.pt.metrics.jsonl"))
            if tr:
                axes[0, c].plot([r["step"] for r in tr], [r["loss"] for r in tr], color=color, label=lab, alpha=0.85)
            if ev:
                axes[1, c].plot([r["step"] for r in ev], [r.get(key, 0) for r in ev], color=color, label=lab)
        axes[0, c].set_title(f"{m}: contrastive loss (train)")
        axes[1, c].set_title(f"{m}: {title}")
        axes[1, c].set_xlabel("step")
        axes[0, c].legend()
    save(fig, out, "training.png")


def plot_results(results, out):
    order_text = ["text", "text_scratch", "tiny_bert_raw", "bm25", "minilm"]
    if "text" in results:
        sets = [s for s in ("squad_dev", "msmarco_dev", "scifact") if s in results["text"]]
        fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4.2))
        for ax, s in zip(axes if len(sets) > 1 else [axes], sets):
            bars(ax, results["text"][s]["models"], ["R@1", "R@10", "R@100", "nDCG@10"], s, order_text)
        handles, labels = (axes[0] if len(sets) > 1 else axes).get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(os.path.join(out, "text.png"), dpi=150), plt.close(fig)
        print(f"-> {os.path.join(out, 'text.png')}")
    order = ["image", "image_scratch", "audio", "audio_scratch", "untrained", "chance"]
    panels = {
        "image": [("flickr30k_test", "Flickr30k test", "x"), ("coco_test", "COCO test", "x"),
                  ("cifar100", "CIFAR-100: zero-shot", ["top1", "top5"]),
                  ("tinyimagenet", "Tiny-ImageNet val: zero-shot", ["top1", "top5"]),
                  ("cifar10", "CIFAR-10: image -> image", ["mAP", "P@10"])],
        "audio": [("clotho_test", "Clotho test", "x"), ("audiocaps_test", "AudioCaps test", "x"),
                  ("musiccaps_test", "MusicCaps held-out", "x"),
                  ("esc50", "ESC-50: zero-shot, sound -> sound", ["zero_shot_acc", "mAP", "P@10"]),
                  ("gtzan", "GTZAN: zero-shot genre, music -> music", ["zero_shot_acc", "mAP", "P@10"])],
    }
    for part, sets in panels.items():
        R = results.get(part, {})
        axes_spec = []
        for key, title, keys in sets:
            if key not in R or not R[key].get("models"):
                continue
            if keys == "x":
                axes_spec.append((R[key]["models"], ["text->R@1", "text->R@5", "text->R@10"], f"{title}: text -> {part}"))
                axes_spec.append((R[key]["models"], ["->text R@1", "->text R@5", "->text R@10"], f"{title}: {part} -> text"))
            else:
                axes_spec.append((R[key]["models"], keys, title))
        if not axes_spec:
            continue
        cols = min(4, len(axes_spec))
        rows = -(-len(axes_spec) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.0 * rows), squeeze=False)
        for ax, (models, keys, title) in zip(axes.ravel(), axes_spec):
            bars(ax, models, keys, title, order + ["mel_stats", "colour_hist"])
        for ax in axes.ravel()[len(axes_spec):]:
            ax.axis("off")
        handles, labels = {}, {}
        for ax in axes.ravel():
            for h, lab in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=4, fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(os.path.join(out, f"{part}.png"), dpi=150), plt.close(fig)
        print(f"-> {os.path.join(out, f'{part}.png')}")


def embed_in_page(results, page):
    """Put the results inside <script id="results-data"> of the project page."""
    if not os.path.exists(page):
        return
    html = open(page, encoding="utf-8").read()
    data = json.dumps(results, separators=(",", ":")).replace("</", "<\\/")
    html = re.sub(r'(<script id="results-data" type="application/json">).*?(</script>)',
                  lambda m: m.group(1) + data + m.group(2), html, count=1, flags=re.S)
    open(page, "w", encoding="utf-8").write(html)
    print(f"-> {page}")


def pct(v):
    return "–" if v is None else f"{100 * v:.1f}"


def md_table(models, order, cols, names=None):
    names = names or {}
    lines = ["| Model | " + " | ".join(names.get(c, c) for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for k in order:
        if k in models:
            m = models[k]
            label = f"**{m['label']}**" if k in ("text", "image", "audio") else m["label"]
            lines.append(f"| {label} | " + " | ".join(pct(m.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def readme_results(results):
    """Markdown tables of every measured number (in %), for the README."""
    out = []
    T = results.get("text", {})
    titles = {"squad_dev": "SQuAD dev (question -> paragraph)", "msmarco_dev": "MS MARCO dev subset",
              "scifact": "SciFact (out of domain)"}
    for s in ("squad_dev", "msmarco_dev", "scifact"):
        if s in T:
            out.append(f"**Text: {titles[s]}**, {T[s]['n_queries']:,} queries, {T[s]['n_docs']:,} documents")
            out.append(md_table(T[s]["models"], ["text", "text_scratch", "tiny_bert_raw", "bm25", "minilm"],
                                ["R@1", "R@5", "R@10", "R@100", "MRR@10", "nDCG@10"]))
    cm = ["text->R@1", "text->R@5", "text->R@10", "->text R@1", "->text R@5", "->text R@10"]
    I, A = results.get("image", {}), results.get("audio", {})
    for key, title, what, short in (("flickr30k_test", "Flickr30k test", "images", "I"),
                                    ("coco_test", "COCO test (Karpathy 5k)", "images", "I")):
        if "n_items" in I.get(key, {}):
            out.append(f"**Image: {title}**, {I[key]['n_items']:,} {what}, {I[key]['n_captions']:,} captions")
            out.append(md_table(I[key]["models"], ["image", "image_scratch", "untrained", "chance"], cm,
                                {c: c.replace("text->", f"T→{short} ").replace("->text ", f"{short}→T ") for c in cm}))
    for key, title in (("cifar100", "CIFAR-100 test"), ("tinyimagenet", "Tiny-ImageNet validation")):
        if key in I:
            out.append(f"**Image: {title}**, {I[key]['n_images']:,} images, {I[key]['n_classes']} classes, zero-shot "
                       "(mean of 8 text prompts per class, held-out images)")
            out.append(md_table(I[key]["models"], ["image", "image_scratch", "untrained", "chance"], ["top1", "top5"],
                                {"top1": "top-1", "top5": "top-5"}))
    if "cifar10" in I:
        out.append(f"**Image → image: CIFAR-10**, {I['cifar10']['n_images']:,} images, 10 classes, never trained on "
                   "(right = same class)")
        out.append(md_table(I["cifar10"]["models"], ["image", "image_scratch", "colour_hist", "untrained", "chance"],
                            ["mAP", "P@10"], {}))
    for key, title in (("clotho_test", "Clotho test"), ("audiocaps_test", "AudioCaps test"),
                       ("musiccaps_test", "MusicCaps held-out 15% (music)")):
        if "n_items" in A.get(key, {}):
            C = A[key]
            out.append(f"**Audio: {title}**, {C['n_items']:,} clips, {C['n_captions']:,} captions")
            out.append(md_table(C["models"], ["audio", "audio_scratch", "untrained", "chance"], cm,
                                {c: c.replace("text->", "T→A ").replace("->text ", "A→T ") for c in cm}))
    for key, title in (("esc50", "ESC-50 (prompt \"the sound of <class>\") and sound → sound search"),
                       ("gtzan", "GTZAN genres (mean of 8 music prompts) and music → music search")):
        if key in A:
            out.append(f"**Audio: {A[key]['n_clips']:,} clips, {A[key]['n_classes']} classes, never trained on: {title}** "
                       "(right = same class)")
            out.append(md_table(A[key]["models"], ["audio", "audio_scratch", "mel_stats", "untrained", "chance"],
                                ["zero_shot_acc", "mAP", "P@10"], {"zero_shot_acc": "zero-shot acc"}))
    return "\n\n".join(out) + "\n\nAll numbers in %. R@k = Recall@k (text: share of the relevant documents in " \
        "the top k; image / audio: a right item in the top k)."


DATA_NAMES = {
    "msmarco": "MS MARCO triplets, BM25 negative (`sentence-transformers/msmarco-bm25`)",
    "squad": "SQuAD v1.1 train, negative from the same article", "nq": "Natural Questions, BM25 negative",
    "gooaq": "GooAQ (seeded 300k of 3M), BM25 negative", "flickr30k": "Flickr30k (Karpathy split)",
    "coco": "COCO captions (14 of 38 shards; Karpathy 5k test)", "tinyimagenet": "Tiny-ImageNet, 200 classes (prompts)",
    "cifar100": "CIFAR-100, 100 classes (prompts)", "cifar10": "CIFAR-10 (image → image)",
    "clotho": "Clotho v2", "audiocaps": "AudioCaps (200 of 492 train shards)", "macs": "MACS", "wavtext5k": "WavText5K",
    "musiccaps": "MusicCaps (seeded 15% held out)", "songdescriber": "Song Describer (whole songs, cut at 3 min)",
    "fma": "FMA genres (prompts)", "gtzan": "GTZAN, 10 genres", "esc50": "ESC-50, 50 classes",
    "squad_dev": "SQuAD dev", "msmarco_dev": "MS MARCO v1.1 dev subset", "scifact": "BeIR SciFact",
}


def data_rows(sources):
    """data/sources.json -> one row per (modality, source): train / val / test counts, as measured on disk."""
    table = {}
    for r in sources:
        key = (r["modality"], r["source"])
        t = table.setdefault(key, {"train": [], "val": [], "test": []})
        n = r.get("items", r.get("rows"))
        unit = "rows" if r["modality"] == "text" else ("images" if r["modality"] == "image" else "clips")
        if r["modality"] == "text" and r["role"] == "test":
            parts = f"{n:,} queries, {r['documents']:,} documents"
        else:
            parts = f"{n:,} {unit}"
            if r.get("captions"):
                parts += f", {r['captions']:,} captions"
            if r.get("classes"):
                parts += f", {r['classes']} classes"
            if r.get("hours"):
                parts += f", {r['hours']} h"
        t[r["role"]].append(parts)
    return table


def readme_data(sources):
    lines = ["| | Source | Train | Validation | Test (never trained on) |", "|---|---|---|---|---|"]
    for (modality, source), t in data_rows(sources).items():
        lines.append(f"| {modality} | {DATA_NAMES.get(source, source)} | {'; '.join(t['train']) or '–'} | "
                     f"{'; '.join(t['val']) or '–'} | {'; '.join(t['test']) or '–'} |")
    return "\n".join(lines)


def fill_marked(path, mark, body):
    if not os.path.exists(path):
        return
    text = open(path, encoding="utf-8").read()
    text = re.sub(rf"(<!-- {mark} -->\n).*?(\n<!-- /{mark} -->)", lambda m: m.group(1) + body + m.group(2), text,
                  count=1, flags=re.S)
    open(path, "w", encoding="utf-8").write(text)
    print(f"-> {path}")


def embed_data(sources, page):
    """data/sources.json inside <script id="data-sources"> of the project page (its Data table)."""
    if not os.path.exists(page):
        return
    html = open(page, encoding="utf-8").read()
    rows = [{"modality": m, "source": DATA_NAMES.get(s, s), **t} for (m, s), t in data_rows(sources).items()]
    data = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = re.sub(r'(<script id="data-sources" type="application/json">).*?(</script>)',
                  lambda m: m.group(1) + data + m.group(2), html, count=1, flags=re.S)
    open(page, "w", encoding="utf-8").write(html)
    print(f"-> {page} (data table)")


def fill_readme(results, path):
    if not os.path.exists(path):
        return
    text = open(path, encoding="utf-8").read()
    text = re.sub(r"(<!-- RESULTS -->\n).*?(\n<!-- /RESULTS -->)", lambda m: m.group(1) + readme_results(results)
                  + m.group(2), text, count=1, flags=re.S)
    open(path, "w", encoding="utf-8").write(text)
    print(f"-> {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--results", default="docs/assets/results.json")
    parser.add_argument("--out", default="docs/assets/plots")
    parser.add_argument("--page", default="docs/details.html")
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--sources", default="data/sources.json", help="written by scripts/prepare_data.py")
    parser.add_argument("--data_only", action="store_true", help="only the data tables")
    args = parser.parse_args(argv)
    if os.path.exists(args.sources):
        sources = json.load(open(args.sources))
        fill_marked(args.readme, "DATA", readme_data(sources))
        embed_data(sources, args.page)
    if args.data_only:
        return
    os.makedirs(args.out, exist_ok=True)
    plot_training(args.ckpt_dir, args.out)
    if os.path.exists(args.results):
        results = json.load(open(args.results))
        plot_results(results, args.out)
        embed_in_page(results, args.page)
        fill_readme(results, args.readme)


if __name__ == "__main__":
    main()
