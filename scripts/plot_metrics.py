"""
Graphs from the training metrics (checkpoints/*.metrics.jsonl) and the benchmark (docs/assets/results.json).

    python scripts/plot_metrics.py                  # -> docs/assets/plots/*.png

    training.png   loss and validation score of every run, with vs without tiny-bert pre-training
    text.png       Recall@10 / nDCG@10 on SQuAD dev, MS MARCO dev, SciFact for every model and baseline
    image.png      Flickr30k test Recall@1/5/10, both directions
    audio.png      Clotho test Recall@1/5/10, both directions, and ESC-50 zero-shot accuracy / mAP
and copies results.json into docs/index.html (the page reads it from there, no server needed).
"""
import argparse
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
        for name, color, lab in ((m, BLUE, "tiny-bert init"), (f"{m}_scratch", ORANGE, "no pre-training")):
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
    for part, key in (("image", "flickr30k_test"), ("audio", "clotho_test")):
        if part not in results or key not in results[part]:
            continue
        models = results[part][key]["models"]
        extra_key = {"image": "cifar10", "audio": "esc50"}[part]
        extra = extra_key in results[part]
        fig, axes = plt.subplots(1, 3 if extra else 2, figsize=(15 if extra else 10, 4.2))
        bars(axes[0], models, ["text->R@1", "text->R@5", "text->R@10"], f"{key}: text -> {part}", order)
        bars(axes[1], models, ["->text R@1", "->text R@5", "->text R@10"], f"{key}: {part} -> text", order)
        if extra and part == "audio":
            bars(axes[2], results[part]["esc50"]["models"], ["zero_shot_acc", "mAP", "P@10"],
                 "ESC-50: zero-shot, sound -> sound", order + ["mel_stats"])
        elif extra:
            bars(axes[2], results[part]["cifar10"]["models"], ["mAP", "P@10"], "CIFAR-10: image -> image",
                 order + ["colour_hist"])
            axes[2].legend(fontsize=8)
        axes[0].legend(fontsize=8)
        save(fig, out, f"{part}.png")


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
    I = results.get("image", {}).get("flickr30k_test")
    if I and "n_items" in I:
        out.append(f"**Image: Flickr30k test**, {I['n_items']:,} images, {I['n_captions']:,} captions")
        out.append(md_table(I["models"], ["image", "image_scratch", "untrained", "chance"], cm,
                            {c: c.replace("text->", "T→I ").replace("->text ", "I→T ") for c in cm}))
    if "cifar10" in results.get("image", {}):
        out.append("**Image → image: CIFAR-10**, 2,000 images, 10 classes, never trained on (right = same class)")
        out.append(md_table(results["image"]["cifar10"]["models"],
                            ["image", "image_scratch", "colour_hist", "untrained", "chance"], ["mAP", "P@10"], {}))
    A = results.get("audio", {})
    if "n_items" in A.get("clotho_test", {}):
        C = A["clotho_test"]
        out.append(f"**Audio: Clotho test**, {C['n_items']:,} clips, {C['n_captions']:,} captions")
        out.append(md_table(C["models"], ["audio", "audio_scratch", "untrained", "chance"], cm,
                            {c: c.replace("text->", "T→A ").replace("->text ", "A→T ") for c in cm}))
    if "esc50" in A:
        out.append("**Audio: ESC-50**, 2,000 clips, 50 classes, never trained on: zero-shot (prompt \"the sound of <class>\") "
                   "and sound → sound search (right = same class)")
        out.append(md_table(A["esc50"]["models"], ["audio", "audio_scratch", "mel_stats", "untrained", "chance"],
                            ["zero_shot_acc", "mAP", "P@10"], {"zero_shot_acc": "zero-shot acc"}))
    return "\n\n".join(out) + "\n\nAll numbers in %. R@k = Recall@k (text: share of the relevant documents in " \
        "the top k; image / audio: a right item in the top k)."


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
    parser.add_argument("--page", default="docs/index.html")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    plot_training(args.ckpt_dir, args.out)
    if os.path.exists(args.results):
        results = json.load(open(args.results))
        plot_results(results, args.out)
        embed_in_page(results, args.page)
        fill_readme(results, args.readme)


if __name__ == "__main__":
    main()
