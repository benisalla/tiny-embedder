"""
Publish the finished models to the Hugging Face Hub, one repo per model, with a model card.

    hf auth login                                   # once (a token with write access)
    python scripts/publish_hf.py                    # every finished model -> liamsi/<repo>-<modality> (private)
    python scripts/publish_hf.py --names text --dry_run   # only write the folders in hf/ and print the card
    python scripts/publish_hf.py --public           # public repos (default: private)

A model is finished when checkpoints/<name>.DONE exists. Each repo gets model.safetensors, config.json,
tokenizer.json, README.md (the card: model, usage, data, results from docs/assets/results.json) and the logo.
"""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO = os.path.basename(ROOT)
sys.path.insert(0, ROOT)

if REPO == "tiny-embedder":
    from tiny_embedder.hub import save_pretrained
    KIND, CLASSES = "embedder", {"text": "TextEmbedder", "image": "ImageEmbedder", "audio": "AudioEmbedder"}
    PIPELINE = {"text": "sentence-similarity", "image": "zero-shot-image-classification",
                "audio": "feature-extraction"}
    WHAT = {"text": "Text embedding model (bi-encoder): questions and passages in one vector space.",
            "image": "CLIP-style image and text embedding model: photos and captions in one vector space.",
            "audio": "CLAP-style audio and text embedding model: sounds, music and captions in one vector space."}
    TAGS = {"text": ["sentence-embeddings", "dense-retrieval", "bi-encoder"],
            "image": ["clip", "image-retrieval", "vision-transformer"],
            "audio": ["clap", "audio-retrieval", "music"]}
else:
    from tiny_reranker.hub import save_pretrained
    KIND, CLASSES = "reranker", {"text": "TextReranker", "image": "ImageReranker", "audio": "AudioReranker"}
    PIPELINE = {"text": "text-ranking", "image": "text-ranking", "audio": "text-ranking"}
    WHAT = {"text": "Cross-encoder reranker: reads a question and a passage together and scores how well they match.",
            "image": "Image cross-encoder reranker: reads a caption and an image together and scores the match.",
            "audio": "Audio cross-encoder reranker: reads a caption and a sound together and scores the match."}
    TAGS = {"text": ["cross-encoder", "reranker", "passage-ranking"],
            "image": ["cross-encoder", "reranker", "image-retrieval"],
            "audio": ["cross-encoder", "reranker", "audio-retrieval", "music"]}

DATASETS = {
    "text": ["microsoft/ms_marco", "sentence-transformers/msmarco-bm25", "sentence-transformers/natural-questions",
             "sentence-transformers/gooaq", "rajpurkar/squad"],
    "image": ["nlphuji/flickr30k", "Multimodal-Fatima/COCO_captions_train", "zh-plus/tiny-imagenet", "uoft-cs/cifar100"],
    "audio": ["CLAPv2/AudioCaps", "CLAPv2/Clotho", "CLAPv2/MACS", "CLAPv2/WavText5K", "CLAPv2/MusicCaps",
              "renumics/song-describer-dataset", "rpmon/fma-genre-classification"],
}
FAMILY = [("tiny-bert", "encoder + byte-level BPE tokenizer"), ("tiny-embedder", "text, image and audio embedders"),
          ("tiny-reranker", "text, image and audio rerankers"), ("tiny-nn-search", "vector and keyword search"),
          ("tiny-rag", "retrieval-augmented generation over text, images and audio"),
          ("tiny-llm", "the LLM, from scratch")]


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:,.0f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def results_tables(results, modality, name):
    """Every benchmark of `modality` in results.json that has a "models" table: rows = models, columns = numbers."""
    out = []
    for bench, r in (results.get(modality) or {}).items():
        if not isinstance(r, dict) or not isinstance(r.get("models"), dict):
            continue
        rows = {m: {k: v for k, v in (d or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                for m, d in r["models"].items()}
        rows = {m: d for m, d in rows.items() if d}
        if name not in rows:
            continue
        cols = [c for c in dict.fromkeys(k for d in rows.values() for k in d)][:8]
        size = ", ".join(f"{fmt(v)} {k.removeprefix('n_')}" for k, v in r.items() if k.startswith("n_"))
        lines = [f"**{bench}**" + (f" ({size})" if size else ""), "",
                 "| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for m, d in sorted(rows.items(), key=lambda kv: kv[0] != name):
            label = f"**{REPO}-{name} (this model)**" if m == name else m
            lines.append(f"| {label} | " + " | ".join(fmt(d[c]) if c in d else "" for c in cols) + " |")
        out.append("\n".join(lines))
    return out


def reranker_benchmarks(results, modality, name):
    """Rerankers store first_stage -> reranked: (benchmark label, [(row label, numbers)], [(before, after)])."""
    names = results.get("names", {})
    if modality == "text":
        benches = results.get("text") or {}
    else:
        benches = {k: v for k, v in (results.get("media") or {}).items() if k.split("/")[0] == modality}
    for key, r in benches.items():
        rows, pairs = [], []
        for stage, base in r["first_stage"].items():
            nested = r["reranked"].get(stage)  # text: one block per first stage; media: one block in total
            reranked = nested if modality == "text" else r["reranked"]
            rows.append((f"{names.get(stage, stage)} alone", base))
            for m, v in (reranked or {}).items():
                label = names.get(m, m)
                rows.append((f"+ **{REPO}-{name} (this model)**" if m == name else f"+ {label}", v))
                if m == name:
                    pairs.append((base, v))
        yield f"{r.get('label', key)} ({key})", rows, pairs


def reranker_results(results, modality, name):
    """-> (markdown tables, a warning for the top of the card when the numbers show no gain over the first stage)."""
    metric = "mrr@10" if modality == "text" else "recall@1"
    cols = ["mrr@10", "ndcg@10", "recall@1", "recall@5"] if modality == "text" else ["recall@1", "recall@5", "recall@10"]
    tables, changes = [], []
    for title, rows, pairs in reranker_benchmarks(results, modality, name):
        lines = [f"**{title}**", "", "| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        lines += [f"| {label} | " + " | ".join(fmt(float(v[c])) for c in cols) + " |" for label, v in rows]
        tables.append("\n".join(lines))
        changes += [after[metric] - before[metric] for before, after in pairs]
    if not changes or max(changes) > 0.005:
        return tables, ""
    if min(changes) < -0.02:
        return tables, ("> **Warning: this model does not work as a reranker.** On every benchmark below it ranks worse "
                        "than the first stage it reranks. Use the first stage alone.")
    return tables, (f"> **Warning: this reranker adds nothing measurable.** It ranks about the same as "
                    f"tiny-embedder-{modality} alone (see the results below).")


def data_table(sources, modality):
    rows = [s for s in sources if s.get("modality") == modality and s.get("role") == "train"]
    if not rows:
        return ""
    if modality == "text":
        lines = ["| source | (question, passage) pairs |", "|---|---|"]
        lines += [f"| {s['source']} | {fmt(s.get('rows') or s.get('items') or '')} |" for s in rows]
    else:
        unit = "images" if modality == "image" else "clips"
        lines = [f"| source | {unit} | captions |", "|---|---|---|"]
        lines += [f"| { {'image': 'flickr30k', 'audio': 'clotho'}.get(modality, s['source']) if s['source'] == 'train' else s['source']} | {fmt(s.get('items') or s.get('rows') or '')} | {fmt(s.get('captions') or '')} |"
                  for s in rows]
        hours = sum(s.get("hours") or 0 for s in rows)
        if hours:
            lines.append(f"\n{hours:,.0f} hours of audio in total.")
    return "\n".join(lines)


def usage(modality, repo_id):
    cls, pkg = CLASSES[modality], REPO.replace("-", "_")
    load = f'from {pkg} import {cls}\n\nmodel = {cls}.from_pretrained("{repo_id}")  # device: auto, cpu, cuda or mps\n'
    if KIND == "embedder":
        body = {"text": 'Q = model.encode(["what is the capital of France?"])\n'
                        'D = model.encode(["Paris is the capital of France.", "Berlin is in Germany."])\n'
                        'print(Q @ D.T)  # cosine similarities (vectors are L2-normalized)',
                "image": 'I = model.encode_images(["cat.jpg", "dog.jpg"])\nT = model.encode_texts(["a photo of a cat"])\n'
                         'print(T @ I.T)\n# image -> image search: model.encode_images([...]) @ I.T',
                "audio": 'A = model.encode_audio(["rain.wav", "song.mp3"])  # any length, any sample rate\n'
                         'T = model.encode_texts(["heavy rain on a roof"])\nprint(T @ A.T)\n'
                         '# sound -> sound search: model.encode_audio([...]) @ A.T'}[modality]
    else:
        body = {"text": 'hits = model.rerank("what is the capital of France?",\n'
                        '                    ["Berlin is in Germany.", "Paris is the capital of France."], top_k=1)\n'
                        'print(hits)  # [(index, score)], best first',
                "image": 'print(model.rerank("a dog running on the beach", ["a.jpg", "b.jpg", "c.jpg"]))',
                "audio": 'print(model.rerank("a dog barking", ["a.wav", "b.wav", "c.wav"]))'}[modality]
    return (f"```bash\npip install git+https://github.com/benisalla/{REPO}\n```\n\n```python\n{load}{body}\n```")


def model_card(name, config, repo_id, results, sources, license_):
    m, b = config["model_args"], config["bert_args"]
    modality = config["modality"]
    params = config.get("params")
    arch = [("Modality", modality), ("Parameters", f"{params / 1e6:.1f}M" if params else ""),
            ("Text encoder", f"{b.get('n_layer')} layers x {b.get('n_embd')}, {b.get('n_head')} heads "
                             "(RMSNorm, RoPE, SwiGLU, no biases)"),
            ("Tokenizer", f"byte-level BPE, {b.get('vocab_size'):,} tokens (tiny-bert)"),
            ("Init", config.get("init", "")), ("Training steps", fmt(config.get("training_steps") or ""))]
    if modality == "image" and "enc_layer" in m:
        arch.append(("Image encoder", f"ViT, {m['enc_layer']} layers x {m['enc_embd']}, {m['image_size']} px images, "
                                      f"{m['patch_size']} px patches"))
    if modality == "audio" and "enc_layer" in m:
        arch.append(("Audio encoder", f"{m['enc_layer']} layers x {m['enc_embd']} on {m['n_mels']}-band log-mel "
                                      f"patches, {m['sample_rate'] // 1000} kHz, {m['clip_frames'] * m['hop_length'] / m['sample_rate']:.0f} s windows"))
    if "proj_dim" in m and KIND == "embedder":
        arch.append(("Vector size", fmt(m["proj_dim"])))
    if "max_len" in m:
        arch.append(("Max length", f"{m['max_len']} tokens"))
    yaml = ["---", f"license: {license_}", f"library_name: {REPO}", f"pipeline_tag: {PIPELINE[modality]}",
            "language: [en]", "tags:", *[f"- {t}" for t in [REPO, "from-scratch", "pytorch", "tiny", *TAGS[modality]]],
            "datasets:", *[f"- {d}" for d in DATASETS[modality]], "---"]
    if KIND == "reranker":
        res, warning = reranker_results(results, modality, name)
    else:
        res, warning = results_tables(results, modality, name), ""
    family = "\n".join(f"| [{r}](https://github.com/benisalla/{r}) | {d} |" for r, d in FAMILY)
    return "\n".join(yaml) + f"""

<p align="center"><img src="logo.svg" width="112" alt="{REPO} logo"></p>

# {repo_id.split('/')[-1]}

{WHAT[modality]} Small (~{f'{params / 1e6:.0f}M' if params else '?'} parameters), written and trained from scratch in
PyTorch, part of the [tiny-* family](https://github.com/benisalla/{REPO}). A learning project, not a production model.

{warning}

## Usage

{usage(modality, repo_id)}

## Model

| | |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in arch if v not in ("", None)) + f"""

## Training data

{data_table(sources, modality) or "See the repo's README."}

## Results

{chr(10).join(chr(10) + t + chr(10) for t in res) if res else "See the repo's website (docs/index.html)."}

## Family

| Repo | |
|---|---|
{family}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", default=os.path.join(ROOT, "checkpoints"))
    p.add_argument("--names", default="text,image,audio")
    p.add_argument("--owner", default="liamsi", help="Hugging Face account")
    p.add_argument("--public", action="store_true", help="public repos (default: private)")
    p.add_argument("--license", default="mit")
    p.add_argument("--out", default=os.path.join(ROOT, "hf"), help="the folders that are uploaded")
    p.add_argument("--dry_run", action="store_true", help="write the folders, upload nothing")
    p.add_argument("--force", action="store_true", help="also checkpoints without a .DONE marker")
    p.add_argument("--results", default=os.path.join(ROOT, "docs/assets/results.json"))
    args = p.parse_args()

    results = json.load(open(args.results)) if os.path.exists(args.results) else {}
    sources_path = next((q for q in (os.path.join(ROOT, "data/sources.json"),) if os.path.exists(q)), None)
    sources = json.load(open(sources_path)) if sources_path else []
    sources = sources if isinstance(sources, list) else sources.get("sources", [])
    api = None
    for name in [n for n in args.names.split(",") if n]:
        ckpt = os.path.join(args.checkpoints, f"{name}.pt")
        done = os.path.join(args.checkpoints, f"{name}.DONE")
        if not os.path.exists(ckpt) or not (os.path.exists(done) or args.force):
            print(f"  {name}: not finished (no {done}): skipped")
            continue
        import torch
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        params = sum(v.numel() for k, v in ck["model"].items() if not k.endswith("lm_head.weight"))
        init = ck.get("init") or ("tiny-bert" if ck["model_args"].get("bert_init", True) else "scratch")
        init = {"bert": "tiny-bert (pre-trained)", "tiny-bert": "tiny-bert (pre-trained)",
                "scratch": "random weights (tiny-bert's tokenizer)",
                "embedder": "tiny-embedder's trained model (frozen tower + base score, learned correction)"}.get(init, init)
        repo_id = f"{args.owner}/{REPO}-{name}"
        folder = os.path.join(args.out, f"{REPO}-{name}")
        shutil.rmtree(folder, ignore_errors=True)
        config = save_pretrained(ckpt, folder, extra={"params": params, "init": init, "repo": repo_id})
        with open(os.path.join(folder, "README.md"), "w") as f:
            f.write(model_card(name, config, repo_id, results, sources, args.license))
        logo = os.path.join(ROOT, "docs/assets/logo.svg")
        if os.path.exists(logo):
            shutil.copy2(logo, os.path.join(folder, "logo.svg"))
        print(f"  {name}: {folder} ({params / 1e6:.1f}M params)")
        if args.dry_run:
            continue
        from huggingface_hub import HfApi
        api = api or HfApi()
        api.create_repo(repo_id, private=not args.public, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=folder, commit_message=f"{REPO}-{name}: weights and model card")
        print(f"  -> https://huggingface.co/{repo_id} ({'public' if args.public else 'private'})")


if __name__ == "__main__":
    main()
