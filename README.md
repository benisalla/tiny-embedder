# Tiny Embedder FROM SCRATCH

Small **text, image and audio embedding models** trained from scratch in PyTorch on one Mac (M5, 16 GB). Every
text tower starts from [tiny-bert](https://github.com/benisalla/tiny-bert); every output is a 256-d L2-normalised
vector. Project page: [`docs/index.html`](docs/index.html).

**Note:** this is a learning project, not a production system.

## Results

<!-- RESULTS -->
_Not measured yet: run `bash scripts/benchmark.sh`._
<!-- /RESULTS -->

## Quick start

```bash
git clone https://github.com/benisalla/tiny-embedder && cd tiny-embedder
uv venv --python 3.13 .venv && uv pip install -e ".[data,bench,test]"
python scripts/prepare_data.py                      # datasets -> data/ (~15 GB of downloads)
python scripts/train.py --modality text             # text | image | audio -> checkpoints/<modality>.pt
python scripts/evaluate_all.py                      # -> docs/assets/results.json
bash scripts/benchmark.sh                           # everything: 6 runs, evaluation, plots
```

Every field of `ModelConfig` / `TrainConfig` (`tiny_embedder/config.py`) is a flag: `--max_iters 2000`,
`--proj_dim 128`, `--bert_init false` (no pre-training), `--bert_ckpt path/to/pretrain.pt`...

## API

```python
from tiny_embedder import TextEmbedder, ImageEmbedder, AudioEmbedder

te = TextEmbedder.load("checkpoints/text.pt")              # device="auto": mps / cuda / cpu
te.encode(["who wrote hamlet?", "Hamlet is a tragedy by Shakespeare."])   # (2, 256) float32

ie = ImageEmbedder.load("checkpoints/image.pt")
ie.encode_images(["dog.jpg", pil_image, uint8_hw3_array])  # (3, 256), same space as:
ie.encode_texts(["a dog runs on the beach"])               # (1, 256)

ae = AudioEmbedder.load("checkpoints/audio.pt")
ae.encode_audio(["rain.wav", waveform], sr=44100)          # paths, or 1-D arrays at `sr` Hz; any length
ae.encode_texts(["rain falls on a metal roof"])
```

All methods return float32, L2-normalised numpy arrays (`a @ b.T` = cosine similarity). Checkpoints are
self-contained (weights, config, tiny-bert config and tokenizer); `tiny_embedder.load_checkpoint(path)` gives the
raw `nn.Module`.

## Project structure

```
tiny_embedder/
  config.py       ModelConfig, TrainConfig
  towers.py       TextTower (tiny-bert), Encoder (tiny-bert EBlocks over patches), ImageTower (tiny ViT)
  audio.py        resampling, mel filterbank, log-mel (plain torch), AudioTower
  model.py        TextModel, ImageTextModel, AudioTextModel
  loss.py         InfoNCE: in-batch + hard negatives, symmetric, duplicate masking
  data.py         token caches (memory-mapped), triplets, image-caption and audio-caption batches
  training.py     training loop, validation measures
  metrics.py      Recall@k, MRR@10, nDCG@10
  bm25.py         BM25 baseline
  api.py          TextEmbedder, ImageEmbedder, AudioEmbedder
  checkpoint.py   save / load
scripts/
  prepare_data.py  train.py  evaluate_all.py  plot_metrics.py  benchmark.sh
tests/
docs/index.html   project page;  docs/assets/  results.json + plots
```

## Tests

```bash
.venv/bin/python -m pytest
```

Shapes, normalisation, loss sanity, padding invariance, save / load, overfitting a tiny batch, resampling and
mel features, metrics, BM25, and two steps of `scripts/train.py` for each modality.

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE tokenizer
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): this repo
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoder reranking
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
