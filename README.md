<p align="center">
  <img src="docs/assets/logo.svg" width="128" height="128" alt="tiny-embedder logo">
</p>
<p align="center"><b>tiny-embedder</b> · Text, image and sound embeddings, from scratch</p>

# Tiny Embedder FROM SCRATCH

Small **text, image and audio embedding models** trained from scratch in PyTorch on one Mac (M5, 16 GB). Every
text tower starts from [tiny-bert](https://github.com/benisalla/tiny-bert); every output is a 256-d L2-normalised
vector. Project page: [`docs/index.html`](docs/index.html).

**Note:** this is a learning project, not a production system.

## Results

<!-- RESULTS -->
**Pending full training.** No benchmark numbers yet: the models are built and tested but not trained.
`bash scripts/benchmark.sh` trains the 6 runs, measures everything and writes the tables here.

Planned: text on SQuAD dev / MS MARCO dev subset / SciFact (Recall@1/5/10/100, MRR@10, nDCG@10) vs BM25, the same
model without pre-training, raw tiny-bert, and all-MiniLM-L6-v2 as a bigger reference; image on Flickr30k test and
audio on Clotho test (Recall@1/5/10 both ways) vs chance, untrained and no-pre-training; ESC-50 zero-shot accuracy,
mAP and P@10 vs log-mel statistics + cosine (sound → sound search); CIFAR-10 image → image search, mAP and P@10
vs colour histogram + cosine.
<!-- /RESULTS -->

**Sanity check only** (`python scripts/sanity_check.py`, CPU, ~1 s each): tiny towers overfit one batch of 16 real
pairs from the validation data. This proves the pipeline learns, not that the models are good.

| | before: loss / R@1 (q→d, d→q) | after 150 steps: loss / R@1 | chance R@1 |
|---|---|---|---|
| text (SQuAD val) | 3.637 / 0.12, 0.06 | 0.0000 / 1.00, 1.00 | 0.06 |
| image (Flickr30k val) | 3.696 / 0.12, 0.00 | 0.0003 / 1.00, 1.00 | 0.06 |
| audio (Clotho val) | 3.473 / 0.12, 0.00 | 0.0003 / 1.00, 1.00 | 0.06 |

## Quick start

```bash
git clone https://github.com/benisalla/tiny-embedder && cd tiny-embedder
uv venv --python 3.13 .venv && uv pip install -e ".[data,bench,test]"
python scripts/prepare_data.py                      # datasets -> data/ (~15 GB of downloads)
python scripts/train.py --modality text             # text | image | audio -> checkpoints/<modality>.pt
python scripts/evaluate_all.py                      # -> docs/assets/results.json
bash scripts/benchmark.sh                           # everything: 6 runs, evaluation, plots
QUICK=1 bash scripts/benchmark.sh                   # the same, 20 CPU steps per run, in /tmp
python scripts/sanity_check.py                      # CPU, seconds: each model overfits a small batch
```

`benchmark.sh` waits for tiny-bert's final checkpoint (`pretrain.DONE`), runs every job through
`~/personal/gpu_slot.py` and writes `checkpoints/<name>.DONE` after each run (`text.DONE`, `image.DONE`, `audio.DONE`).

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

## Data

| | Train | Test (never trained on) |
|---|---|---|
| text | MS MARCO triplets with a BM25 hard negative (`sentence-transformers/msmarco-bm25`, `triplet`), 499,605 rows; SQuAD v1.1 train, 85,874 question → paragraph pairs, hard negative = another paragraph of the same article | SQuAD dev (10,570 questions, 2,067 paragraphs); MS MARCO v1.1 dev subset (2,000 queries, 16,213 passages); BeIR SciFact (300 claims, 5,183 abstracts) |
| image | Flickr30k (`nlphuji/flickr30k`), Karpathy split: 29,000 images, 145,000 captions, stored at 108 px, seen at 96 px | Flickr30k test: 1,000 images, 5,000 captions; CIFAR-10 (`uoft-cs/cifar10`): 2,000 test images, 10 classes, image → image |
| audio | Clotho v2 (`CLAPv2/Clotho`): 3,839 clips, 19,021 captions, 16 kHz 64-band log-mel | Clotho test: 1,045 clips, 5,210 captions; ESC-50 (`ashraq/esc50`): 2,000 clips, 50 classes, zero-shot |

MS MARCO triplets whose query or passage is in the dev subset are removed (2,326 rows: v1.1 dev queries are also
in the v2.1 training set). `CLAPv2/Clotho` stores the 5 captions of a clip joined in one string; they are split back
at sentence starts (`prepare_data.split_captions`), giving ~5 per clip.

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
  prepare_data.py  train.py  sanity_check.py  evaluate_all.py  plot_metrics.py  benchmark.sh
tests/
docs/index.html   project page;  docs/assets/  results.json + plots
```

## Tests

```bash
.venv/bin/python -m pytest
```

Shapes, normalisation, loss sanity, padding invariance, save / load, overfitting a tiny batch, resampling and
mel features, metrics, BM25, two steps of `scripts/train.py` for each modality, and `scripts/sanity_check.py`.

## Trained models

`bash scripts/benchmark.sh` ends with `scripts/publish_models.py`: the finished checkpoints (weights only, with a
`manifest.json` of sha256 hashes) go to the family's model store, `~/.cache/tiny-models/tiny-embedder/` (or `$TINY_MODELS`),
where tiny-nn-search and tiny-rag load them. `RELEASE=1 bash scripts/benchmark.sh` (or
`python scripts/publish_models.py --release`) also uploads them to this repo's GitHub release `v0.1.0`.

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE tokenizer
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): this repo
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoder reranking
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
