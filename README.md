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
**Text: SQuAD dev (question -> paragraph)**, 10,570 queries, 2,067 documents

| Model | R@1 | R@5 | R@10 | R@100 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder text (random init)** | 30.9 | 55.5 | 65.4 | 89.3 | 41.4 | 47.1 |
| BM25 | 75.4 | 90.9 | 93.7 | 98.7 | 82.1 | 85.0 |

**Text: MS MARCO dev subset**, 2,000 queries, 16,213 documents

| Model | R@1 | R@5 | R@10 | R@100 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder text (random init)** | 14.4 | 49.1 | 64.8 | 90.1 | 30.6 | 38.3 |
| BM25 | 22.6 | 65.2 | 84.0 | 95.7 | 42.2 | 51.7 |

**Text: SciFact (out of domain)**, 300 queries, 5,183 documents

| Model | R@1 | R@5 | R@10 | R@100 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder text (random init)** | 16.7 | 29.6 | 34.0 | 56.6 | 23.5 | 25.3 |
| BM25 | 52.8 | 70.9 | 78.2 | 88.6 | 62.9 | 66.1 |

**Image: Flickr30k test**, 1,000 images, 5,000 captions

| Model | T→I R@1 | T→I R@5 | T→I R@10 | I→T R@1 | I→T R@5 | I→T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder image (random init)** | 10.4 | 28.3 | 39.0 | 15.2 | 33.3 | 44.1 |
| untrained (random weights) | 0.1 | 0.6 | 1.0 | 0.2 | 0.5 | 1.1 |
| chance | 0.1 | 0.5 | 1.0 | 0.1 | 0.5 | 1.0 |

**Image: COCO test (Karpathy 5k)**, 5,000 images, 25,010 captions

| Model | T→I R@1 | T→I R@5 | T→I R@10 | I→T R@1 | I→T R@5 | I→T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder image (random init)** | 4.7 | 14.9 | 23.0 | 6.3 | 18.7 | 27.7 |
| untrained (random weights) | 0.0 | 0.1 | 0.2 | 0.0 | 0.0 | 0.1 |
| chance | 0.0 | 0.1 | 0.2 | 0.0 | 0.1 | 0.2 |

**Image: CIFAR-100 test**, 10,000 images, 100 classes, zero-shot (mean of 8 text prompts per class, held-out images)

| Model | top-1 | top-5 |
|---|---:|---:|
| **tiny-embedder image (random init)** | 52.2 | 83.7 |
| untrained (random weights) | 0.9 | 4.7 |
| chance | 1.0 | 5.0 |

**Image: Tiny-ImageNet validation**, 10,000 images, 200 classes, zero-shot (mean of 8 text prompts per class, held-out images)

| Model | top-1 | top-5 |
|---|---:|---:|
| **tiny-embedder image (random init)** | 34.0 | 63.7 |
| untrained (random weights) | 0.4 | 2.5 |
| chance | 0.5 | 2.5 |

**Image → image: CIFAR-10**, 2,000 images, 10 classes, never trained on (right = same class)

| Model | mAP | P@10 |
|---|---:|---:|
| **tiny-embedder image (random init)** | 35.2 | 52.2 |
| colour histogram + cosine | 15.2 | 22.6 |
| untrained (random weights) | 14.0 | 18.5 |
| chance | 10.0 | 10.0 |

**Audio: Clotho test**, 1,045 clips, 5,210 captions

| Model | T→A R@1 | T→A R@5 | T→A R@10 | A→T R@1 | A→T R@5 | A→T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder audio (random init)** | 5.1 | 18.8 | 28.8 | 6.9 | 20.2 | 28.7 |
| untrained (random weights) | 0.1 | 0.6 | 0.9 | 0.1 | 0.4 | 0.9 |
| chance | 0.1 | 0.5 | 1.0 | 0.1 | 0.5 | 1.0 |

**Audio: AudioCaps test**, 957 clips, 957 captions

| Model | T→A R@1 | T→A R@5 | T→A R@10 | A→T R@1 | A→T R@5 | A→T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder audio (random init)** | 11.5 | 35.0 | 48.8 | 10.8 | 33.3 | 48.4 |
| untrained (random weights) | 0.2 | 0.6 | 1.0 | 0.3 | 0.7 | 1.8 |
| chance | 0.1 | 0.5 | 1.0 | 0.1 | 0.5 | 1.0 |

**Audio: MusicCaps held-out 15% (music)**, 803 clips, 803 captions

| Model | T→A R@1 | T→A R@5 | T→A R@10 | A→T R@1 | A→T R@5 | A→T R@10 |
|---|---:|---:|---:|---:|---:|---:|
| **tiny-embedder audio (random init)** | 4.4 | 18.9 | 29.6 | 6.1 | 18.9 | 30.1 |
| untrained (random weights) | 0.1 | 0.5 | 1.2 | 0.0 | 0.6 | 1.4 |
| chance | 0.1 | 0.6 | 1.2 | 0.1 | 0.6 | 1.2 |

**Audio: 2,000 clips, 50 classes, never trained on: ESC-50 (prompt "the sound of <class>") and sound → sound search** (right = same class)

| Model | zero-shot acc | mAP | P@10 |
|---|---:|---:|---:|
| **tiny-embedder audio (random init)** | 32.5 | 42.4 | 59.4 |
| log-mel statistics + cosine | – | 13.2 | 23.5 |
| untrained (random weights) | 2.1 | 7.3 | 11.6 |
| chance | 2.0 | 2.0 | 2.0 |

**Audio: 999 clips, 10 classes, never trained on: GTZAN genres (mean of 8 music prompts) and music → music search** (right = same class)

| Model | zero-shot acc | mAP | P@10 |
|---|---:|---:|---:|
| **tiny-embedder audio (random init)** | 43.0 | 48.5 | 68.9 |
| log-mel statistics + cosine | – | 26.6 | 43.0 |
| untrained (random weights) | 4.3 | 19.5 | 27.6 |
| chance | 10.0 | 9.9 | 9.9 |

All numbers in %. R@k = Recall@k (text: share of the relevant documents in the top k; image / audio: a right item in the top k).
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
python scripts/prepare_data.py                      # datasets -> data/ (~60 GB of downloads, resumable)
python scripts/train.py --modality text             # text | image | audio -> checkpoints/<modality>.pt
python scripts/evaluate_all.py                      # -> docs/assets/results.json
bash scripts/benchmark.sh                           # everything: 6 runs, evaluation, plots
QUICK=1 bash scripts/benchmark.sh                   # the same on the CPU: small towers, 20 steps per run, in /tmp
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

Counts measured on the prepared files (`python scripts/prepare_data.py --summary` -> `data/sources.json`, table
written by `scripts/plot_metrics.py`). The test column is never trained on.

<!-- DATA -->
<!-- /DATA -->

Each training batch mixes the sources by weight (`TrainConfig.text_mix / image_mix / audio_mix`; a source missing on
disk is dropped, the rest renormalised): text MS MARCO 40%, NQ 20%, GooAQ 20%, SQuAD 20%; images COCO 35%,
Flickr30k 25%, Tiny-ImageNet 25%, CIFAR-100 15%; audio AudioCaps 35%, Clotho 15%, MACS 7.5%, WavText5K 7.5%,
MusicCaps 20%, Song Describer 5%, FMA genres 10%. Class sets have no captions: each step draws one of 8 prompts
(`tiny_embedder.data.PROMPTS`: "a photo of a {}.", "a {} in the wild.", ... / "a {} song.", "{} music.", ...). Long
recordings (songs, FMA) give a random 10 s window per step; the test code averages the windows of the whole clip.

Leaks: a text training row whose query or passage is in a test set, or anywhere in MS MARCO v1.1 validation (which
tiny-reranker tests on), is removed; NQ and GooAQ hard negatives are BM25's best wrong answer (tiny-nn-search's BM25).
COCO train never holds a Karpathy-test image; an AudioCaps training clip with the same audio as an AudioCaps or
MusicCaps test clip is dropped (`CLAPv2/AudioCaps` keeps no YouTube ids: one row per caption, grouped by audio hash). `CLAPv2/Clotho` stores the 5 captions of a clip joined in one string; they are
split back at sentence starts (`prepare_data.split_captions`), giving ~5 per clip.

## Project structure

```
tiny_embedder/
  config.py       ModelConfig, TrainConfig
  towers.py       TextTower (tiny-bert), Encoder (tiny-bert EBlocks over patches), ImageTower (tiny ViT)
  audio.py        resampling, mel filterbank, log-mel (plain torch), AudioTower
  model.py        TextModel, ImageTextModel, AudioTextModel
  loss.py         InfoNCE: in-batch + hard negatives, symmetric, duplicate masking
  data.py         token caches (memory-mapped), triplets, image-caption and audio-caption batches, class prompts,
                  the training mixture (MixtureSampler, MediaMixture) and the held-out sets
  training.py     training loop, validation measures
  metrics.py      Recall@k, MRR@10, nDCG@10
  bm25.py         BM25 baseline
  api.py          TextEmbedder, ImageEmbedder, AudioEmbedder
  checkpoint.py   save / load
scripts/
  prepare_data.py  train.py  sanity_check.py  evaluate_all.py  plot_metrics.py  export_examples.py
  estimate_time.py  benchmark.sh
tests/
docs/index.html   project page;  docs/assets/  results.json + plots
```

## Tests

```bash
.venv/bin/python -m pytest
```

Shapes, normalisation, loss sanity, padding invariance, save / load, overfitting a tiny batch, resampling and
mel features, metrics, BM25, two steps of `scripts/train.py` for each modality, and `scripts/sanity_check.py`; the
mixture sampler (weights kept, test sets never sampled), prompt templates, the leak filter and every data loader of
`scripts/prepare_data.py` on tiny synthetic samples (no download).

## Trained models

`bash scripts/benchmark.sh` ends with `scripts/publish_models.py`: the finished checkpoints (weights only, with a
`manifest.json` of sha256 hashes) go to the family's model store, `~/.cache/tiny-models/tiny-embedder/` (or `$TINY_MODELS`),
where tiny-nn-search and tiny-rag load them. `RELEASE=1 bash scripts/benchmark.sh` (or
`python scripts/publish_models.py --release`) also uploads them to this repo's GitHub release `v0.1.0`.

On Hugging Face: [`liamsi/tiny-embedder-text`](https://huggingface.co/liamsi/tiny-embedder-text),
[`-image`](https://huggingface.co/liamsi/tiny-embedder-image), [`-audio`](https://huggingface.co/liamsi/tiny-embedder-audio)
(safetensors + model card, written by `python scripts/publish_hf.py`):

```python
from tiny_embedder import TextEmbedder
model = TextEmbedder.from_pretrained("liamsi/tiny-embedder-text")
```

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE tokenizer
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): this repo
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoder reranking
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
