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
`bash scripts/benchmark.sh` trains the 6 runs (10k text, 20k image, 20k audio steps by default; it prints the
estimated time first), measures everything and writes the tables here.

Planned: text on SQuAD dev / MS MARCO dev subset / SciFact (Recall@1/5/10/100, MRR@10, nDCG@10) vs BM25, the same
model without pre-training, raw tiny-bert, and all-MiniLM-L6-v2 as a bigger reference; image on Flickr30k test and
COCO Karpathy 5k test, audio on Clotho, AudioCaps and MusicCaps held-out test (Recall@1/5/10 both ways) vs chance,
untrained and no-pre-training; CIFAR-100 test and Tiny-ImageNet validation zero-shot top-1 / top-5; ESC-50 and GTZAN
zero-shot accuracy, mAP and P@10 vs log-mel statistics + cosine (sound → sound, music → music search); CIFAR-10
image → image search, mAP and P@10 vs colour histogram + cosine.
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

On Hugging Face: [`benisalla/tiny-embedder-text`](https://huggingface.co/benisalla/tiny-embedder-text),
[`-image`](https://huggingface.co/benisalla/tiny-embedder-image), [`-audio`](https://huggingface.co/benisalla/tiny-embedder-audio)
(safetensors + model card, written by `python scripts/publish_hf.py`):

```python
from tiny_embedder import TextEmbedder
model = TextEmbedder.from_pretrained("benisalla/tiny-embedder-text")
```

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE tokenizer
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): this repo
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoder reranking
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
