<p align="center">
  <img src="docs/assets/logo.svg" width="112" height="112" alt="tiny-embedder logo">
</p>
<h1 align="center">tiny-embedder</h1>
<p align="center"><b>Text, pictures and sounds turned into vectors, so that similar things end up close together.</b><br>
Three small models built from scratch in PyTorch and trained on one Mac (M5, 16 GB).</p>

## How it works

1. **Give it something**: a sentence, a picture or a sound.
2. **The model turns it into 256 numbers** (a vector of length 1).
3. **Compare two vectors**: their dot product is the similarity. Higher means closer.

Words and pictures share one space, and so do words and sounds: a caption can find a photo or a recording.

| Model | Understands | Parameters | On held-out data | Hugging Face |
|---|---|---:|---|---|
| text | questions and passages | 9.1M | right passage in the top 10 for 65% of SQuAD questions (BM25: 94%) | [`tiny-embedder-text`](https://huggingface.co/liamsi/tiny-embedder-text) |
| image | photos and captions | 14M | 52% of CIFAR-100 pictures named right, never trained on it (chance: 1%) | [`tiny-embedder-image`](https://huggingface.co/liamsi/tiny-embedder-image) |
| audio | sounds, music and captions | 14M | 33% of ESC-50 sounds named right, never trained on it (chance: 2%) | [`tiny-embedder-audio`](https://huggingface.co/liamsi/tiny-embedder-audio) |

All text and media towers start from **random weights**; only the byte-level BPE tokenizer comes from
[tiny-bert](https://github.com/benisalla/tiny-bert). This is a learning project, not a production system.

### 👉 [See it work: examples you can look at and listen to](https://benisalla.github.io/tiny-embedder/)

Architecture and training details: [details page](https://benisalla.github.io/tiny-embedder/details.html).

## Use it

**Access:** the packages depend on [tiny-bert](https://github.com/benisalla/tiny-bert) and [tiny-nn-search](https://github.com/benisalla/tiny-nn-search), which are public. The trained weights are on Hugging Face and private for now, so downloading them needs access.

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

From Hugging Face (private for now: run `hf auth login` with an account that has access):

```python
from tiny_embedder import TextEmbedder
model = TextEmbedder.from_pretrained("liamsi/tiny-embedder-text")
```

## Examples

Real outputs of the trained models on test data they never saw. Samples were drawn with a fixed random seed, not
picked by hand, so mistakes are shown too. Regenerate with `python scripts/export_showcase.py`.

<!-- EXAMPLES -->
### Pictures

**How close is each photo to each caption?** Cosine similarity, higher is closer. Right answer on top for 5 of 5 photos.

<img src="docs/assets/readme/image_matrix.png" alt="photo against caption similarity" width="900">

**Similar photos.** Left: the query. Then the 5 nearest of 1,000 test photos.

<img src="docs/assets/readme/image_similar.jpg" alt="similar photos" width="900">

**Same test with labels** (CIFAR-10, tiny 32 px pictures). Green = same class, red = another class.

<img src="docs/assets/readme/image_labelled.jpg" alt="similar pictures with their class" width="900">

**Picture → similar pictures, per class (CIFAR-10, never trained on)**

Of the 10 nearest pictures, how many show the same thing. All 2,000 pictures; chance is 10%. Overall: 52.2%.

| Class | Same class in the top 10 |
|---|---|
| truck | 71.3% |
| frog | 62.4% |
| automobile | 61.8% |
| horse | 61.3% |
| ship | 53.5% |
| deer | 46.5% |
| airplane | 46.3% |
| dog | 45.4% |
| cat | 38.0% |
| bird | 35.5% |

**Caption → photo, whole test sets**

How often the right photo is among the first results.

| Test set | Model | Right in top 1 | top 5 | top 10 |
|---|---|---|---|---|
| **Flickr30k (1,000 photos)** | **tiny-embedder** | **10.4%** | **28.3%** | **39.0%** |
| Flickr30k (1,000 photos) | chance | 0.1% | 0.5% | 1.0% |
| **COCO (5,000 photos)** | **tiny-embedder** | **4.7%** | **14.9%** | **23.0%** |
| COCO (5,000 photos) | chance | 0.0% | 0.1% | 0.2% |

### Sounds

Right caption on top for 3 of 5 sounds. Listen to the clips on the website.

<img src="docs/assets/readme/audio_matrix.png" alt="sound against caption similarity" width="900">

**Similar sounds** (ESC-50): the 3 nearest clips of each query.

| Query | 1st | 2nd | 3rd |
|---|---|---|---|
| [chirping birds](docs/assets/showcase/esc50_275.mp3) | ✅ [chirping birds](docs/assets/showcase/esc50_274.mp3) 0.95 | ✅ [chirping birds](docs/assets/showcase/esc50_1972.mp3) 0.89 | ✅ [chirping birds](docs/assets/showcase/esc50_1920.mp3) 0.86 |
| [siren](docs/assets/showcase/esc50_1165.mp3) | ✅ [siren](docs/assets/showcase/esc50_1166.mp3) 0.85 | ✅ [siren](docs/assets/showcase/esc50_1607.mp3) 0.74 | ✅ [siren](docs/assets/showcase/esc50_1613.mp3) 0.72 |
| [train](docs/assets/showcase/esc50_1735.mp3) | ✅ [train](docs/assets/showcase/esc50_1741.mp3) 0.84 | ✅ [train](docs/assets/showcase/esc50_1064.mp3) 0.82 | ✅ [train](docs/assets/showcase/esc50_924.mp3) 0.81 |
| [chainsaw](docs/assets/showcase/esc50_1643.mp3) | ✅ [chainsaw](docs/assets/showcase/esc50_648.mp3) 0.94 | ✅ [chainsaw](docs/assets/showcase/esc50_645.mp3) 0.94 | ❌ [vacuum cleaner](docs/assets/showcase/esc50_220.mp3) 0.91 |
| [washing machine](docs/assets/showcase/esc50_1564.mp3) | ✅ [washing machine](docs/assets/showcase/esc50_1903.mp3) 0.78 | ✅ [washing machine](docs/assets/showcase/esc50_414.mp3) 0.77 | ❌ [vacuum cleaner](docs/assets/showcase/esc50_1673.mp3) 0.77 |

**Everyday sounds, per group (ESC-50, 2,000 clips, never trained on)**

Named correctly = the model picks the right one of 50 classes (chance 2%). Overall: 32.5% named, 59.4% same class in the 10 nearest sounds.

| Group | Named correctly | Same class in the top 10 |
|---|---|---|
| Animals | 36.0% | 53.9% |
| Nature and water | 39.2% | 70.0% |
| Human, not speech | 12.0% | 56.9% |
| Indoor | 34.8% | 54.8% |
| Outdoor and city | 40.2% | 61.3% |

**Music genres (GTZAN, 999 songs, never trained on)**

Chance is 10%. Overall: 43.0% named, 68.9% same genre in the top 10.

| Genre | Named correctly | Same genre in the top 10 |
|---|---|---|
| classical | 94.0% | 96.9% |
| hip hop | 89.0% | 79.5% |
| reggae | 65.0% | 65.7% |
| blues | 56.0% | 57.7% |
| pop | 48.0% | 63.9% |
| country | 33.0% | 62.9% |
| rock | 30.0% | 39.6% |
| jazz | 15.2% | 80.1% |
| disco | 0.0% | 55.2% |
| metal | 0.0% | 88.0% |

### Text

Right passage on top for 5 of 5 questions.

<img src="docs/assets/readme/text_matrix.png" alt="question against passage similarity" width="900">

**Search in 2,067 passages**

| Question | Best passage found | Score | Right one at rank |
|---|---|---|---|
| What is the second level of territorial division in Poland? | ✅ The basic unit of territorial division in Poland is a commune (gmina). A city is also a commune – but with… | 0.59 | 1 |
| What is the name of another algorithm useful for conveniently testing the primality of large numbers?  | ✅ The property of being prime (or not) is called primality. A simple but slow method of verifying the primality… | 0.71 | 1 |
| How many touchdowns did Jonathan Stewart have in 13 games? | ❌ Manning finished the game 13 of 23 for 141 yards with one interception and zero touchdowns. Sanders was his… | 0.54 | 27 |
| What was the rumored reason Edison and Tesla were not awarded the prize? | ✅ On 6 November 1915, a Reuters news agency report from London had the 1915 Nobel Prize in Physics awarded to… | 0.80 | 1 |

**Question → passage, whole test sets**

BM25 (keyword search) is the baseline to beat, and it is still ahead of this small model.

| Test set | Model | Right in top 1 | Right in top 10 | MRR@10 |
|---|---|---|---|---|
| **SQuAD dev** | **tiny-embedder** | **30.9%** | **65.4%** | **41.4%** |
| SQuAD dev | BM25 | 75.4% | 93.7% | 82.1% |
| **MS MARCO dev** | **tiny-embedder** | **14.4%** | **64.8%** | **30.6%** |
| MS MARCO dev | BM25 | 22.6% | 84.0% | 42.2% |
| **SciFact** | **tiny-embedder** | **16.7%** | **34.0%** | **23.5%** |
| SciFact | BM25 | 52.8% | 78.2% | 62.9% |
<!-- /EXAMPLES -->

## All benchmark results

<details>
<summary>Every test set, model and baseline</summary>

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

</details>

## Train it yourself

```bash
git clone https://github.com/benisalla/tiny-embedder && cd tiny-embedder
uv venv --python 3.13 .venv && uv pip install -e ".[data,bench,test]"
python scripts/prepare_data.py                      # datasets -> data/ (~60 GB of downloads, resumable)
python scripts/train.py --modality text --bert_init false   # text | image | audio -> checkpoints/<modality>.pt
python scripts/evaluate_all.py                      # -> docs/assets/results.json
NO_BERT=1 bash scripts/benchmark.sh                 # as published: 3 models from random weights, evaluation, plots
QUICK=1 bash scripts/benchmark.sh                   # the same on the CPU: small towers, 20 steps per run, in /tmp
python scripts/sanity_check.py                      # CPU, seconds: each model overfits a small batch
```

Without `NO_BERT=1`, `benchmark.sh` waits for a pre-trained tiny-bert (`pretrain.DONE`) and trains 6 models. It runs every job through
a local GPU lock script (`SLOT=""` turns it off) and writes `checkpoints/<name>.DONE` after each run (`text.DONE`, `image.DONE`, `audio.DONE`).

Every field of `ModelConfig` / `TrainConfig` (`tiny_embedder/config.py`) is a flag: `--max_iters 2000`,
`--proj_dim 128`, `--bert_init false` (no pre-training), `--bert_ckpt path/to/pretrain.pt`...

**Sanity check only** (`python scripts/sanity_check.py`, CPU, ~1 s each): tiny towers overfit one batch of 16 real
pairs from the validation data. This proves the pipeline learns, not that the models are good.

| | before: loss / R@1 (q→d, d→q) | after 150 steps: loss / R@1 | chance R@1 |
|---|---|---|---|
| text (SQuAD val) | 3.637 / 0.12, 0.06 | 0.0000 / 1.00, 1.00 | 0.06 |
| image (Flickr30k val) | 3.696 / 0.12, 0.00 | 0.0003 / 1.00, 1.00 | 0.06 |
| audio (Clotho val) | 3.473 / 0.12, 0.00 | 0.0003 / 1.00, 1.00 | 0.06 |

## Data

Counts measured on the prepared files (`python scripts/prepare_data.py --summary` -> `data/sources.json`, table
written by `scripts/plot_metrics.py`). The test column is never trained on.

<!-- DATA -->
| | Source | Train | Validation | Test (never trained on) |
|---|---|---|---|---|
| text | MS MARCO triplets, BM25 negative (`sentence-transformers/msmarco-bm25`) | 490,212 rows | 976 rows | – |
| text | SQuAD v1.1 train, negative from the same article | 85,841 rows | 1,000 rows | – |
| text | Natural Questions, BM25 negative | 99,227 rows | 1,000 rows | – |
| text | GooAQ (seeded 300k of 3M), BM25 negative | 298,762 rows | 1,000 rows | – |
| image | Flickr30k (Karpathy split) | 29,000 images, 145,000 captions | 1,014 images, 5,070 captions | 1,000 images, 5,000 captions |
| image | COCO captions (14 of 38 shards; Karpathy 5k test) | 40,743 images, 203,855 captions | 1,000 images, 5,006 captions | 5,000 images, 25,010 captions |
| image | Tiny-ImageNet, 200 classes (prompts) | 100,000 images, 200 classes | – | 10,000 images, 200 classes |
| image | CIFAR-100, 100 classes (prompts) | 50,000 images, 100 classes | – | 10,000 images, 100 classes |
| image | CIFAR-10 (image → image) | – | – | 2,000 images, 10 classes |
| audio | Clotho v2 | 3,839 clips, 19,021 captions, 24.0 h | 1,045 clips, 5,174 captions, 6.5 h | 1,045 clips, 5,210 captions, 6.6 h |
| audio | AudioCaps (200 of 492 train shards) | 19,961 clips, 19,967 captions, 54.9 h | 494 clips, 494 captions, 1.4 h | 957 clips, 957 captions, 2.6 h |
| audio | MACS | 3,537 clips, 3,537 captions, 9.8 h | – | – |
| audio | WavText5K | 4,055 clips, 7,456 captions, 20.8 h | – | – |
| audio | MusicCaps (seeded 15% held out) | 4,549 clips, 9,098 captions, 12.6 h | – | 803 clips, 803 captions, 2.2 h |
| audio | Song Describer (whole songs, cut at 3 min) | 547 clips, 746 captions, 18.0 h | – | – |
| audio | FMA genres (prompts) | 7,994 clips, 8 classes, 66.6 h | – | – |
| audio | GTZAN, 10 genres | – | – | 999 clips, 10 classes, 8.3 h |
| audio | ESC-50, 50 classes | – | – | 2,000 clips, 50 classes, 2.8 h |
| text | MS MARCO v1.1 dev subset | – | – | 2,000 queries, 16,213 documents |
| text | BeIR SciFact | – | – | 300 queries, 5,183 documents |
| text | SQuAD dev | – | – | 10,570 queries, 2,067 documents |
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
  export_showcase.py  estimate_time.py  benchmark.sh
tests/
docs/index.html   website; details.html: architecture and full benchmark; assets/: results, examples
```

## Tests

```bash
.venv/bin/python -m pytest
```

Shapes, normalisation, loss sanity, padding invariance, save / load, overfitting a tiny batch, resampling and
mel features, metrics, BM25, two steps of `scripts/train.py` for each modality, and `scripts/sanity_check.py`; the
mixture sampler (weights kept, test sets never sampled), prompt templates, the leak filter and every data loader of
`scripts/prepare_data.py` on tiny synthetic samples (no download).

## Publishing the models

`bash scripts/benchmark.sh` ends with `scripts/publish_models.py`: the finished checkpoints (weights only, with a
`manifest.json` of sha256 hashes) go to the family's model store, `~/.cache/tiny-models/tiny-embedder/` (or `$TINY_MODELS`),
where tiny-nn-search and tiny-rag load them. `RELEASE=1 bash scripts/benchmark.sh` (or
`python scripts/publish_models.py --release`) also uploads them to this repo's GitHub release `v0.1.0`.

`python scripts/publish_hf.py` writes the Hugging Face repos (safetensors + model card).

## Credits for the example data

The photos, sounds and texts shown on the website and in this README are small samples of public research datasets.
They belong to their authors and keep their original terms, several of which allow non-commercial or research use only.
They are not covered by this repository. If one is yours and you want it removed, open an issue.

| Dataset | Used here for |
|---|---|
| [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) (photos from Flickr; research use) | photos and captions |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009) | small labelled pictures |
| [Clotho](https://zenodo.org/records/4783391) (sounds from Freesound under their uploaders' Creative Commons licences) | sounds and captions |
| [ESC-50](https://github.com/karolpiczak/ESC-50) (K. J. Piczak, CC BY-NC) | everyday sounds |
| [MusicCaps](https://huggingface.co/datasets/google/MusicCaps) (captions only) and GTZAN (genre names only) | text about music |
| [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0) | questions and passages |
| [MS MARCO](https://microsoft.github.io/msmarco/) (non-commercial research) | questions and passages |

## Family

- [tiny-bert](https://github.com/benisalla/tiny-bert): the encoder and the byte-level BPE tokenizer
- [tiny-embedder](https://github.com/benisalla/tiny-embedder): this repo
- [tiny-reranker](https://github.com/benisalla/tiny-reranker): cross-encoder reranking
- [tiny-nn-search](https://github.com/benisalla/tiny-nn-search): vector and BM25 search
- [tiny-rag](https://github.com/benisalla/tiny-rag): all of them + Qwen2.5-0.5B-Instruct
