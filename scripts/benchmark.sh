#!/usr/bin/env bash
# The benchmark: each embedder trained alone, with and without tiny-bert pre-training, then everything tested.
#
#   bash scripts/benchmark.sh              # many GPU hours (the estimate is printed first); every job waits for the
#                                          # shared ~/personal/gpu_slot.py slot
#   QUICK=1 bash scripts/benchmark.sh      # CPU only, small towers, 20 steps per run, evaluation on the first 300
#                                          # items of each test set, plots, page, examples, all in /tmp: checks it works
#   TEXT_STEPS=4000 IMAGE_STEPS=8000 bash scripts/benchmark.sh   # fewer steps
#
# The main runs wait for tiny-bert's final checkpoint (pretrain.DONE); each one writes checkpoints/<name>.DONE.
# NO_BERT=1: tiny-bert is not trained yet: text, image, audio only, text tower random (tiny-bert's tokenizer), no wait,
# no *_scratch copies (they would be the same models).
#
#   text, text_scratch      bi-encoder on MS MARCO + NQ + GooAQ + SQuAD, text tower from tiny-bert / random
#   image, image_scratch    CLIP on COCO + Flickr30k + Tiny-ImageNet + CIFAR-100, text tower from tiny-bert / random
#   audio, audio_scratch    CLAP on AudioCaps, Clotho, MACS, WavText5K, MusicCaps, Song Describer, FMA genres
# then evaluate_all.py tests every checkpoint (+ baselines) and plot_metrics.py draws the charts.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SLOT=${SLOT:-"python3 $HOME/personal/gpu_slot.py --"}
if [ "${QUICK:-0}" = "1" ]; then BERT=${BERT:-checkpoints/dev/bert_dev.pt}; else BERT=${BERT:-$HOME/personal/tiny-bert/checkpoints/pretrain.pt}; fi
export PYTHONUNBUFFERED=1

if [ "${QUICK:-0}" = "1" ]; then
    OUT=/tmp/tiny-embedder-quick; CKPT=$OUT/checkpoints; LOGS=$OUT/logs; SITE=$OUT/docs; SLOT=""
    TEXT_STEPS=20; IMAGE_STEPS=20; AUDIO_STEPS=20; EVAL_EVERY=10
    EXTRA="--device cpu --batch_size 16 --eval_iters 2 --enc_layer 2 --enc_embd 64 --enc_head 4 --proj_dim 64"
    EVAL_EXTRA="--device cpu --limit 300"
    mkdir -p "$SITE"; cp docs/details.html "$SITE/details.html"; cp README.md "$OUT/README.md"  # filled like the real ones
else
    EXTRA=""; EVAL_EXTRA=""
    CKPT=checkpoints; LOGS=logs; SITE=docs
    TEXT_STEPS=${TEXT_STEPS:-10000}; IMAGE_STEPS=${IMAGE_STEPS:-20000}; AUDIO_STEPS=${AUDIO_STEPS:-20000}; EVAL_EVERY=500
fi
mkdir -p "$CKPT" "$LOGS" "$SITE/assets"
steps() { echo "--max_iters $1 --lr_decay_iters $1 --eval_interval $EVAL_EVERY --out_dir $CKPT"; }
stage() { echo; echo "== $(date +%H:%M) $*"; }
run() {  # run <name> <modality> <steps> [flags...]: train unless the checkpoint exists, then write <name>.DONE
    local name=$1 modality=$2 n=$3; shift 3
    if [ -f "$CKPT/$name.DONE" ]; then echo "   $name already trained: kept (delete $CKPT/$name.DONE to train again)"; return; fi
    $SLOT $PY scripts/train.py --modality "$modality" --bert_ckpt "$BERT" $(steps "$n") --ckpt_name "$name.pt" $EXTRA "$@" \
        > "$LOGS/$name.log" 2>&1
    touch "$CKPT/$name.DONE"
}

# estimated time: the median ms / step of the last run of each model (its metrics file), else a rough guess
stage "estimated time"
$PY scripts/estimate_time.py --ckpt_dir "$CKPT" --steps "$TEXT_STEPS,$IMAGE_STEPS,$AUDIO_STEPS"

INIT=""; [ "${NO_BERT:-0}" = "1" ] && INIT="--bert_init false"
if [ "${QUICK:-0}" != "1" ] && [ "${NO_BERT:-0}" != "1" ]; then
    stage "waiting for tiny-bert's final checkpoint (${BERT%.pt}.DONE)"
    until [ -f "${BERT%.pt}.DONE" ]; do sleep 60; done
fi

stage "text embedder (tiny-bert init)"
run text text $TEXT_STEPS $INIT

stage "image embedder (CLIP)"
run image image $IMAGE_STEPS $INIT

stage "audio embedder (CLAP)"
while [ -f data/audio/.preparing ]; do sleep 60; done  # data prep still converting the audio (it removes this file)
[ -f data/audio/stats.json ] || $SLOT $PY scripts/prepare_data.py --only audio --workers 4 > "$LOGS/prepare_audio.log" 2>&1
[ -f data/image/cifar10.npy ] || $PY scripts/prepare_data.py --only image_search > "$LOGS/prepare_image_search.log" 2>&1
run audio audio $AUDIO_STEPS $INIT

if [ "${NO_BERT:-0}" != "1" ]; then
    stage "the same three without pre-training (text tower random)"
    run text_scratch text $TEXT_STEPS --bert_init false
    run image_scratch image $IMAGE_STEPS --bert_init false
    run audio_scratch audio $AUDIO_STEPS --bert_init false
fi

stage "test every model on the same data"
$SLOT $PY scripts/evaluate_all.py --ckpt_dir "$CKPT" --bert_ckpt "$BERT" --out "$SITE/assets/results.json" ${MINILM:+--minilm} $EVAL_EXTRA \
    > "$LOGS/evaluate_all.log" 2>&1
$PY scripts/prepare_data.py --summary > "$LOGS/data_summary.log" 2>&1  # real counts of the prepared files
$PY scripts/plot_metrics.py --ckpt_dir "$CKPT" --results "$SITE/assets/results.json" --out "$SITE/assets/plots" --page "$SITE/details.html" --readme "$SITE/../README.md"
if [ "${QUICK:-0}" = "1" ]; then
    stage "website examples from the quick models (CPU, into $SITE)"
    $PY scripts/export_examples.py --ckpt_dir "$CKPT" --docs "$SITE" > "$LOGS/export_examples.log" 2>&1
fi
stage "done"

# publish the finished checkpoints to the family's model store (~/.cache/tiny-models, or $TINY_MODELS),
# where tiny-nn-search and tiny-rag load them; RELEASE=1 also uploads them to this repo's GitHub release
if [ "${QUICK:-0}" != "1" ]; then
    stage "publish the finished checkpoints"
    $PY scripts/publish_models.py --checkpoints "$CKPT" $([ "${RELEASE:-0}" = "1" ] && echo --release)
    stage "website examples: the finished models' top results next to the test data (CPU)"
    $PY scripts/export_examples.py --ckpt_dir "$CKPT"
    $PY scripts/export_showcase.py --ckpt_dir "$CKPT"  # the website (docs/index.html) and the README examples
fi
