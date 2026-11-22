import os
from dataclasses import asdict, dataclass, fields

TINY_BERT = os.path.expanduser("~/personal/tiny-bert")
BERT_CKPT = os.path.join(TINY_BERT, "checkpoints", "pretrain.pt")
BERT_TOKENIZER = os.path.join(TINY_BERT, "data", "pretrain", "tokenizer.json")


@dataclass
class ModelConfig:
    """
    Architecture of one embedder (everything needed to rebuild it from a checkpoint, with the tiny-bert config
    stored next to it).

        text    TinyBERT -> mean pool -> proj -> L2 norm                             (bi-encoder)
        image   ViT (patches + tiny-bert EBlocks) -> pool -> proj -> L2 norm   +  the text tower  (CLIP)
        audio   log-mel -> patches + tiny-bert EBlocks -> pool -> proj -> L2 norm  +  the text tower  (CLAP)
    """

    modality: str = "text"  # "text", "image" or "audio"

    # ---- text tower (tiny-bert) ----
    bert_ckpt: str = BERT_CKPT  # tokenizer + architecture (+ weights) of the text tower
    bert_init: bool = True  # False: the same text tower with random weights (no pre-training)
    tokenizer_path: str = BERT_TOKENIZER  # only when bert_init is False and bert_ckpt does not exist yet
    text_max_len: int = 192  # longest text, in tokens ([CLS] ... [SEP])
    text_drop_rate: float = 0.1
    pool: str = "mean"  # "mean" of the real tokens or "cls"

    # ---- shared embedding space ----
    proj_dim: int = 256  # d: size of the output vectors, 0 -> no projection (d = width of the tower)
    temperature: float = 0.05  # softmax temperature of the contrastive loss, at the start
    learn_temperature: bool = True

    # ---- image / audio tower (patches + tiny-bert EBlocks) ----
    enc_layer: int = 6
    enc_embd: int = 256
    enc_head: int = 4
    enc_drop_rate: float = 0.1

    # image
    image_size: int = 96  # pixels, square
    patch_size: int = 12  # (96 / 12)^2 = 64 patches

    # audio: 16 kHz mono -> log-mel (n_mels x frames), patches of patch_freq mels x patch_time frames
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400  # 25 ms
    hop_length: int = 160  # 10 ms -> 100 frames per second
    n_mels: int = 64
    f_min: float = 0.0
    f_max: float = 8000.0
    clip_frames: int = 1024  # one window the tower reads at once (10.24 s); longer audio = mean of windows
    patch_freq: int = 16
    patch_time: int = 16
    mel_mean: float = 0.0  # log-mel normalisation, measured on the training set (scripts/prepare_data.py)
    mel_std: float = 1.0

    def __post_init__(self):
        assert self.modality in ("text", "image", "audio"), self.modality
        assert self.pool in ("mean", "cls"), self.pool
        assert self.image_size % self.patch_size == 0
        assert self.n_mels % self.patch_freq == 0 and self.clip_frames % self.patch_time == 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class TrainConfig:
    """Everything about the optimisation loop (same names as tiny-bert's TrainConfig)."""

    # data
    data_dir: str = "./data"  # scripts/prepare_data.py writes data/{text,image,audio}
    batch_size: int = 128  # pairs per step (+ one hard negative each for text)
    grad_accum_steps: int = 1
    hard_negatives: bool = True  # text: add one hard negative passage per query
    # share of each training source in a batch (tiny_embedder.data.MixtureSampler): a source missing on disk is
    # dropped and the others renormalised; the test sets (data.HELD_OUT) can never be part of a mixture
    text_mix: str = "msmarco:0.4,nq:0.2,gooaq:0.2,squad:0.2"
    image_mix: str = "coco:0.35,flickr30k:0.25,tinyimagenet:0.25,cifar100:0.15"
    audio_mix: str = "audiocaps:0.35,clotho:0.15,macs:0.075,wavtext5k:0.075,musiccaps:0.2,songdescriber:0.05,fma:0.1"
    query_max_len: int = 48  # text: queries are short

    # optimizer
    learning_rate: float = 2e-4
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.98
    grad_clip: float = 1.0

    # lr schedule (linear warmup + cosine decay)
    decay_lr: bool = True
    warmup_iters: int = 300
    lr_decay_iters: int = 8000
    min_lr: float = 2e-5
    max_iters: int = 8000
    grad_checkpoint: bool = True  # recompute activations in the backward pass: far less GPU memory, ~25% slower

    # evaluation / logging / checkpointing
    eval_interval: int = 500
    eval_iters: int = 10
    log_interval: int = 50
    always_save_checkpoint: bool = False
    out_dir: str = "./checkpoints"
    ckpt_name: str = ""  # "" -> <modality>.pt

    # system
    device: str = "auto"
    dtype: str = "bfloat16"
    compile: bool = False
    seed: int = 2000
