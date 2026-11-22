"""
The API for other projects (tiny-rag, tiny-nn-search, tiny-reranker). Every method returns float32, L2-normalised
numpy arrays: one row per input, and a dot product between rows is their cosine similarity.

    from tiny_embedder import TextEmbedder, ImageEmbedder, AudioEmbedder

    te = TextEmbedder.load("checkpoints/text.pt")
    te.encode(["what is the capital of France?", "Paris is the capital of France."])    # (2, 256)

    ie = ImageEmbedder.load("checkpoints/image.pt")
    ie.encode_images(["dog.jpg", pil_image, uint8_array])    # (3, 256)
    ie.encode_texts(["a dog runs on the beach"])              # (1, 256), same space

    ae = AudioEmbedder.load("checkpoints/audio.pt")
    ae.encode_audio(["rain.wav", waveform], sr=16000)         # sr: for raw waveforms
    ae.encode_texts(["rain falls on a metal roof"])
"""
import numpy as np
import torch
from torch.nn import functional as F

from tiny_bert.training import autocast
from tiny_embedder.audio import load_waveform, mel_windows, waveform_to_mel
from tiny_embedder.checkpoint import load_checkpoint
from tiny_embedder.data import normalize_images
from tiny_embedder.runtime import resolve_device

STORED_IMAGE_SIZE = 108  # prepare_data stores images at 108 px and the model sees the 96 px center


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, max_len, batch_size=256, ctx=None, ids=None):
    """Texts (or already tokenized ids, without [CLS]/[SEP]) -> (n, d) float32 numpy, sorted by length to pad less."""
    ids = ids if ids is not None else tokenizer.encode_many(list(texts), workers=4)
    seqs = [tokenizer.build_input(x, None, max_len) for x in ids]
    order = np.argsort([len(s) for s in seqs], kind="stable")
    out = np.zeros((len(seqs), model_dim(model)), dtype=np.float32)
    for i in range(0, len(seqs), batch_size):
        ix = order[i:i + batch_size]
        with ctx or autocast(device):
            Z = model.encode_text(tokenizer.pad([seqs[j] for j in ix], device))
        out[ix] = F.normalize(Z.float(), dim=-1).cpu().numpy()
    return out


@torch.no_grad()
def encode_pixels(model, images_uint8, device, batch_size=256, ctx=None):
    """uint8 (n, size, size, 3) array -> (n, d) float32 numpy."""
    out = []
    for i in range(0, len(images_uint8), batch_size):
        x = normalize_images(torch.as_tensor(np.asarray(images_uint8[i:i + batch_size])).to(device))
        with ctx or autocast(device):
            out.append(F.normalize(model.encode_image(x).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def encode_mels(model, mels, device, batch_size=128, ctx=None):
    """
    A list of log-mel clips, each (frames, n_mels) -> (n, d) float32 numpy. A long clip is cut in windows of
    clip_frames, each window embedded, and the clip vector is the normalised mean of its windows.
    """
    T = model.config.clip_frames
    windows, owner = [], []
    for c, mel in enumerate(mels):
        for w in mel_windows(np.asarray(mel, dtype=np.float32), T):
            windows.append(w)
            owner.append(c)
    Z = []
    for i in range(0, len(windows), batch_size):
        part = windows[i:i + batch_size]
        frames = torch.tensor([len(w) for w in part], device=device)
        x = torch.from_numpy(np.stack([np.pad(w, ((0, T - len(w)), (0, 0))) for w in part])).transpose(1, 2).to(device)
        with ctx or autocast(device):
            Z.append(model.encode_audio(x, frames).float().cpu())
    Z = torch.cat(Z)
    out = torch.zeros(len(mels), Z.size(1)).index_add_(0, torch.tensor(owner), Z)
    return F.normalize(out, dim=-1).numpy()


def model_dim(model):
    return model.config.proj_dim or model.bert_config.n_embd


def to_uint8_image(image, size):
    """
    A path, a PIL image or an (H, W, 3) array (uint8 0-255, or float 0-1) -> (size, size, 3) uint8:
    shorter side to 108/96 * size, center crop.
    """
    import os

    from PIL import Image
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:  # float pictures are 0-1 (0-255 also accepted)
            image = image * 255.0 if image.max() <= 1.0 else image
            image = np.clip(np.rint(image), 0, 255)
        image = Image.fromarray(image.astype(np.uint8))
    image = image.convert("RGB")
    short = round(size * STORED_IMAGE_SIZE / 96)
    w, h = image.size
    scale = short / min(w, h)
    image = image.resize((max(short, round(w * scale)), max(short, round(h * scale))), Image.BICUBIC)
    w, h = image.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(image.crop((left, top, left + size, top + size)), dtype=np.uint8)


class _Base:
    def __init__(self, model, tokenizer, device):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.config = model.config
        self.dim = model_dim(model)

    @classmethod
    def load(cls, path, device="auto"):
        device = resolve_device(device)
        model, tokenizer, _ = load_checkpoint(path, device)
        return cls(model, tokenizer, device)

    @classmethod
    def from_pretrained(cls, name_or_path, device="auto", revision=None):
        """A Hugging Face Hub repo ("benisalla/tiny-embedder-text") or a folder written by hub.save_pretrained."""
        from tiny_embedder.hub import load_pretrained
        device = resolve_device(device)
        model, tokenizer, _ = load_pretrained(name_or_path, device, revision)
        return cls(model, tokenizer, device)

    def encode_texts(self, texts, batch_size=256, max_len=None):
        """List of strings -> (n, d) float32, L2-normalised."""
        max_len = max_len or self.config.text_max_len
        return encode_texts(self.model, self.tokenizer, list(texts), self.device, max_len, batch_size)


class TextEmbedder(_Base):
    """Queries and passages in one space (the same encoder for both)."""

    def encode(self, texts, batch_size=256, max_len=None):
        return self.encode_texts(texts, batch_size, max_len)


class ImageEmbedder(_Base):
    """Images and captions in one space (CLIP-style)."""

    def encode_images(self, images, batch_size=256):
        """List of paths / PIL images / (H, W, 3) uint8 arrays -> (n, d) float32, L2-normalised."""
        x = np.stack([to_uint8_image(im, self.config.image_size) for im in images])
        return encode_pixels(self.model, x, self.device, batch_size)


class AudioEmbedder(_Base):
    """Sounds and captions in one space (CLAP-style)."""

    def encode_audio(self, audio, sr=None, batch_size=128):
        """
        List of paths (wav / flac / ogg) or 1-D waveforms (numpy / torch, at `sr` Hz) -> (n, d) float32, L2-normalised.
        Any length and any sample rate: resampled to 16 kHz, long sounds averaged over 10 s windows.
        """
        mels = []
        for a in audio:
            wav, rate = load_waveform(a, sr)
            mels.append(waveform_to_mel(wav, rate, self.config).numpy())
        return encode_mels(self.model, mels, self.device, batch_size)
