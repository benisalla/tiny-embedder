"""
Audio features written in plain torch (no torchaudio): resampling, log-mel spectrogram, and the audio tower.

    wav (any rate) -> resample to 16 kHz -> STFT (25 ms window, 10 ms hop) -> 64 mel bands -> log
                   -> 16 x 16 patches -> tiny-bert EBlocks -> mean pool -> proj -> L2 norm
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from tiny_embedder.towers import Encoder


def resample(wav, orig_sr, new_sr, lowpass_filter_width=6, rolloff=0.99):
    """
        Band-limited (windowed sinc) resampling, the same algorithm as torchaudio.functional.resample.
        orig_sr / new_sr is reduced to a ratio of small integers (48000 -> 16000 = 3 -> 1); every output sample
        is a Hann-windowed sinc average of the input samples around it.

        Tensor          Type            Shape
        ===========================================================================
        wav             float           (..., n)
        ---------------------------------------------------------------------------
        output          float           (..., ceil(n * new_sr / orig_sr))
        ===========================================================================
    """
    if orig_sr == new_sr:
        return wav
    g = math.gcd(int(orig_sr), int(new_sr))
    orig, new = int(orig_sr) // g, int(new_sr) // g
    base_freq = min(orig, new) * rolloff  # low-pass below the smaller Nyquist frequency (no aliasing)
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig  # (1, 1, K)
    t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + idx  # (new, 1, K)
    t = (t * base_freq).clamp(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernels = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t) * window * (base_freq / orig)
    kernels = kernels.to(wav.dtype).to(wav.device)

    shape, n = wav.shape[:-1], wav.shape[-1]
    x = F.pad(wav.reshape(-1, 1, n), (width, width + orig))
    y = F.conv1d(x, kernels, stride=orig)  # (B, new, L): `new` output samples per step of `orig` inputs
    y = y.transpose(1, 2).reshape(x.size(0), -1)
    return y[:, :math.ceil(new * n / orig)].reshape(*shape, -1)


def hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0) if not torch.is_tensor(f) else 2595.0 * torch.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_freqs, f_min, f_max, n_mels, sample_rate):
    """(n_freqs, n_mels) triangular filters, equally spaced on the mel (HTK) scale."""
    freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_pts = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]  # (n_mels + 1,)
    slopes = f_pts[None, :] - freqs[:, None]  # (n_freqs, n_mels + 2)
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.minimum(down, up), min=0.0)


class LogMel(nn.Module):
    """
        Log-mel spectrogram: |STFT|^2 -> mel filters -> log. 16 kHz, 25 ms window, 10 ms hop: 100 frames a second.

        Tensor          Type            Shape
        ===========================================================================
        wav             float           (b, n)          mono, at config.sample_rate
        ---------------------------------------------------------------------------
        output          float           (b, n_mels, 1 + n // hop_length)
        ===========================================================================
    """

    def __init__(self, config):
        super().__init__()
        self.n_fft, self.hop, self.win = config.n_fft, config.hop_length, config.win_length
        self.register_buffer("window", torch.hann_window(config.win_length), persistent=False)
        fb = mel_filterbank(config.n_fft // 2 + 1, config.f_min, config.f_max, config.n_mels, config.sample_rate)
        self.register_buffer("fb", fb, persistent=False)

    def forward(self, wav):
        spec = torch.stft(wav.float(), self.n_fft, self.hop, self.win, self.window, center=True,
                          return_complex=True).abs() ** 2  # (b, n_fft/2 + 1, frames)
        mel = torch.einsum("bft,fm->bmt", spec, self.fb)
        return torch.log(mel + 1e-6)


class AudioTower(nn.Module):
    """
        Audio Spectrogram Transformer, tiny: the log-mel image cut into patch_freq x patch_time patches, each patch
        one token (+ a frequency and a time position vector), tiny-bert EBlocks, mean of the real patches.
        Clips shorter than clip_frames are padded; `frames` says how many frames are real, padded patches are
        masked out of the attention and of the mean.

            F' = n_mels / patch_freq (4),  T' = clip_frames / patch_time (64),  n = F' * T' tokens (256)

        Tensor          Type            Shape
        ===========================================================================
        mel             float           (b, n_mels, clip_frames)   log-mel (LogMel)
        frames          long            (b,)                        real frames of each clip
        ---------------------------------------------------------------------------
        output          float           (b, d)                      L2-normalised
        ===========================================================================
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        e = config.enc_embd
        self.nf, self.nt = config.n_mels // config.patch_freq, config.clip_frames // config.patch_time
        self.patch = nn.Conv2d(1, e, (config.patch_freq, config.patch_time), stride=(config.patch_freq, config.patch_time))
        self.freq_pos = nn.Parameter(torch.randn(self.nf, e) * 0.02)
        self.time_pos = nn.Parameter(torch.randn(self.nt, e) * 0.02)
        self.encoder = Encoder(config)

    def forward(self, mel, frames=None):
        b, _, T = mel.shape
        c = self.config
        frames = torch.full((b,), T, device=mel.device) if frames is None else frames
        real = torch.arange(T, device=mel.device)[None, :] < frames[:, None]  # (b, T)
        X = ((mel - c.mel_mean) / c.mel_std) * real[:, None, :]  # padding -> 0
        X = self.patch(X[:, None])  # (b, e, F', T')
        nt = X.size(-1)
        X = X.permute(0, 3, 2, 1) + self.freq_pos[None, None] + self.time_pos[None, :nt, None]  # (b, T', F', e)
        X = X.reshape(b, nt * self.nf, -1)  # (b, n, e): time-major, F' tokens per time step
        keep = (torch.arange(nt, device=mel.device)[None, :] * c.patch_time < frames[:, None])  # (b, T')
        keep = keep.repeat_interleave(self.nf, dim=1)  # (b, n)
        return self.encoder(X, keep)


def load_waveform(source, sr=None):
    """A path (wav / flac / ogg, read with soundfile) or an array -> (float32 mono tensor (n,), sample rate)."""
    if isinstance(source, (str, bytes)) or hasattr(source, "read"):
        import io

        import soundfile as sf
        data, sr = sf.read(io.BytesIO(source) if isinstance(source, bytes) else source, dtype="float32",
                           always_2d=True)
        wav = torch.from_numpy(data).mean(1)  # (n,) mono
    else:
        assert sr is not None, "give the sample rate of raw waveforms: sr=..."
        wav = torch.as_tensor(source, dtype=torch.float32)
        if wav.dim() == 2:  # (channels, n) or (n, channels) -> mono
            wav = wav.mean(0) if wav.size(0) < wav.size(1) else wav.mean(1)
    return wav, sr


_LOGMEL = {}


@torch.no_grad()
def waveform_to_mel(wav, sr, config):
    """Mono waveform at any rate -> log-mel (frames, n_mels) float32, on the CPU (what prepare_data stores)."""
    key = (config.sample_rate, config.n_fft, config.win_length, config.hop_length, config.n_mels, config.f_min, config.f_max)
    if key not in _LOGMEL:
        _LOGMEL[key] = LogMel(config)
    wav = resample(torch.as_tensor(wav, dtype=torch.float32), sr, config.sample_rate)
    return _LOGMEL[key](wav[None])[0].T.contiguous()


def mel_windows(mel, clip_frames):
    """(frames, n_mels) -> windows of clip_frames, back to back; a last short piece (< 1/4 window) is dropped."""
    starts = list(range(0, max(1, len(mel)), clip_frames))
    if len(starts) > 1 and len(mel) - starts[-1] < clip_frames // 4:
        starts.pop()
    return [mel[s:s + clip_frames] for s in starts]
