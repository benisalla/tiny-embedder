import math

import numpy as np
import torch

from tiny_embedder import ModelConfig
from tiny_embedder.audio import LogMel, hz_to_mel, mel_filterbank, mel_windows, resample, waveform_to_mel


def sine(freq, sr, seconds=1.0):
    t = torch.arange(int(sr * seconds)) / sr
    return torch.sin(2 * math.pi * freq * t)


def peak_hz(x, sr):
    spec = torch.fft.rfft(x).abs()
    return spec.argmax().item() * sr / len(x)


def test_resample_keeps_frequency_and_length():
    x = sine(440.0, 48000)
    y = resample(x, 48000, 16000)
    assert len(y) == 16000
    assert abs(peak_hz(y, 16000) - 440.0) < 2.0
    assert abs(y[1000:-1000].abs().max().item() - 1.0) < 0.02  # amplitude kept
    z = resample(sine(1000.0, 22050), 22050, 16000)
    assert len(z) == 16000 and abs(peak_hz(z, 16000) - 1000.0) < 2.0


def test_resample_removes_frequencies_above_nyquist():
    y = resample(sine(12000.0, 48000), 48000, 16000)  # 12 kHz cannot exist at 16 kHz (Nyquist 8 kHz)
    assert y[1000:-1000].abs().max().item() < 0.05


def test_mel_filterbank():
    fb = mel_filterbank(257, 0.0, 8000.0, 64, 16000)
    assert fb.shape == (257, 64) and (fb >= 0).all()
    assert (fb.sum(0) > 0).all()  # every band covers some frequencies
    centers = fb.argmax(0)
    assert (centers[1:] >= centers[:-1]).all()  # bands go up in frequency
    assert abs(hz_to_mel(1000.0) - 1000.0) < 1.0  # HTK mel scale: 1000 Hz ~ 1000 mel


def test_log_mel_shape_and_peak():
    cfg = ModelConfig(modality="audio")
    mel = LogMel(cfg)(sine(1000.0, 16000)[None])
    assert mel.shape == (1, 64, 101)  # 1 s at 10 ms hop: 1 + 16000 / 160 frames
    band = mel[0, :, 50].argmax().item()
    fb = mel_filterbank(257, 0.0, 8000.0, 64, 16000)
    assert band == fb[round(1000 / 8000 * 256)].argmax().item()  # the band that holds 1 kHz
    louder = LogMel(cfg)(2 * sine(1000.0, 16000)[None])
    assert abs((louder - mel)[0, band, 50].item() - math.log(4)) < 0.05  # 2x amplitude = 4x power


def test_waveform_to_mel_any_rate():
    cfg = ModelConfig(modality="audio")
    a = waveform_to_mel(sine(500.0, 48000, 2.0), 48000, cfg)
    b = waveform_to_mel(sine(500.0, 16000, 2.0), 16000, cfg)
    assert a.shape == b.shape == (201, 64)
    loud = b[5:-5] > b.max() - 10  # the bands with energy (silent ones are only the numerical floor)
    assert loud.any() and torch.allclose(a[5:-5][loud], b[5:-5][loud], atol=0.1)


def test_mel_windows():
    w = mel_windows(np.zeros((2500, 64)), 1024)
    assert [len(x) for x in w] == [1024, 1024, 452]
    assert [len(x) for x in mel_windows(np.zeros((2100, 64)), 1024)] == [1024, 1024]  # 52 frames: dropped
    assert [len(x) for x in mel_windows(np.zeros((100, 64)), 1024)] == [100]
