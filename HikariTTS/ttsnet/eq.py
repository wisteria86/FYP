"""Post-filter EQ for the live voice (2026-12-09): the model's 1-4 kHz "presence" band is ~1/3 weaker than the
teacher's and less than half her real clips' (presence ratio 0.13 vs 0.20 vs 0.29), which sounds tired/muffled.

presence(wav, sr, gain_db) boosts a smooth bell over lo..hi Hz (raised cosine in log frequency, full gain in
the middle octave), optionally plus a high shelf, and keeps the overall RMS level unchanged. Zero-phase STFT
filtering, so no timing smear; ~1 ms per second of audio on CPU.
"""
import numpy as np


def _gain_curve(freqs, gain_db, lo, hi, shelf_db, shelf_from):
    g = np.zeros_like(freqs)
    lf = np.log2(np.maximum(freqs, 1.0))
    a, b = np.log2(lo), np.log2(hi)
    inside = (lf > a) & (lf < b)
    g[inside] = gain_db * 0.5 * (1 - np.cos(2 * np.pi * (lf[inside] - a) / (b - a)))
    if shelf_db:
        s = np.clip((lf - np.log2(shelf_from) + 0.5), 0, 1)  # half-octave ramp up to the shelf
        g += shelf_db * s
    return 10 ** (g / 20)


def presence(wav, sr=24000, gain_db=4.0, lo=900.0, hi=5000.0, shelf_db=0.0, shelf_from=5000.0, n_fft=1024, hop=256):
    wav = np.asarray(wav, np.float32)
    if wav.size < n_fft or (gain_db == 0 and shelf_db == 0):
        return wav
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    x = np.pad(wav, (pad, pad))
    n = 1 + (len(x) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(x, (n, n_fft), (x.strides[0] * hop, x.strides[0])) * win
    spec = np.fft.rfft(frames, axis=1)
    spec *= _gain_curve(np.fft.rfftfreq(n_fft, 1 / sr), gain_db, lo, hi, shelf_db, shelf_from)[None]
    out = np.fft.irfft(spec, n_fft, axis=1) * win
    y = np.zeros(len(x), np.float32); norm = np.zeros(len(x), np.float32)
    for i in range(n):
        y[i * hop:i * hop + n_fft] += out[i]; norm[i * hop:i * hop + n_fft] += win ** 2
    y = (y / np.maximum(norm, 1e-6))[pad:pad + len(wav)]
    r0, r1 = np.sqrt(np.mean(wav ** 2)), np.sqrt(np.mean(y ** 2))
    y = y * (r0 / max(r1, 1e-8))
    peak = np.abs(y).max()
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)
