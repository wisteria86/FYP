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


# Spectrum-matched EQ (2026-12-10): the +7 dB presence bell over-boosts 2-5 kHz (+2.8 dB above her real voice, the
# most ear-sensitive band -> harsh) while 5-12 kHz stays 3-7 dB too dark. These gains bring the single-pass model's
# long-term spectrum (relative to its 0-1 kHz energy) onto her real recordings' (measured on 20 + 5 clips).
MATCH_POINTS = [(0, 0.0), (900, 0.0), (1500, 2.3), (3200, 2.6), (6500, 3.1), (10500, 7.5), (12000, 7.5)]


def matched(wav, sr=24000, points=MATCH_POINTS, n_fft=1024, hop=256, scale=1.0):
    """Smooth gain curve through (Hz, dB) points (linear in log-frequency), zero-phase STFT filter, RMS kept."""
    wav = np.asarray(wav, np.float32)
    if wav.size < n_fft:
        return wav
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    px = np.log2(np.maximum([p[0] for p in points], 1.0)); py = np.array([p[1] for p in points]) * scale
    gain = 10 ** (np.interp(np.log2(np.maximum(f, 1.0)), px, py) / 20)
    win = np.hanning(n_fft).astype(np.float32)
    x = np.pad(wav, (n_fft, n_fft)); n = 1 + (len(x) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(x, (n, n_fft), (x.strides[0] * hop, x.strides[0])) * win
    out = np.fft.irfft(np.fft.rfft(frames, axis=1) * gain[None], n_fft, axis=1) * win
    y = np.zeros(len(x), np.float32); nm = np.zeros(len(x), np.float32)
    for i in range(n):
        y[i * hop:i * hop + n_fft] += out[i]; nm[i * hop:i * hop + n_fft] += win ** 2
    y = (y / np.maximum(nm, 1e-6))[n_fft:n_fft + len(wav)]
    y *= np.sqrt(np.mean(wav ** 2)) / max(np.sqrt(np.mean(y ** 2)), 1e-8)
    pk = np.abs(y).max()
    return (y / pk * 0.99 if pk > 0.99 else y).astype(np.float32)


def deess(wav, sr=24000, lo=4500.0, hi=10000.0, thresh_db=-11.0, ratio=3.0, max_cut_db=6.0, n_fft=1024, hop=256):
    """Split-band de-esser (2026-12-10): after the matched EQ, "s"/"sh" peaks sat ~3 dB above her real voice.
    Per frame, the lo..hi band level (dB re the clip's mean frame power) above thresh_db is compressed by `ratio`;
    the cut (smoothed: fast attack, ~40 ms release) applies only to that band, with soft half-octave edges."""
    wav = np.asarray(wav, np.float32)
    if wav.size < n_fft:
        return wav
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    lf = np.log2(np.maximum(f, 1.0))
    band = np.clip(np.minimum((lf - np.log2(lo)) / 0.5 + 1, (np.log2(hi) - lf) / 0.5 + 1), 0, 1)  # soft edges
    win = np.hanning(n_fft).astype(np.float32)
    x = np.pad(wav, (n_fft, n_fft)); n = 1 + (len(x) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(x, (n, n_fft), (x.strides[0] * hop, x.strides[0])) * win
    X = np.fft.rfft(frames, axis=1)
    P = np.abs(X) ** 2
    ref = P.sum(1).mean() + 1e-12
    lvl = 10 * np.log10((P * band[None]).sum(1) + 1e-12) - 10 * np.log10(ref)
    cut = np.minimum(np.maximum(lvl - thresh_db, 0) * (1 - 1 / ratio), max_cut_db)
    rel = np.exp(-hop / (0.04 * sr))  # ~40 ms release, instant attack
    sm = np.zeros_like(cut)
    for i in range(n):
        sm[i] = cut[i] if i == 0 or cut[i] > sm[i - 1] else rel * sm[i - 1] + (1 - rel) * cut[i]
    g = 10 ** (-(sm[:, None] * band[None]) / 20)
    out = np.fft.irfft(X * g, n_fft, axis=1) * win
    y = np.zeros(len(x), np.float32); nm = np.zeros(len(x), np.float32)
    for i in range(n):
        y[i * hop:i * hop + n_fft] += out[i]; nm[i * hop:i * hop + n_fft] += win ** 2
    return (y / np.maximum(nm, 1e-6))[n_fft:n_fft + len(wav)].astype(np.float32)


def frication(wav, frame_mask, sr=24000, lo=2500.0, n_fft=1024, hop=256, smooth_hz=400.0, seed=0):
    """Voiced fricatives (v z dh zh) come out with harmonic lines up to 8 kHz -- a metallic buzz (2026-12-10). Her
    real /v/ is noisy above ~3 kHz (spectral flatness 0.32), the codec teacher's is tonal (0.12), ours 0.06-0.09.
    For frames in frame_mask (one entry per hop of the model's frame grid), above `lo` Hz the magnitude is smoothed
    across frequency (harmonic peaks removed, envelope kept) and the phase randomised: the band becomes frication
    noise with the same spectral shape and level. Soft 1-frame edges in time, half-octave ramp in frequency."""
    wav = np.asarray(wav, np.float32)
    m = np.asarray(frame_mask, np.float32)
    if wav.size < n_fft or m.sum() == 0:
        return wav
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    ramp = np.clip((np.log2(np.maximum(f, 1.0)) - np.log2(lo)) / 0.5 + 0.5, 0, 1)
    k = max(1, int(round(smooth_hz / (sr / n_fft))))
    win = np.hanning(n_fft).astype(np.float32)
    # model frame i covers samples [i*hop, (i+1)*hop); STFT frame j (padded by n_fft/2) is centred on j*hop
    x = np.pad(wav, (n_fft // 2, n_fft // 2)); n = 1 + (len(x) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(x, (n, n_fft), (x.strides[0] * hop, x.strides[0])) * win
    X = np.fft.rfft(frames, axis=1)
    mm = np.zeros(n, np.float32); L = min(n, len(m)); mm[:L] = m[:L]
    # each output sample is built from n_fft/hop = 4 overlapping frames: widen the mask by 2 frames each side
    # (full) plus a 1-frame half-strength edge, so the masked samples are rebuilt from noise frames only
    core = np.convolve(mm, np.ones(5), mode='same') > 0
    mm = np.maximum(core.astype(np.float32), 0.5 * (np.convolve(core, np.ones(3), mode='same') > 0))
    rng = np.random.default_rng(seed)
    mag = np.abs(X)
    sm = np.sqrt(np.apply_along_axis(lambda r: np.convolve(r, np.ones(k) / k, mode="same"), 1, mag ** 2))
    noise = sm * np.exp(2j * np.pi * rng.random(X.shape))
    a = mm[:, None] * ramp[None]
    Y = (1 - a) * X + a * noise
    out = np.fft.irfft(Y, n_fft, axis=1) * win
    y = np.zeros(len(x), np.float32); nm = np.zeros(len(x), np.float32)
    for i in range(n):
        y[i * hop:i * hop + n_fft] += out[i]; nm[i * hop:i * hop + n_fft] += win ** 2
    return (y / np.maximum(nm, 1e-6))[n_fft // 2:n_fft // 2 + len(wav)].astype(np.float32)


def duck(wav, frame_mask, db=-4.0, hop=256, ramp_frames=2):
    """Lower the level of masked frames (voiced fricatives) by `db`, with smooth ramps. Our /v/ sits ~2 dB above the
    clip's mean level, against -2 dB in her real speech and -5 dB in the teacher's: a loud, voiced buzz."""
    wav = np.asarray(wav, np.float32)
    m = np.zeros(int(np.ceil(len(wav) / hop)), np.float32); L = min(len(m), len(frame_mask)); m[:L] = np.asarray(frame_mask)[:L]
    if m.sum() == 0:
        return wav
    k = 2 * ramp_frames + 1
    m = np.convolve(m, np.ones(k) / k, mode="same")
    g = np.repeat(10 ** (db * np.clip(m, 0, 1) / 20), hop)[:len(wav)]
    g = np.convolve(g, np.ones(hop) / hop, mode="same")
    return (wav * g).astype(np.float32)
