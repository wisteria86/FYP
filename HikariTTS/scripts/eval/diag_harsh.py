"""Harshness diagnostics (reports/Smoother TTS sound quality.md, step 1). CPU only, no downloads.

Groups: her real recordings, the teacher, and our single-pass output raw / with the matched EQ (live) / with the old
+7 dB presence bell. All clips loudness-normalised (RMS) first. Per group (median over clips):
  buzz93 / buzz187  peak of the 2-8 kHz envelope modulation spectrum at 93.75 / 187.5 Hz (decoder frame rate and
                    its 2nd harmonic) over the median of 60-300 Hz, in dB (0 = no line; real speech sets the baseline)
  rough             share of 2-8 kHz envelope modulation energy in 30-150 Hz (roughness band) vs 2-30 Hz (syllables)
  sib95 / sib_pa    5-9 kHz band level, 95th percentile frame (dB re clip RMS) and its peak-to-average (dB)
  flat_v            spectral flatness 2-8 kHz in voiced frames (higher = noisier / grainier harmonics)
  hnr               harmonic-to-noise ratio in voiced frames (dB, autocorrelation at the pitch period)
  floor             noise floor in pauses (dB re speech level)
  vuv_flux          spectral-flux spikes at voiced/unvoiced boundaries over flux elsewhere (clicks at switches)
  centroid          spectral centroid (Hz), a rough sharpness proxy (needs MoSQITo for real DIN sharpness)
  python diag_harsh.py
"""
import glob, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, librosa
sys.path.insert(0, "F:/TTS")
from ttsnet.eq import presence, matched, deess

SR, HOP, NF = 24000, 128, 1024
FT = Path("F:/TTS/data/hutao_ft")
REAL = sorted(glob.glob("F:/TTS/data/hutao/wav/VO_Hu_Tao_About_*.wav") + glob.glob("F:/TTS/data/hutao/wav/VO_Hu_Tao_More_About_*.wav")
              + glob.glob("F:/TTS/data/hutao/wav/VO_Hu_Tao_Chat_*.wav"))
TEA = [l.split("|")[0] for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines() if "/teacher/" in l][:40]
ONE = sorted(glob.glob("F:/TTS/runs/ts2_onepass/eq0/*_t0.wav"))[:40]


def feats(y):
    y = y / max(np.sqrt(np.mean(y ** 2)), 1e-8) * 0.05
    S = np.abs(librosa.stft(y, n_fft=NF, hop_length=HOP)) ** 2
    fr = librosa.fft_frequencies(sr=SR, n_fft=NF)
    rms = librosa.feature.rms(y=y, frame_length=NF, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-9); act = db > db.max() - 35
    f0, vflag, _ = librosa.pyin(y, fmin=150, fmax=800, sr=SR, frame_length=NF * 2, hop_length=HOP)
    n = min(S.shape[1], len(vflag)); S, act, vflag, db, f0 = S[:, :n], act[:n], vflag[:n], db[:n], f0[:n]
    voiced = vflag & act
    # envelope modulation of the 2-8 kHz band (frame rate SR/HOP = 187.5 Hz -> can see up to 93.75 Hz).
    # For 93.75/187.5 Hz lines use a sample-rate envelope instead:
    b = librosa.effects.preemphasis(y, coef=0.0)
    from scipy.signal import butter, sosfiltfilt, hilbert, welch
    sos = butter(6, [2000, 8000], btype="band", fs=SR, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, b)))
    env = env - env.mean()
    fm, pm = welch(env, fs=SR, nperseg=8192)
    def line(f):
        i = np.argmin(np.abs(fm - f)); ref = np.median(pm[(fm > 60) & (fm < 300)])
        return 10 * np.log10(pm[max(i - 1, 0):i + 2].max() / ref)
    rough = pm[(fm >= 30) & (fm < 150)].sum() / max(pm[(fm >= 2) & (fm < 30)].sum(), 1e-12)
    sib = 10 * np.log10(S[(fr >= 5000) & (fr < 9000)].sum(0) + 1e-12) - 10 * np.log10(S.sum(0).mean() + 1e-12)
    sa = sib[act]
    hb = S[(fr >= 2000) & (fr < 8000)][:, voiced]
    flat = np.exp(np.mean(np.log(hb + 1e-12), 0)) / (np.mean(hb, 0) + 1e-12)
    # HNR from autocorrelation at the pitch period, voiced frames
    hn = []
    fl = librosa.util.frame(np.pad(y, NF), frame_length=NF * 2, hop_length=HOP)[:, :n]
    for j in np.where(voiced)[0][::3]:
        x = fl[:, j] * np.hanning(NF * 2); ac = np.correlate(x, x, "full")[len(x) - 1:]
        T = int(round(SR / f0[j])) if f0[j] > 0 else 0
        if 0 < T < len(ac) - 2 and ac[0] > 0:
            r = min(ac[T - 2:T + 3].max() / ac[0], 0.9999); hn.append(10 * np.log10(r / (1 - r)))
    pause = (~act) & (db > -120)
    floor = (np.median(db[pause]) - np.median(db[act])) if pause.sum() > 10 else np.nan
    flux = np.sqrt((np.diff(np.log(S + 1e-10), axis=1).clip(min=0) ** 2).sum(0))
    bnd = np.where(np.diff(voiced.astype(int)) != 0)[0]
    near = np.zeros(len(flux), bool)
    for k in bnd:
        near[max(k - 1, 0):k + 2] = True
    vuv = np.median(flux[near & act[1:]]) / np.median(flux[~near & act[1:]]) if near.any() else np.nan
    cen = (S[:, act] * fr[:, None]).sum(0) / (S[:, act].sum(0) + 1e-12)
    return {"buzz93": line(93.75), "buzz187": line(187.5), "rough": rough, "sib95": np.percentile(sa, 95),
            "sib_pa": np.percentile(sa, 99) - np.mean(sa), "flat_v": float(np.median(flat)) if flat.size else np.nan,
            "hnr": float(np.median(hn)) if hn else np.nan, "floor": floor, "vuv_flux": vuv, "centroid": float(np.median(cen))}


def main(G):
    G0 = {"her real clips": (REAL, None), "teacher": (TEA, None), "ours raw": (ONE, None),
         "ours + matched EQ (live)": (ONE, "m"), "ours + old +7 dB": (ONE, "p")}
    K = ["buzz93", "buzz187", "rough", "sib95", "sib_pa", "flat_v", "hnr", "floor", "vuv_flux", "centroid"]
    print(f"{'group':26s} " + " ".join(f"{k:>8s}" for k in K))
    G = G or G0
    for name, (fs, eq) in G.items():
        rows = []
        for f in fs:
            y, _ = librosa.load(f, sr=SR)
            y = matched(y, SR) if eq == "m" else deess(matched(y, SR), SR) if eq == "md" else presence(y, SR, gain_db=7) if eq == "p" else y
            rows.append([feats(y)[k] for k in K])
        med = np.nanmedian(np.array(rows, float), 0)
        print(f"{name:26s} " + " ".join(f"{v:8.3f}" if abs(v) < 10 else f"{v:8.1f}" for v in med) + f"   (n={len(fs)})", flush=True)


if __name__ == "__main__":
    main(None)
