"""Articulation diagnostics: her real clips vs the teacher vs our live model, phone by phone. CPU only, no downloads.

Real and teacher clips are aligned to their phonemes with the model's own MAS; our model says THE SAME sentences as the
real clips (so the text is identical) and gives its own frame counts. Per group (median over clips):
  cv_db     consonant vs vowel level (dB): clear speech keeps consonants strong relative to vowels
  burst_db  stops (p t k b d g): peak 2-8 kHz level inside the stop vs the mean 2-8 kHz level of vowels (dB)
  fric_cent fricatives (s z f v th sh): spectral centroid (Hz); slurred fricatives lose high-frequency energy
  flux_b    log-mel spectral change at phone boundaries vs inside phones: sharp transitions = crisp articulation
  contrast  mean spectral contrast in vowels (dB): peaky formants vs smeared spectrum
  vowel_sep vowel distinctness: between-vowel-type / within-type variance of MFCC 2-13 (Fisher ratio)
  python articulation_diag.py
"""
import math, sys
sys.stdout.reconfigure(encoding="utf-8")
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf
sys.path.insert(0, "F:/TTS")
torch.set_num_threads(4)
from train import build
from ttsnet.text import intersperse, SYMBOLS, phonemize, to_ids, PUNCT
from ttsnet.audio import Features
from ttsnet.mas import maximum_path
from ttsnet.live import LiveTTS

SR, HOP = 24000, 256
NP = len(PUNCT)
VOW = set("aeiouyæɑɐɒɔəɘɚɛɜɝɞɪʊʌɨʉøœɵɤɯʏᵻ")
STOP, FRIC = set("ptkbdg"), set("szfvθðʃʒh")
MODEL = "runs/dec_gta2/onepass_dec2.pt"
ck = torch.load(MODEL, map_location="cpu", weights_only=False)
net, _, _ = build(ck["config"], ck["n_speakers"], "cpu")
net.load_state_dict({k: v.float() for k, v in ck["g"].items()}); net.eval()
d = ck["config"]["data"]
feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"])
text = dict(l.split("|", 1) for l in open("data/hutao_ft/text.tsv", encoding="utf-8").read().splitlines())
L = [l.split("|") for l in open("data/hutao_ft/train_v2.txt", encoding="utf-8").read().splitlines()]


@torch.no_grad()
def mas_w(path, ids):
    y = torch.from_numpy(sf.read(path, dtype="float32")[0])[None]
    spec = feats.linear(y); T = spec.size(2)
    g = net._g(torch.LongTensor([592])); x = torch.LongTensor([ids])
    h, m_p, logs_p, xm = net.enc_p(x, torch.LongTensor([len(ids)]), g=g)
    _, m_q, _, ym = net.enc_q(spec, torch.LongTensor([T]), g=g); z_p = net.flow(m_q, ym, g=g)
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True) + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s)
           + torch.matmul(z_p.transpose(1, 2), m_p * s) + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    A = maximum_path(neg, (xm.unsqueeze(2) * ym.unsqueeze(-1)).squeeze(1))[0]
    return y[0].numpy(), A.sum(0).numpy().astype(int)


def measures(y, ids, w):
    y = y / max(np.sqrt(np.mean(y ** 2)), 1e-8) * 0.05
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)) ** 2
    fr = librosa.fft_frequencies(sr=SR, n_fft=1024)
    mel = np.log(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=80) + 1e-8)
    mf = librosa.feature.mfcc(S=mel, n_mfcc=13)
    con = librosa.feature.spectral_contrast(S=np.sqrt(S), sr=SR, n_bands=5).mean(0)
    n = S.shape[1]
    st = np.concatenate([[0], np.cumsum(w)])
    # phone spans: the phone's own frames + the blank after it (blanks carry much of the sound)
    spans = []
    for i, t in enumerate(ids):
        if t > NP and SYMBOLS[t] not in "ˈˌːˑ":
            e = st[i] + w[i] + (w[i + 1] if i + 1 < len(ids) and ids[i + 1] == 0 else 0)
            fs = [f for f in range(st[i], e) if f < n]
            if fs:
                spans.append((SYMBOLS[t], fs))
    lvl = 10 * np.log10(S.sum(0) + 1e-12)
    hb = 10 * np.log10(S[(fr >= 2000) & (fr < 8000)].sum(0) + 1e-12)
    vf = [f for c, fs in spans if c in VOW for f in fs]
    cf = [f for c, fs in spans if c not in VOW for f in fs]
    if not vf or not cf:
        return None
    out = {"cv_db": np.mean(lvl[cf]) - np.mean(lvl[vf])}
    bursts = [hb[fs].max() - np.mean(hb[vf]) for c, fs in spans if c in STOP]
    out["burst_db"] = np.median(bursts) if bursts else np.nan
    cents = [((S[:, fs] * fr[:, None]).sum() / (S[:, fs].sum() + 1e-12)) for c, fs in spans if c in FRIC and c != "h"]
    out["fric_cent"] = np.median(cents) if cents else np.nan
    flux = np.sqrt((np.diff(mel, axis=1) ** 2).sum(0))
    bnd = set(fs[0] - 1 for _, fs in spans if fs[0] > 0)
    inb = [flux[f] for f in range(len(flux)) if f in bnd]
    inn = [flux[f] for f in range(len(flux)) if f not in bnd]
    out["flux_b"] = np.median(inb) / np.median(inn) if inb and inn else np.nan
    out["contrast"] = np.mean(con[vf])
    out["_vowels"] = [(c, mf[1:, fs].mean(1)) for c, fs in spans if c in VOW]
    return out


def vowel_sep(vecs):
    by = defaultdict(list)
    for c, v in vecs:
        by[c].append(v)
    by = {c: np.array(v) for c, v in by.items() if len(v) >= 3}
    if len(by) < 3:
        return np.nan
    allv = np.concatenate(list(by.values())); mu = allv.mean(0)
    between = sum(len(v) * np.sum((v.mean(0) - mu) ** 2) for v in by.values())
    within = sum(np.sum((v - v.mean(0)) ** 2) for v in by.values())
    return between / within


groups = {"her real clips": [], "teacher": [], "ours (live)": []}
real = [l for l in L if "/wav/real/" in l[0] and len((text.get(l[0]) or "").split()) >= 6][:40]
tea = [l for l in L if "/wav/teacher/" in l[0]][:40]
tts = LiveTTS(model=MODEL, device="cpu", eq_db=0)
for p, _, ids_s, _ in real + tea:
    ids = intersperse([int(i) for i in ids_s.split()])
    y, w = mas_w(p, ids)
    m = measures(y, ids, w)
    if m:
        groups["her real clips" if "/wav/real/" in p else "teacher"].append(m)
for p, _, _, _ in real:  # our model says the real clips' sentences
    s = text.get(p) or ""
    ph = phonemize([s])[0]; ids = intersperse(to_ids(ph)); info = {}
    kw = dict(tts.kw); kw["ctx"] = tts.wc.features([s], [ph])[0][None]
    with torch.no_grad():
        torch.manual_seed(1)
        o = tts.net.infer(torch.LongTensor([ids]), torch.LongTensor([len(ids)]), sid=tts.sid, max_len=3000, info=info, **kw)[0, 0].numpy()
    m = measures(o, ids, info["w"].numpy().astype(int))
    if m:
        groups["ours (live)"].append(m)
K = ["cv_db", "burst_db", "fric_cent", "flux_b", "contrast"]
print(f"{'group':16s} " + " ".join(f"{k:>10s}" for k in K) + f" {'vowel_sep':>10s}")
for name, rs in groups.items():
    vals = [np.nanmedian([r[k] for r in rs]) for k in K]
    print(f"{name:16s} " + " ".join(f"{v:10.2f}" if abs(v) < 100 else f"{v:10.0f}" for v in vals)
          + f" {vowel_sep([v for r in rs for v in r['_vowels']]):10.3f}   (n={len(rs)})", flush=True)
