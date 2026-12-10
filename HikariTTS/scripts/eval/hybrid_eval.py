"""Where do the timing errors live? (research report rank 0)

For the 100 held-out teacher lines, render through the live path (net.infer, live settings + devoice) while
forcing the REAL clip's frame counts (MAS) on a subset of tokens and keeping predicted timing elsewhere:
  pred        all predicted (control, same seeds)
  real        all real
  real_edges  real timing for the first and last word only
  real_cons   real timing for consonant sounds (+ the blank after each)
  real_vowels real timing for vowel sounds (+ the blank after each)
  real_gaps   real timing for blanks between words, punctuation and pauses only (no sound tokens)
Pitch is always predicted (sampled on the resulting timing). Whisper large-v3 WER per variant.

  python hybrid_eval.py runs/hybrid --takes 2
"""
import argparse, json, math, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, torch, soundfile as sf, librosa, jiwer
from pathlib import Path
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False
from ttsnet.audio import Features
from ttsnet.text import intersperse, PUNCT, SYMBOLS, SYMBOL_TO_ID
from ttsnet.context import expand
from ttsnet.mas import maximum_path

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--model", default="runs/hutao2_fma/polished.pt")
ap.add_argument("--takes", type=int, default=2)
a = ap.parse_args()
dev = "cuda"
FT = Path("F:/TTS/data/hutao_ft")
ctxd = torch.load(FT / "ctx.pt", weights_only=False)
text = dict(l.split("|", 1) for l in (FT / "text.tsv").read_text(encoding="utf-8").splitlines())
L = [l for l in (FT / "val.txt").read_text(encoding="utf-8").splitlines() if "/teacher/" in l]
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
NP = len(PUNCT); SPACE = SYMBOLS.index(" ")
MARKS = {SYMBOLS.index(c) for c in "ˈˌːˑ"}
VOWELS = {SYMBOLS.index(c) for c in "aeiouyæɑɐɒɔəɘɚɛɜɝɞɪʊʌɨʉøœɵɤɯʏᵻ" if c in SYMBOLS}
J = dict(dur_temp=0.7, f0_temp=0.85, fm_steps=32, dur_max=45, ac_temp=0.3,
         devoice=torch.LongTensor([SYMBOL_TO_ID[c] for c in "ptkfθsʃh"]))
ck = torch.load(a.model, map_location="cpu", weights_only=False)
cfg = ck["config"]; d = cfg["data"]
net, _, _ = build(cfg, ck["n_speakers"], dev); net.load_state_dict(ck["g"]); net.eval()
feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"])
VARS = ["pred", "real", "real_edges", "real_cons", "real_vowels", "real_gaps"]
for v in VARS:
    (a.out / v).mkdir(parents=True, exist_ok=True)


def masks(ids):
    n = len(ids)
    phone = [ids[i] > NP and ids[i] not in MARKS for i in range(n)]
    nxt_blank = lambda i: i + 1 < n and ids[i + 1] == 0
    m = {v: np.zeros(n, bool) for v in VARS}
    m["real"][:] = True
    for i in range(n):
        if phone[i]:
            k = "real_vowels" if ids[i] in VOWELS else "real_cons"
            m[k][i] = True
            if nxt_blank(i):
                m[k][i + 1] = True
    # words = runs between SPACE / punctuation; edges = first and last word's tokens
    words, cur = [], []
    for i, t in enumerate(ids):
        if t == SPACE or (0 < t <= NP):
            if any(phone[j] for j in cur): words.append(cur)
            cur = []
        else:
            cur.append(i)
    if any(phone[j] for j in cur): words.append(cur)
    for w in (words[0], words[-1]) if words else ():
        m["real_edges"][w] = True
    inword = np.zeros(n, bool)
    for w in words:
        inword[w[0]:w[-1] + 1] = True
    m["real_gaps"] = ~inword  # spaces, punctuation and the blanks around them
    return m


files = []
with torch.no_grad():
    for i, l in enumerate(L):
        wav, spk, ids_s, _ = l.split("|")
        ids = intersperse([int(t) for t in ids_s.split()])
        sid = torch.LongTensor([592]).to(dev); g = net._g(sid)
        y = torch.from_numpy(sf.read(wav, dtype="float32")[0])[None]
        spec = feats.linear(y).to(dev); T = spec.size(2)
        x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
        h, m_p, logs_p, x_mask = net.enc_p(x, xl, g=g)
        _, m_q, _, y_mask = net.enc_q(spec, torch.LongTensor([T]).to(dev), g=g)
        z_p = net.flow(m_q, y_mask, g=g)
        m_p, logs_p, z_p = m_p.float(), logs_p.float(), z_p.float()
        s = torch.exp(-2 * logs_p)
        neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
               + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s) + torch.matmul(z_p.transpose(1, 2), m_p * s)
               + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
        A = maximum_path(neg, (x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)).squeeze(1).float())
        w_real = A.sum(1)[0]  # [Tx]
        v_, ix = ctxd[wav]; c = expand(v_.float().numpy(), ix.long().numpy())[None].to(dev)
        M = masks(ids)
        for k in range(a.takes):
            for vn in VARS:
                wf = torch.where(torch.from_numpy(M[vn]).to(dev), w_real, torch.full_like(w_real, -1.0))[None, None]
                torch.manual_seed(1234 + 1000 * k + i)
                o = net.infer(x, xl, sid=sid, max_len=3000, ctx=c, w_force=None if vn == "pred" else wf, **J)[0, 0].float().cpu().numpy()
                f = a.out / vn / f"{i:03d}_t{k}.wav"
                sf.write(f, o, 24000)
                files.append((vn, i, k, str(f), norm(text[wav])))
        if i % 20 == 0:
            print(f"rendered line {i}/{len(L)}", flush=True)
del net; torch.cuda.empty_cache()
from faster_whisper import WhisperModel
wm = WhisperModel("large-v3", device=dev, compute_type="float16")
rows = []
for vn, i, k, f, ref in files:
    w = librosa.load(f, sr=16000)[0]
    hyp = norm(" ".join(s.text for s in wm.transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)[0]))
    rows.append({"v": vn, "line": i, "take": k, "ref": ref, "hyp": hyp, "wer": jiwer.wer(ref, hyp)})
json.dump(rows, open(a.out / "hybrid.json", "w"))
for vn in VARS:
    rs = [r for r in rows if r["v"] == vn]
    o40 = [r for r in rs if r["line"] < 40]; n60 = [r for r in rs if r["line"] >= 40]
    W = lambda xs: 100 * jiwer.wer([r["ref"] for r in xs], [r["hyp"] for r in xs])
    print(f"{vn:12s} old40 {W(o40):4.1f}%  new60 {W(n60):4.1f}%  all {W(rs):4.1f}%  bad takes {100 * np.mean([r['wer'] > 0 for r in rs]):.0f}%")
