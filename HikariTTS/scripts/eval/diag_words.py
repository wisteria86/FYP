"""Single-take check (PLAN_single_take.md): what do the words Whisper gets wrong have in common?

For every rendered take in runs/pref/data.pt (training lines, 4 takes each, live settings + devoice) compare,
word by word, the predicted timing (frames per token) and pitch draw with the clip's REAL timing (MAS) and
real pitch. Words are marked wrong when Whisper substituted or dropped them.

Main view is PAIRED: the same word of the same line, in takes where it was heard right vs takes where it was
wrong. That cancels "this word is just hard" and shows what the bad draw did differently.

  python diag_words.py [--data runs/pref/data.pt] [--out runs/pref/diag_words.jsonl]
"""
import argparse, json, math, re, sys
sys.stdout.reconfigure(encoding="utf-8")
from collections import defaultdict
import numpy as np, torch, soundfile as sf, jiwer
sys.path.insert(0, "F:/TTS")
from train import build
torch.backends.cudnn.benchmark = False
from ttsnet.audio import Features
from ttsnet.text import intersperse, PUNCT, SYMBOLS
from ttsnet.mas import maximum_path
from ttsnet.prosody_fm import interp_lf0

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="runs/pref/data.pt")
ap.add_argument("--model", default="runs/hutao2_fma/polished.pt")
ap.add_argument("--out", default="runs/pref/diag_words.jsonl")
a = ap.parse_args()
dev = "cuda"
N_PUNCT = len(PUNCT)
SPACE = SYMBOLS.index(" ")
MARKS = {SYMBOLS.index(c) for c in "ˈˌːˑ"}
VOWELS = {SYMBOLS.index(c) for c in "aeiouyæɑɐɒɔəɘɚɛɜɝɞɪʊʌɨʉøœɵɤɯʏᵻ" if c in SYMBOLS}
ST = 12 / math.log(2)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
FUNC = set("a an the of to in on at for and or but is are was were be been it its i you he she we they me him her "
           "us them my your his our their this that with as by from so not no do did does have has had will would "
           "can could shall should may might must just than then there here what who how when where why if".split())

ck = torch.load(a.model, map_location="cpu", weights_only=False)
cfg = ck["config"]; d = cfg["data"]
net, _, _ = build(cfg, ck["n_speakers"], dev)
net.load_state_dict(ck["g"]); net.eval().requires_grad_(False)
feats = Features(d["sample_rate"], d["n_fft"], d["hop_length"], d["n_mels"], d["fmin"], d["fmax"]).to(dev)


@torch.no_grad()
def real(r, ids):
    x = torch.LongTensor([ids]).to(dev); xl = torch.LongTensor([len(ids)]).to(dev)
    g = net._g(torch.LongTensor([592]).to(dev))
    h, m_p, logs_p, xm = net.enc_p(x, xl, g=g)
    m_p, logs_p, xm = m_p.float(), logs_p.float(), xm.float()
    y = torch.from_numpy(sf.read(r["path"], dtype="float32")[0])[None].to(dev)
    spec = feats.linear(y); T = spec.size(2)
    _, m_q, _, ym = net.enc_q(spec, torch.LongTensor([T]).to(dev), g=g)
    z_p = net.flow(m_q, ym, g=g).float(); ym = ym.float()
    s = torch.exp(-2 * logs_p)
    neg = (torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True)
           + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s) + torch.matmul(z_p.transpose(1, 2), m_p * s)
           + torch.sum(-0.5 * (m_p ** 2) * s, [1], keepdim=True))
    attn = maximum_path(neg, (xm.unsqueeze(2) * ym.unsqueeze(-1)).squeeze(1))
    w = attn.sum(1)[0].cpu().numpy()
    f0 = np.load(r["path"].replace(d["audio_root"], d["f0_root"])[:-4] + ".npy").astype(np.float32)
    f0 = np.pad(f0, (0, max(0, T - len(f0))))[:T]
    lf0 = interp_lf0(torch.from_numpy(f0)[None], torch.LongTensor([T]))[0].numpy()
    return w, lf0, f0 > 0


def words_of(ids):
    """Token index ranges of each word (between SPACE tokens / sentence ends), phones only counted inside."""
    out, cur = [], []
    for i, t in enumerate(ids):
        if t == SPACE:
            if cur: out.append(cur); cur = []
        elif t > N_PUNCT or t == 0:
            cur.append(i)
        elif cur:  # punctuation closes a word
            out.append(cur); cur = []
    if cur: out.append(cur)
    # drop leading/trailing blanks of each word; keep only words with a phone
    res = []
    for wd in out:
        ph = [i for i in wd if ids[i] > N_PUNCT and ids[i] not in MARKS]
        if ph:
            res.append((wd[0] if ids[wd[0]] != 0 else ph[0], ph[-1] + 1 if ph[-1] + 1 < len(ids) and ids[ph[-1] + 1] == 0 else ph[-1]))
    return res


def feats_word(ids, w, lf0, lo, hi, nxt):
    """Timing/pitch features of tokens lo..hi (inclusive) given frames w and a frame pitch track."""
    st = np.concatenate([[0], np.cumsum(w)])
    phones = [i for i in range(lo, hi + 1) if ids[i] > N_PUNCT and ids[i] not in MARKS]
    share = lambda i: w[i] + (w[i + 1] if i + 1 < len(ids) and ids[i + 1] == 0 else 0)
    cons = [i for i in phones if ids[i] not in VOWELS]
    vows = [i for i in phones if ids[i] in VOWELS]
    a0, a1 = int(st[lo]), int(st[hi + 1])
    seg = lf0[a0:a1] if a1 > a0 else np.zeros(1)
    gap = sum(w[j] for j in range(hi + 1, nxt)) if nxt is not None else 0  # space/punct/blank frames up to next word
    return {
        "frames": float(st[hi + 1] - st[lo]),
        "cons": float(sum(share(i) for i in cons)), "vow": float(sum(share(i) for i in vows)),
        "cons_min": float(min([share(i) for i in cons], default=np.nan)),
        "cons_le1": int(sum(share(i) <= 1 for i in cons)),
        "first_ph": float(share(phones[0])), "last_ph": float(share(phones[-1])),
        "gap_after": float(gap),
        "f0_mean": float(np.mean(seg)) if seg.size else np.nan,
        "f0_range": float(np.ptp(seg)) * ST if seg.size else np.nan,
        "f0_slope": float((seg[-1] - seg[0]) * ST) if seg.size > 1 else 0.0,
    }


recs = torch.load(a.data, weights_only=False)
rows, skipped = [], 0
for n, r in enumerate(recs):
    ids = intersperse([int(t) for t in r["ids"].split()])
    ref_words = norm(r["text"]).split()
    wr = words_of(ids)
    if len(wr) != len(ref_words):
        skipped += 1; continue
    w_r, lf0_r, vo_r = real(r, ids)
    for k, tk in enumerate(r["takes"]):
        wrong = set()
        if tk["wer"] > 0:
            for ch in jiwer.process_words(norm(r["text"]), tk["hyp"]).alignments[0]:
                if ch.type in ("substitute", "delete"):
                    wrong.update(range(ch.ref_start_idx, ch.ref_end_idx))
        w_p = tk["w"].numpy().astype(float)
        lf0_p = tk["lf0"].numpy()
        for j, (lo, hi) in enumerate(wr):
            nxt = wr[j + 1][0] if j + 1 < len(wr) else None
            fp = feats_word(ids, w_p, lf0_p, lo, hi, nxt)
            fr = feats_word(ids, w_r, lf0_r, lo, hi, nxt)
            rows.append({"line": n, "take": k, "word": j, "text": ref_words[j], "wrong": int(j in wrong),
                         "func": int(ref_words[j] in FUNC), "pos": "first" if j == 0 else "last" if j == len(wr) - 1 else "mid",
                         "n_ph": sum(1 for i in range(lo, hi + 1) if ids[i] > N_PUNCT and ids[i] not in MARKS),
                         **{f"p_{kk}": v for kk, v in fp.items()}, **{f"r_{kk}": v for kk, v in fr.items()}})
    if n % 250 == 0:
        print(f"{n}/{len(recs)} lines, {len(rows)} word-takes, skipped {skipped}", flush=True)

with open(a.out, "w", encoding="utf-8") as f:
    for x in rows:
        f.write(json.dumps(x) + "\n")
print(f"done: {len(rows)} word-takes from {len(recs) - skipped} lines (skipped {skipped} with word-count mismatch) -> {a.out}")
