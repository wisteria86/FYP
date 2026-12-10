"""PLAN_predictors.md step 1: word-context vectors + checks for LibriTTS-R (no Hu Tao data).

Writes data/libritts_ctx/ctx.pt: {wav_path: (word vectors [W, 256] float16, token->word index [T] int16)},
same format as data/hutao_ft/ctx.pt, for libritts_train / libritts_val / libritts_val_seen. Also writes
data/libritts_ctx/{train,val,val_seen}.txt: the filelist lines that have a transcript and a pitch track.

Differences from prep_context.py (speed, 135k clips): the sentence phonemes are rebuilt from the filelist ids
(no re-phonemizing; checked to round-trip), and single words are phonemized once each (cached).

  python prep_context_libritts.py
"""
import difflib, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "F:/TTS")
from ttsnet.context import WordContext
from ttsnet.text import phonemize, to_ids, SYMBOLS, SYMBOL_TO_ID

FL = Path("F:/TTS/data/filelists")
OUT = Path("F:/TTS/data/libritts_ctx"); OUT.mkdir(parents=True, exist_ok=True)
AUDIO, F0 = "F:/TTS/data/libritts_r", "F:/TTS/data/f0"
SPACE = SYMBOL_TO_ID[" "]

sets = {"train": "libritts_train.txt", "val": "libritts_val.txt", "val_seen": "libritts_val_seen.txt"}
rows = []  # (set, line, wav, text, ids)
for s, f in sets.items():
    kept = no_txt = no_f0 = 0
    good = []
    for l in (FL / f).read_text(encoding="utf-8").splitlines():
        wav, sid, ids, n = l.split("|")
        txt = Path(wav[:-4] + ".normalized.txt")
        if not txt.exists():
            no_txt += 1; continue
        if not Path(wav.replace(AUDIO, F0)[:-4] + ".npy").exists():
            no_f0 += 1; continue
        rows.append((s, wav, txt.read_text(encoding="utf-8").strip(), [int(i) for i in ids.split()]))
        good.append(l); kept += 1
    (OUT / f"{s}.txt").write_text("\n".join(good) + "\n", encoding="utf-8")
    print(f"{s}: kept {kept}, no transcript {no_txt}, no pitch track {no_f0}", flush=True)

# sentence phonemes from ids (round-trip check)
bad = 0
phons = []
for _, _, _, ids in rows:
    p = "".join(SYMBOLS[i] for i in ids)
    if to_ids(p) != ids:
        bad += 1
    phons.append(p)
print(f"ids -> phonemes round-trip failures: {bad}/{len(rows)}", flush=True)

# per-word phonemes, cached
t0 = time.time()
vocab = sorted({w for _, _, t, _ in rows for w in t.split()})
print(f"unique words {len(vocab)}; phonemizing...", flush=True)
wph = {}
B = 5000
for i in range(0, len(vocab), B):
    for w, p in zip(vocab[i:i + B], phonemize(vocab[i:i + B])):
        wph[w] = [j for j in to_ids(p) if j != SPACE]
print(f"words phonemized ({time.time() - t0:.0f}s)", flush=True)

exact = seen = 0


def word_index(text, ph):
    """Same alignment as WordContext.token_word_index, with cached word phonemes."""
    global exact, seen
    b, bw = [], []
    for wi, w in enumerate(text.split()):
        b += wph[w]; bw += [wi] * len(wph[w])
    a = to_ids(ph)
    idx = np.full(len(a), -1, np.int64)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("equal", "replace") and j2 > j1:
            for q in range(i1, i2):
                idx[q] = bw[min(j2 - 1, j1 + (q - i1) * (j2 - j1) // (i2 - i1))]
        if tag == "equal":
            exact += i2 - i1
    seen += len(a)
    last = 0
    for q in range(len(a)):
        if idx[q] < 0:
            idx[q] = last
        last = idx[q]
    return np.maximum.accumulate(idx)


wc = WordContext("cuda")
out = {}
t0 = time.time()
B = 128
for i in range(0, len(rows), B):
    chunk = rows[i:i + B]
    vecs = wc.word_vectors([t for _, _, t, _ in chunk])
    for (s, wav, t, ids), v, ph in zip(chunk, vecs, phons[i:i + B]):
        ix = word_index(t, ph)
        assert len(ix) == len(ids) and ix.max() < len(v)
        out[wav] = (torch.from_numpy(v.astype(np.float16)), torch.from_numpy(ix.astype(np.int16)))
    if (i // B) % 100 == 0:
        print(f"ctx {i + len(chunk)}/{len(rows)} ({time.time() - t0:.0f}s) exact {100 * exact / max(seen, 1):.1f}%", flush=True)
torch.save(out, OUT / "ctx.pt")
print(f"saved {len(out)} -> {OUT / 'ctx.pt'}; {100 * exact / seen:.1f}% of phoneme tokens matched a word exactly")
