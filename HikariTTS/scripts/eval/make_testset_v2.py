"""Bigger held-out test set (reports/TTS WER and mood tag control.md, step 0): 600 sentences, dev 300 / test 300.

Source: the teacher sentence pools (LibriTTS-R transcripts, 4-25 words, no digits; same origin as the 100 current
test lines) minus every sentence used in any training/teacher list. Stratified for what fails today:
  interjection-led lines (oh, no, well, ah, hey, ...), lines with long words (>= 10 letters), short lines (<= 5 words),
  questions, exclamations, and ordinary lines. Fixed seed; CPU only (no model).
Writes data/testset_v2/{dev,test}.tsv  (id|text|stratum)

  python make_testset_v2.py
"""
import random, re, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

ROOT = Path("F:/TTS")
OUT = ROOT / "data/testset_v2"; OUT.mkdir(parents=True, exist_ok=True)
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()

used = set()
for p in ["data/hutao_ft/text.tsv", "data/hutao_ft/extra_text.tsv"]:
    f = ROOT / p
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            used.add(norm(l.split("|", 1)[-1]))
for p in ["teacher/lines.txt", "teacher/lines2.txt", "teacher/lessons.txt", "teacher/words.txt", "teacher/pilot_lines.txt"]:
    f = ROOT / p
    if f.exists():
        used.update(norm(l) for l in f.read_text(encoding="utf-8").splitlines())

# Only sentences whose every word is in a pronunciation dictionary (misaki US gold, local): names, dialect spellings
# ("somethin'", "t'ree") and rare words are mostly Whisper spelling noise, not speech errors (g2p_audit, 2026-12-10).
import json
GOLD = json.loads(Path("C:/Users/pc/Documents/FYP/VoiceBot/.venv/Lib/site-packages/misaki/data/us_gold.json").read_text(encoding="utf-8"))
GOLD = {k.lower() for k in GOLD}
indict = lambda w: w in GOLD or (w.endswith("'s") and w[:-2] in GOLD) or (w.endswith("s'") and w[:-1] in GOLD)
pool = []
for p, kind in [("teacher/pool_dialogue.txt", "dialogue"), ("teacher/pool_prose.txt", "prose")]:
    for l in (ROOT / p).read_text(encoding="utf-8").splitlines():
        t = l.strip()
        n = norm(t)
        w = n.split()
        if not (3 <= len(w) <= 22) or n in used or not re.fullmatch(r"[A-Za-z0-9 ,.;:!?'\-]+", t):
            continue
        if t[0].islower() or "  " in t or t.count("'") > 3:
            continue
        if not all(indict(x) and not x.startswith("'") and not x.endswith("in'") for x in w):
            continue
        pool.append((t, kind, w))
print(f"pool after removing used/odd lines: {len(pool)}")

INTERJ = {"oh", "ah", "no", "well", "hey", "yes", "why", "aha", "alas", "hush", "hmm", "ay", "o", "eh", "ugh", "wow", "hello", "come"}
def stratum(t, w):
    if w[0] in INTERJ:
        return "interjection"
    if len(w) <= 5:
        return "short"
    if any(len(x) >= 10 for x in w):
        return "long_word"
    if t.endswith("?"):
        return "question"
    if t.endswith("!"):
        return "exclamation"
    return "plain"

QUOTA = {"interjection": 120, "long_word": 120, "short": 90, "question": 90, "exclamation": 60, "plain": 120}
rng = random.Random(20261210)
rng.shuffle(pool)
picked, seen_first = {k: [] for k in QUOTA}, set()
for t, kind, w in pool:
    s = stratum(t, w)
    key = " ".join(w[:3])  # avoid near-duplicate openings
    if len(picked[s]) < QUOTA[s] and key not in seen_first:
        picked[s].append(t); seen_first.add(key)
    if all(len(picked[k]) >= QUOTA[k] for k in QUOTA):
        break
rows = [(t, s) for s in QUOTA for t in picked[s]]
rng.shuffle(rows)
dev, test = rows[0::2], rows[1::2]
for name, rs in (("dev", dev), ("test", test)):
    (OUT / f"{name}.tsv").write_text("\n".join(f"{name}{i:03d}|{t}|{s}" for i, (t, s) in enumerate(rs)) + "\n", encoding="utf-8")
print({k: len(v) for k, v in picked.items()}, f"-> dev {len(dev)}, test {len(test)} in {OUT}")
print(f"words: dev {sum(len(t.split()) for t, _ in dev)}, test {sum(len(t.split()) for t, _ in test)}")
