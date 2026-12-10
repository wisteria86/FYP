"""Lines for the mood data set: 600 conversational sentences, the SAME lines read in every mood (so the tag, not the
words, carries the mood). From the teacher's dialogue pool (LibriTTS-R quotes), excluding every training/teacher line
and the 600-sentence test set; 4-16 words; every word in the US dictionary. Writes mood/mood_lines.txt."""
import json, random, re
from pathlib import Path
ROOT = Path("F:/TTS")
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
used = set()
for p in ["data/hutao_ft/text.tsv", "data/hutao_ft/extra_text.tsv"]:
    for l in (ROOT / p).read_text(encoding="utf-8").splitlines():
        used.add(norm(l.split("|", 1)[-1]))
for p in ["teacher/lines.txt", "teacher/lines2.txt", "teacher/lessons.txt", "teacher/words.txt", "mood/pilot_lines.txt"]:
    f = ROOT / p
    if f.exists():
        used.update(norm(l) for l in f.read_text(encoding="utf-8").splitlines())
for p in ["data/testset_v2/dev.tsv", "data/testset_v2/test.tsv"]:
    used.update(norm(l.split("|")[1]) for l in (ROOT / p).read_text(encoding="utf-8").splitlines())
GOLD = {k.lower() for k in json.loads(Path("C:/Users/pc/Documents/FYP/VoiceBot/.venv/Lib/site-packages/misaki/data/us_gold.json").read_text(encoding="utf-8"))}
ok = lambda w: w in GOLD or (w.endswith("'s") and w[:-2] in GOLD)
pool = []
for l in (ROOT / "teacher/pool_dialogue.txt").read_text(encoding="utf-8").splitlines():
    t = l.strip(); n = norm(t); w = n.split()
    if 4 <= len(w) <= 16 and n not in used and re.fullmatch(r"[A-Za-z ,.;:!?'\-]+", t) and t[0].isupper() \
            and t[-1] in ".!?" and all(ok(x) for x in w):
        pool.append(t)
random.Random(7).shuffle(pool)
seen, out = set(), []
for t in pool:
    k = " ".join(norm(t).split()[:3])
    if k not in seen:
        seen.add(k); out.append(t)
    if len(out) == 600:
        break
(ROOT / "mood/mood_lines.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print(len(pool), "candidates ->", len(out), "lines;", sum(t.endswith("?") for t in out), "questions,", sum(t.endswith("!") for t in out), "exclamations")
