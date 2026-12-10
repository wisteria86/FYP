"""Pool candidate sentences for the Hu Tao teacher set from LibriTTS-R transcripts.

Writes two plain-text pools for 01_build_corpus.py (phoneme-coverage selection):
  pool_dialogue.txt : quoted speech, questions and exclamations (conversational)
  pool_prose.txt    : ordinary narrative sentences
Only sentences of 4-25 words, ASCII letters, no digits (the teacher reads text as is).
"""
import glob
import re
from pathlib import Path

ROOT = Path("F:/TTS")
OUT = ROOT / "teacher"

dialogue, prose = set(), set()
for f in glob.iglob(str(ROOT / "data/libritts_r/LibriTTS_R/*/*/*/*.normalized.txt")):
    t = Path(f).read_text(encoding="utf-8", errors="ignore").strip()
    for q in re.findall(r'"([^"]{10,200})"', t):   # quoted speech
        q = q.strip(" ,")
        if q and q[-1] not in ".?!":
            q += "."
        dialogue.add(q)
    t2 = re.sub(r'"', "", t)
    for s in re.split(r"(?<=[.?!])\s+", t2):
        (dialogue if s.endswith(("?", "!")) else prose).add(s.strip())


def ok(s):
    n = len(s.split())
    return 4 <= n <= 25 and not re.search(r"[0-9]|[^\x20-\x7E]", s) and s[0].isupper()


for name, pool in (("pool_dialogue.txt", dialogue), ("pool_prose.txt", prose)):
    keep = sorted(s for s in pool if ok(s))
    (OUT / name).write_text("\n".join(keep) + "\n", encoding="utf-8")
    print(name, len(keep))
