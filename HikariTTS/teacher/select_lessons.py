"""Targeted teacher lessons: sentences aimed at where the student goes weak.

  1. opening with a short word ("Could he...", "Who is...", "The..."), above all one that starts
     with a voiceless sound (k, t, p, f, s, h, wh), the "could" -> "hi hi" case
  2. questions
  3. short sentences dense in small words ("is it", "would you", "could have")
Excludes every line already used or queued.

  python select_lessons.py --num 2000 --exclude lines.txt lines2.txt pilot_lines.txt --out lessons.txt
"""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
OPENERS = ("could would should who what did do does is are can will was were has have had how why where when "
           "the to it he she they we i you this that there here so but if then perhaps tell take come keep put "
           "for from".split())
VOICELESS = set("could can come keep take tell to perhaps put for from so shall she should what who why where when "
                "how he here has have had this that there the then they".split())  # first sound unvoiced / weak
SMALL = set("a an the to of in on at is it he she we you i be do did could would should can will was were has have "
            "had not no so as or if his her its my me him us them that this".split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=2000)
    ap.add_argument("--exclude", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=HERE / "lessons.txt")
    a = ap.parse_args()
    used = {l.strip() for f in a.exclude for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    pool = []
    for name in ("pool_dialogue.txt", "pool_prose.txt"):
        pool += [s for s in (HERE / name).read_text(encoding="utf-8").split("\n") if s and s not in used]
    pool = list(dict.fromkeys(pool))
    rng = random.Random(1)
    rng.shuffle(pool)

    def first(s):
        return re.sub(r"[^a-z']", "", s.split()[0].lower())

    def small_ratio(s):
        w = [re.sub(r"[^a-z']", "", t.lower()) for t in s.split()]
        return sum(t in SMALL for t in w) / len(w)

    groups = {
        "short opener, voiceless start": [s for s in pool if first(s) in VOICELESS],
        "short opener, other": [s for s in pool if first(s) in OPENERS and first(s) not in VOICELESS],
        "question": [s for s in pool if s.endswith("?")],
        "short and dense in small words": [s for s in pool if len(s.split()) <= 8 and small_ratio(s) >= 0.5],
    }
    share = {"short opener, voiceless start": 0.40, "short opener, other": 0.15, "question": 0.25,
             "short and dense in small words": 0.20}
    out, seen, per_opener = [], set(), Counter()
    cap = max(20, a.num // 40)  # no single opening word may dominate
    for g, frac in share.items():
        want, got = int(a.num * frac), 0
        for s in groups[g]:
            if got >= want:
                break
            if s in seen or per_opener[first(s)] >= cap:
                continue
            out.append(s); seen.add(s); per_opener[first(s)] += 1; got += 1
        print(f"{g:32s} {got:5d} (pool {len(groups[g])})")
    rng.shuffle(out)
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    words = sum(len(s.split()) for s in out)
    print(f"{len(out)} lines, {words} words (~{words / 2.6 / 3600:.1f} h); top openers: "
          + ", ".join(f"{w} {n}" for w, n in per_opener.most_common(8)))


if __name__ == "__main__":
    main()
