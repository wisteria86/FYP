"""Pick the teacher prompt list: half conversational, half prose, chosen greedily for
phoneme-bigram coverage using the same espeak phonemizer the student trains with.

  python select_lines.py --num 3000 --out lines.txt
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "F:/TTS")
from ttsnet.text import phonemize  # noqa: E402

HERE = Path(__file__).parent


def greedy(sents, phons, k):
    seen, chosen = Counter(), []
    grams = [{p[i:i + 2] for i in range(len(p) - 1)} for p in phons]
    left = list(range(len(sents)))
    while left and len(chosen) < k:
        # score = new bigrams per word, so long sentences do not win by length alone
        best = max(left[:4000], key=lambda i: sum(1 for g in grams[i] if seen[g] < 3)
                   / max(4, len(sents[i].split())))
        chosen.append(best)
        left.remove(best)
        for g in grams[best]:
            seen[g] += 1
        if len(chosen) % 200 == 0:
            random.shuffle(left)  # keep the candidate window fresh
    return [sents[i] for i in chosen], len(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=3000)
    ap.add_argument("--pool", type=int, default=12000)
    ap.add_argument("--out", type=Path, default=HERE / "lines.txt")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="line lists already used")
    a = ap.parse_args()
    used = {l.strip() for f in a.exclude for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    rng = random.Random(0)
    out = []
    for name in ("pool_dialogue.txt", "pool_prose.txt"):
        sents = (HERE / name).read_text(encoding="utf-8").split("\n")
        sents = [s for s in sents if s and s not in used]
        rng.shuffle(sents)
        sents = sents[: a.pool]
        phons = phonemize(sents)
        pick, cov = greedy(sents, phons, a.num // 2)
        print(f"{name}: {len(pick)} lines, {cov} phoneme bigrams covered", flush=True)
        out += pick
    rng.shuffle(out)
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    words = sum(len(s.split()) for s in out)
    print(f"{len(out)} lines, {words} words (~{words / 2.6 / 3600:.1f} h of speech at 2.6 words/s)")


if __name__ == "__main__":
    main()
