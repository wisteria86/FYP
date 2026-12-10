"""Phase 1 analysis of single_take_eval.py output: what differs between bad takes (Whisper word errors) and
good takes OF THE SAME LINE, and how often each failure detector fires.

  python analyze_takes.py runs/phase1/base/takes.jsonl
"""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

R = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
D = ["rushed_frac", "phones_per_s", "final_vowel_ms", "final_rise_st", "tail_ms", "tail_audible_ms", "mos", "sim"]

print(f"{len(R)} takes, {len({r['line'] for r in R})} lines; bad (any word error) = "
      f"{100 * np.mean([r['wer'] > 0 for r in R]):.0f}% of takes")
lines = {}
for r in R:
    lines.setdefault(r["line"], []).append(r)
mixed = {i: rs for i, rs in lines.items() if any(r["wer"] > 0 for r in rs) and any(r["wer"] == 0 for r in rs)}
always_bad = [i for i, rs in lines.items() if all(r["wer"] > 0 for r in rs)]
print(f"lines with good AND bad takes: {len(mixed)};  bad in every take: {len(always_bad)};  "
      f"clean in every take: {sum(all(r['wer'] == 0 for r in rs) for rs in lines.values())}")

print("\npaired, same line (bad take minus good take), mean over mixed lines:")
for d in D:
    diffs = []
    for rs in mixed.values():
        b = [r[d] for r in rs if r["wer"] > 0 and d in r]
        g = [r[d] for r in rs if r["wer"] == 0 and d in r]
        if b and g:
            diffs.append(np.mean(b) - np.mean(g))
    if diffs:
        diffs = np.array(diffs)
        print(f"  {d:16s} {diffs.mean():+8.3f}   (bad higher in {100 * np.mean(diffs > 0):3.0f}% of {len(diffs)} lines)")

print("\ndetector distributions over all takes (5 / 50 / 95 percentile):")
for d in D:
    v = np.array([r[d] for r in R if d in r])
    if len(v):
        print(f"  {d:16s} {np.percentile(v, 5):8.2f} {np.percentile(v, 50):8.2f} {np.percentile(v, 95):8.2f}")

flags = {"final rise > 3 st on '.' lines": lambda r: r.get("final_rise_st", 0) > 3,
         "final vowel > 300 ms": lambda r: r.get("final_vowel_ms", 0) > 300,
         "audible tail > 150 ms": lambda r: r.get("tail_audible_ms", 0) > 150,
         "rushed phones > 40%": lambda r: r.get("rushed_frac", 0) > 0.4}
print("\nflag rates (all takes / bad takes / good takes):")
for name, f in flags.items():
    a = np.mean([f(r) for r in R]); b = np.mean([f(r) for r in R if r["wer"] > 0]); g = np.mean([f(r) for r in R if r["wer"] == 0])
    print(f"  {name:32s} {100 * a:4.0f}% / {100 * b:4.0f}% / {100 * g:4.0f}%")

print("\nworst lines (mean WER over takes):")
for i, rs in sorted(lines.items(), key=lambda kv: -np.mean([r["wer"] for r in kv[1]]))[:8]:
    print(f"  {i:03d} {np.mean([r['wer'] for r in rs]):.2f}  REF: {rs[0]['ref']}")
    for r in rs:
        if r["wer"] > 0:
            print(f"        t{r['take']} wer {r['wer']:.2f} rushed {r.get('rushed_frac', 0):.2f} rate {r.get('phones_per_s', 0):.1f}: {r['hyp']}")
