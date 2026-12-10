"""Does espeak's pronunciation (our text->sounds step) cause word errors? (reports/TTS WER and mood tag control.md)

Compares espeak (as used in training) with misaki's US "gold" dictionary (Kokoro's G2P data, already installed in
the VoiceBot venv: no download) for every word of our Hu Tao training text, after mapping both to a coarse phone
set (no stress/length marks, flaps -> t/d, r-coloured vowels split, diphthong letters unified). Words whose coarse
spellings differ by > 1 edit (or > 25%) are "disagreements".

Then: are disagreement words over-represented among the words Whisper gets wrong in our current best single takes
(runs/dur_avg16ceil, 400 takes) and in the 1694-line training-take check (runs/pref/diag_words.jsonl)?
CPU only. Writes reports/g2p_audit.md and runs/g2p_audit.json.
"""
import json, re, sys
sys.stdout.reconfigure(encoding="utf-8")
from collections import Counter
from pathlib import Path
import jiwer
sys.path.insert(0, "F:/TTS")
from ttsnet.text import phonemize

ROOT = Path("F:/TTS")
GOLD = Path("C:/Users/pc/Documents/FYP/VoiceBot/.venv/Lib/site-packages/misaki/data/us_gold.json")
gold = {k.lower(): v for k, v in json.loads(GOLD.read_text(encoding="utf-8")).items() if isinstance(v, str)}
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()

# misaki shorthand -> IPA-ish (misaki README: A=eɪ I=aɪ W=aʊ Y=ɔɪ O=oʊ Q=əʊ ᵊ=ə)
MIS = {"A": "eɪ", "I": "aɪ", "W": "aʊ", "Y": "ɔɪ", "O": "oʊ", "Q": "oʊ", "ᵊ": "ə", "ɾ": "t", "ʤ": "dʒ", "ʧ": "tʃ"}
def coarse(p, mis=False):
    if mis:
        p = "".join(MIS.get(c, c) for c in p)
    p = re.sub(r"[ˈˌːˑ\- ]", "", p)
    for a, b in [("ɚ", "ə"), ("ɝ", "ɜ"), ("ɜɹ", "ɜ"), ("əɹ", "ə"), ("ᵻ", "ɪ"), ("ɐ", "ə"), ("ɾ", "t"), ("ɡ", "g"), ("r", "ɹ"), ("ɜ", "ə"),
                 ("ʌ", "ə"), ("ɑ", "a"), ("ɒ", "a"), ("ɔ", "a"), ("i", "i"), ("əl", "l"), ("ən", "n"), ("oʊ", "o"),
                 ("eɪ", "e"), ("ʊ", "u"), ("ɪ", "i"), ("ɛ", "e"), ("æ", "e")]:
        p = p.replace(a, b)
    return p

def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]

texts = [l.split("|", 1)[1] for l in (ROOT / "data/hutao_ft/text.tsv").read_text(encoding="utf-8").splitlines()]
freq = Counter(w for t in texts for w in norm(t).split())
vocab = sorted(w for w in freq if w in gold and re.fullmatch(r"[a-z']+", w) and w not in {"the", "a", "an", "to", "of"})  # weak forms
esp = dict(zip(vocab, phonemize(vocab)))
rows = []
for w in vocab:
    a, b = coarse(esp[w]), coarse(gold[w], mis=True)
    d = ed(a, b)
    rows.append({"word": w, "freq": freq[w], "espeak": esp[w], "gold": gold[w], "dist": d,
                 "disagree": d > 1 or (d > 0 and d / max(len(b), 1) > 0.25)})
dis = {r["word"] for r in rows if r["disagree"]}
cov = sum(freq[w] for w in vocab) / sum(freq.values())
print(f"training vocab {len(freq)}, in gold dict {len(vocab)} ({100 * cov:.1f}% of tokens); disagreements {len(dis)} "
      f"({100 * sum(freq[w] for w in dis) / sum(freq[w] for w in vocab):.1f}% of covered tokens)")

def wrong_words(pairs):
    tot, wrong = Counter(), Counter()
    for ref, hyp in pairs:
        rw = ref.split()
        bad = set()
        if ref != hyp:
            for ch in jiwer.process_words(ref, hyp).alignments[0]:
                if ch.type in ("substitute", "delete"):
                    bad.update(range(ch.ref_start_idx, ch.ref_end_idx))
        for i, w in enumerate(rw):
            tot[w] += 1; wrong[w] += i in bad
    return tot, wrong

res = {}
take_file = ROOT / "runs/dur_avg16ceil/takes.jsonl"
if take_file.exists():
    tk = [json.loads(l) for l in open(take_file, encoding="utf-8")]
    res["single takes (100 test lines x4, best setting)"] = wrong_words([(r["ref"], r["hyp"]) for r in tk])
dw = ROOT / "runs/pref/diag_words.jsonl"
if dw.exists():
    tot, wrong = Counter(), Counter()
    for l in open(dw, encoding="utf-8"):
        r = json.loads(l); tot[r["text"]] += 1; wrong[r["text"]] += r["wrong"]
    res["training-line takes (1181 lines x4, old setting)"] = (tot, wrong)

out = ["# Does espeak's pronunciation cause word errors?", "",
       f"Compared espeak with misaki's US gold dictionary (local, from the VoiceBot venv) on our training text: "
       f"{len(vocab)} of {len(freq)} word types are in the dictionary ({100 * cov:.1f}% of word tokens). "
       f"{len(dis)} word types disagree after coarse mapping "
       f"({100 * sum(freq[w] for w in dis) / sum(freq[w] for w in vocab):.1f}% of covered tokens).", ""]
summary = {}
for name, (tot, wrong) in res.items():
    dt = sum(tot[w] for w in tot if w in dis); dw_ = sum(wrong[w] for w in tot if w in dis)
    at = sum(tot[w] for w in tot if w in gold and w not in dis); aw = sum(wrong[w] for w in tot if w in gold and w not in dis)
    summary[name] = (dw_, dt, aw, at)
    out += [f"**{name}:** words espeak and the dictionary disagree on are wrong {100 * dw_ / max(dt, 1):.1f}% of the time "
            f"({dw_}/{dt}); words they agree on {100 * aw / max(at, 1):.1f}% ({aw}/{at}). "
            f"Share of all wrong words that are disagreement words: {100 * dw_ / max(dw_ + aw, 1):.0f}%.", ""]
    worst = sorted((w for w in tot if w in dis and wrong[w]), key=lambda w: -wrong[w])[:15]
    if worst:
        out += ["| word | wrong / seen | espeak | dictionary |", "|---|---|---|---|"]
        out += [f"| {w} | {wrong[w]}/{tot[w]} | {esp.get(w, '')} | {gold.get(w, '')} |" for w in worst] + [""]
top = sorted((r for r in rows if r["disagree"]), key=lambda r: -r["freq"])[:40]
out += ["## Most frequent disagreements in the training text", "", "| word | count | espeak | dictionary |", "|---|---|---|---|"]
out += [f"| {r['word']} | {r['freq']} | {r['espeak']} | {r['gold']} |" for r in top]
(ROOT / "reports/g2p_audit.md").write_text("\n".join(out) + "\n", encoding="utf-8")
json.dump({"rows": rows, "summary": summary}, open(ROOT / "runs/g2p_audit.json", "w", encoding="utf-8"), ensure_ascii=False)
for k, v in summary.items():
    print(k, f"disagree-words wrong {v[0]}/{v[1]}, agree-words wrong {v[2]}/{v[3]}")
