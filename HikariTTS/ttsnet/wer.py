"""One frozen WER recipe for all future tests (reports/TTS WER and mood tag control.md, step 0).

- normalize(): Whisper's EnglishTextNormalizer (numbers, contractions, punctuation; from transformers, local) plus a
  British -> American spelling fold checked against a US pronunciation dictionary (harbouring -> harboring), because
  Whisper writes American spellings and LibriTTS-text references are often British. Applied to refs AND hyps.
- corpus_wer(refs, hyps): word-level corpus WER in %.
- bootstrap_ci(refs, hyps, groups): 95% interval by resampling SENTENCES (all takes of a sentence together).
- paired_bootstrap(refs, hyps_a, hyps_b, groups): interval of the WER difference B - A and P(B better), resampling
  the same sentences for both systems.
"""
import json
import re
from pathlib import Path

import jiwer
import numpy as np
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

_GOLD_PATH = Path("C:/Users/pc/Documents/FYP/VoiceBot/.venv/Lib/site-packages/misaki/data/us_gold.json")
_US = {k.lower() for k in json.loads(_GOLD_PATH.read_text(encoding="utf-8"))} if _GOLD_PATH.exists() else set()
_norm = EnglishTextNormalizer({})
_KEEP = {"our", "ours", "hour", "hours", "four", "pour", "your", "yours", "tour", "flour", "sour", "course", "source",
         "fence", "hence", "pence", "since", "wise", "rise", "raise", "praise", "noise", "poise", "choose",
         "promise", "otherwise", "precise", "concise", "expertise", "exercise", "surprise", "advise", "devise", "revise",
         "comprise", "compromise", "enterprise", "franchise", "merchandise", "despise", "disguise", "supervise",
         "televise", "improvise", "chastise"}
_SUF = "(s|ed|ing|ite|ites|able|ful|less|er|ers|ly)?"
_FOLDS = [("our" + _SUF + "$", "or"), ("is(e|ed|es|ing|ation|ations)$", "iz"), ("tre(s)?$", "ter"),
          ("ogue(s)?$", "og"), ("lled$", "led"), ("lling$", "ling")]


def _us(word):
    """Fold to the American spelling when that spelling (or its -or stem) is a known US word."""
    if not _US or word in _KEEP or len(word) < 5:
        return word
    for pat, head in _FOLDS:
        m = re.search(pat, word)
        if not m:
            continue
        tail = m.group(1) if m.groups() and m.group(1) else ""
        w2 = word[:m.start()] + head + tail
        stem = word[:m.start()] + head
        if w2 != word and (w2 in _US or stem in _US):
            return w2
    return word


def normalize(text):
    return " ".join(_us(w) for w in _norm(text).split())


def corpus_wer(refs, hyps):
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    return 100 * jiwer.wer([r for r, _ in pairs], [h for _, h in pairs])


def _counts(refs, hyps):
    err, n = [], []
    for r, h in zip(refs, hyps):
        o = jiwer.process_words(r, h) if r else None
        err.append(0 if o is None else o.substitutions + o.deletions + o.insertions)
        n.append(len(r.split()))
    return np.array(err, float), np.array(n, float)


def bootstrap_ci(refs, hyps, groups, n_boot=2000, seed=0):
    e, n = _counts(refs, hyps)
    g = np.asarray(groups); ug = np.unique(g)
    E = np.array([e[g == k].sum() for k in ug]); N = np.array([n[g == k].sum() for k in ug])
    rng = np.random.default_rng(seed)
    s = rng.integers(0, len(ug), (n_boot, len(ug)))
    w = 100 * E[s].sum(1) / N[s].sum(1)
    return 100 * E.sum() / N.sum(), np.percentile(w, 2.5), np.percentile(w, 97.5)


def paired_bootstrap(refs, hyps_a, hyps_b, groups, n_boot=2000, seed=0):
    ea, n = _counts(refs, hyps_a); eb, _ = _counts(refs, hyps_b)
    g = np.asarray(groups); ug = np.unique(g)
    A = np.array([ea[g == k].sum() for k in ug]); B = np.array([eb[g == k].sum() for k in ug])
    N = np.array([n[g == k].sum() for k in ug])
    rng = np.random.default_rng(seed)
    s = rng.integers(0, len(ug), (n_boot, len(ug)))
    d = 100 * (B[s].sum(1) - A[s].sum(1)) / N[s].sum(1)
    return {"diff": 100 * (B.sum() - A.sum()) / N.sum(), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
            "p_b_better": float((d < 0).mean())}
