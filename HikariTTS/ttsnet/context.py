"""Word-meaning features for the prosody predictors (PLAN.md row H).

A small pretrained language model (ELECTRA-small, 14M params, 256-dim) reads the sentence and
gives every word a vector that depends on the whole sentence: which word is the punchline,
which is a question, which is an aside. Each phoneme token then gets the vector of the word it
belongs to, so the timing and pitch predictors know *what* is being said, not just the sounds.

Word <-> phoneme alignment: espeak separates words with spaces, so the phoneme string splits
into chunks. Each text word is phonemized alone to learn how many chunks it makes ("25" ->
"twenty five" = 2). If the counts add up the mapping is exact; otherwise words are spread
proportionally over the chunks (rare: numbers or abbreviations phonemized differently in context).
"""
import os

import numpy as np
import torch

from .text import SYMBOL_TO_ID, phonemize, to_ids

LM = "google/electra-small-discriminator"
CTX_DIM = 256
SPACE_ID = SYMBOL_TO_ID[" "]


class WordContext:
    n_seen = n_exact = 0  # alignment stats: phoneme tokens seen / exactly matched

    def __init__(self, device="cpu"):
        os.environ.setdefault("HF_HOME", "F:/TTS/.cache/hf")
        from transformers import AutoModel, AutoTokenizer
        # Look in the TTS project's own cache first, even when a host app (e.g. the VoiceBot) set its own HF_HOME.
        cache = os.environ.get("HIKARI_TTS_HF_CACHE") or next(
            (c for c in ("F:/TTS/.cache/hf/hub", os.path.join(os.path.dirname(__file__), "..", ".cache", "hf", "hub"))
             if os.path.isdir(c)), None)
        self.tok = AutoTokenizer.from_pretrained(LM, cache_dir=cache)
        self.lm = AutoModel.from_pretrained(LM, cache_dir=cache).to(device).eval()
        self.device = device

    @torch.no_grad()
    def word_vectors(self, texts):
        """list of str -> list of [n_words, 256] float32 arrays (mean of the last 4 layers' subwords)."""
        out = []
        for t in texts:
            words = t.split()
            enc = self.tok(words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=256)
            hs = self.lm(**{k: v.to(self.device) for k, v in enc.items()}, output_hidden_states=True).hidden_states
            h = torch.stack(hs[-4:]).mean(0)[0].float().cpu().numpy()
            wid = enc.word_ids(0)
            v = np.zeros((len(words), CTX_DIM), np.float32); n = np.zeros(len(words))
            for j, w in enumerate(wid):
                if w is not None:
                    v[w] += h[j]; n[w] += 1
            out.append(v / np.maximum(n, 1)[:, None])
        return out

    @staticmethod
    def token_word_index(texts, phoneme_strings):
        """For each sentence: word index of every phoneme token (un-interspersed), int array.

        Each word is phonemized alone and the concatenation is aligned to the sentence's
        phonemes with a sequence matcher, so in-context merges ("in the" -> "ɪnðə") and number
        expansions still map every token to the right word. Unmatched tokens (spaces, changed
        vowels) take the word before them."""
        import difflib
        all_words = [t.split() for t in texts]
        flat = [w for ws in all_words for w in ws]
        per_word = phonemize(flat) if flat else []
        k = 0; res = []
        for ws, ph in zip(all_words, phoneme_strings):
            b, bw = [], []
            for wi, p in enumerate(per_word[k:k + len(ws)]):
                wid = [i for i in to_ids(p) if i != SPACE_ID]
                b += wid; bw += [wi] * len(wid)
            k += len(ws)
            a = to_ids(ph)
            idx = np.full(len(a), -1, np.int64)
            sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag in ("equal", "replace") and j2 > j1:
                    for q in range(i1, i2):
                        idx[q] = bw[min(j2 - 1, j1 + (q - i1) * (j2 - j1) // (i2 - i1))]
                if tag == "equal":
                    WordContext.n_exact += i2 - i1
            WordContext.n_seen += len(a)
            last = 0
            for q in range(len(a)):  # fill gaps from the left (leading gap: first word)
                if idx[q] < 0:
                    idx[q] = last
                last = idx[q]
            res.append(np.maximum.accumulate(idx))  # words never go backwards
        return res

    def features(self, texts, phoneme_strings):
        """-> list of [256, 2*T+1] float32 tensors aligned to intersperse(to_ids(ph))."""
        vecs = self.word_vectors(texts)
        idxs = self.token_word_index(texts, phoneme_strings)
        return [expand(v, i) for v, i in zip(vecs, idxs)]


def expand(vecs, idx):
    """word vectors [W, 256] + token word index [T] -> [256, 2T+1] for the interspersed sequence.
    Each blank takes the word of the token after it (the last blank: the token before)."""
    t = vecs[idx]  # [T, 256]
    inter = np.concatenate([np.repeat(t, 2, axis=0), t[-1:]], 0)  # (blank,tok0),(blank,tok1),...,blank
    return torch.from_numpy(inter.T.copy())
