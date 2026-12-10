"""Text -> phoneme IDs.

The symbol table is FIXED and versioned: the pretrained base and every
fine-tune must share it, so never reorder it. New symbols go at the end.

Non-verbal tokens (breath, laugh, sigh, pause) are reserved from day one so
fine-tunes can learn them without changing the embedding table's shape.
"""

import re
from typing import List

SYMBOLS_VERSION = 1

PAD = "_"
PUNCT = ';:,.!?¡¿—…"«»“” -\'()'
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
IPA = ("ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃ"
       "ˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘̩ᵻ")
# Non-verbal tokens, written in transcripts as <breath> etc.
SPECIAL = ["<breath>", "<laugh>", "<sigh>", "<pause>"]

SYMBOLS: List[str] = [PAD] + list(PUNCT) + list(LETTERS) + list(IPA) + SPECIAL
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
BLANK_ID = 0  # VITS intersperses this between symbols

_SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in SPECIAL) + ")")
_phonemizer = None


def _backend():
    global _phonemizer
    if _phonemizer is None:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        from phonemizer.backend import EspeakBackend
        _phonemizer = EspeakBackend("en-us", preserve_punctuation=True,
                                    with_stress=True)
    return _phonemizer


def phonemize(texts: List[str]) -> List[str]:
    """Batch phonemize, keeping <breath>-style tokens intact."""
    # Split out special tokens so espeak never sees them.
    parts_per_text = [_SPECIAL_RE.split(t) for t in texts]
    flat = [p for parts in parts_per_text for p in parts
            if p and p not in SPECIAL and p.strip()]
    phon = iter(_backend().phonemize(flat, strip=True, njobs=1)) if flat else iter(())
    out = []
    for parts in parts_per_text:
        pieces = []
        for p in parts:
            if not p:
                continue
            if p in SPECIAL:
                pieces.append(p)
            elif p.strip():
                pieces.append(next(phon))
        out.append(" ".join(pieces))
    return out


def to_ids(phonemes: str, unknown: dict = None) -> List[int]:
    ids, i = [], 0
    while i < len(phonemes):
        if phonemes[i] == "<":
            m = _SPECIAL_RE.match(phonemes, i)
            if m:
                ids.append(SYMBOL_TO_ID[m.group(0)])
                i = m.end()
                continue
        c = phonemes[i]
        if c in SYMBOL_TO_ID:
            ids.append(SYMBOL_TO_ID[c])
        elif unknown is not None:
            unknown[c] = unknown.get(c, 0) + 1
        i += 1
    return ids


def intersperse(ids: List[int], item: int = BLANK_ID) -> List[int]:
    out = [item] * (len(ids) * 2 + 1)
    out[1::2] = ids
    return out
