"""Render fixed test sentences during training so progress can be heard."""

from pathlib import Path

import soundfile as sf
import torch

from ttsnet.text import phonemize, to_ids, intersperse

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Could you tell me where the nearest train station is, please?",
    "I honestly didn't expect it to work on the very first try!",
    "Numbers like forty two and seven hundred should sound natural.",
]
SPEAKERS = [0, 100, 400, 800]


_WC = None


@torch.no_grad()
def render(net_g, cfg, out_dir: Path, device, speakers=SPEAKERS, sentences=SENTENCES):
    out_dir.mkdir(parents=True, exist_ok=True)
    net_g.eval()
    sr = cfg["data"]["sample_rate"]
    phons = phonemize(sentences)
    ctxs = [None] * len(phons)
    if getattr(net_g, "ctx_dim", 0):  # word meaning for the prosody predictors
        global _WC
        if _WC is None:
            from ttsnet.context import WordContext
            _WC = WordContext(device)
        ctxs = [c[None].to(device) for c in _WC.features(sentences, phons)]
    for si, spk in enumerate(speakers):
        if spk >= net_g.n_speakers:
            continue
        for ti, ph in enumerate(phons):
            ids = intersperse(to_ids(ph))
            x = torch.LongTensor([ids]).to(device)
            xl = torch.LongTensor([len(ids)]).to(device)
            sid = torch.LongTensor([spk]).to(device)
            torch.manual_seed(1234 + ti)  # same noise every eval, so steps compare by ear
            kw = {"ctx": ctxs[ti]} if ctxs[ti] is not None else {}
            o = net_g.infer(x, xl, sid=sid, noise_scale=0.667, length_scale=1.0, max_len=2000, **kw)
            sf.write(out_dir / f"spk{spk:04d}_s{ti}.wav", o[0, 0].float().cpu().numpy(), sr)
