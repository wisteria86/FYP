"""Checkpoint test for the base model. Runs on the GPU while training is paused (test_base_ckpts.sh).

  python eval_base.py runs/base_f0/ckpt_125000.pt
Speaks 20 fixed LibriTTS sentences (seen speakers, several opening with k/t/p) from text and
scores them: UTMOSv2 naturalness and Whisper word errors. The real recordings are scored once
(cached). Appends a row to runs/base_f0/checkpoint_tests.tsv and flags a regression against the
best row so far. Clips go to runs/base_f0/tests/<step>/.
"""
import os
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("UTMOSV2_CHACHE", "F:/TTS/.cache/utmosv2")
os.environ.setdefault("HF_HOME", "F:/TTS/.cache/hf")
import numpy as np
import soundfile as sf
import torch

ROOT = Path("F:/TTS")
sys.path.insert(0, str(ROOT))
from train import build  # noqa: E402
from ttsnet.text import intersperse, SYMBOLS  # noqa: E402

torch.set_num_threads(4)
DEV = os.environ.get("EVAL_DEVICE", "cuda")  # GPU while training is paused; "cpu" also works
RUN = ROOT / os.environ.get("EVAL_RUN", "runs/base_f0")  # runs/base_dec: the decoder-only stage
TESTS = RUN / "tests"
REAL = ROOT / "runs/base_f0/tests/real"  # shared cache of the real recordings
TSV = RUN / "checkpoint_tests.tsv"
SEEDS = 3


def sentences():
    rows = [l.split("|") for l in (ROOT / "data/filelists/libritts_val_seen.txt").read_text(encoding="utf-8").splitlines()]
    hard = [r for r in rows if SYMBOLS[int(r[2].split()[0])] in "ktp"][:8]
    rest = [r for r in rows if r not in hard][::max(1, len(rows) // 12)][:12]
    return hard + rest


def text_of(wav):
    t = Path(wav).with_suffix(".normalized.txt")
    return t.read_text(encoding="utf-8").strip() if t.exists() else None


_M = {}


def score(folder, texts):
    """UTMOSv2 + Whisper; the models are loaded once per process (they were reloaded per seed)."""
    import utmosv2
    from faster_whisper import WhisperModel
    import jiwer
    import librosa
    if not _M:
        _M["mos"] = utmosv2.create_model(pretrained=True, device=DEV)
        _M["asr"] = WhisperModel("large-v3", device=DEV, compute_type="float16" if DEV == "cuda" else "int8", cpu_threads=4)
    r = _M["mos"].predict(input_dir=str(folder), device=DEV, num_workers=0, verbose=False)
    mos = float(np.mean([x["predicted_mos"] for x in r]))
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()
    R, H = [], []
    for i, t in enumerate(texts):
        if not t:
            continue
        w, _ = librosa.load(folder / f"{i:02d}.wav", sr=16000)
        segs, _ = _M["asr"].transcribe(w, language="en", beam_size=5, condition_on_previous_text=False)
        H.append(norm(" ".join(s.text for s in segs))); R.append(norm(t))
    return mos, 100 * jiwer.wer(R, H)


def main():
    ckp = ROOT / sys.argv[1]
    rows = sentences()
    texts = [text_of(r[0]) for r in rows]
    real = REAL
    if not (real / "score.txt").exists():
        real.mkdir(parents=True, exist_ok=True)
        import librosa
        for i, r in enumerate(rows):
            y, sr = sf.read(r[0], dtype="float32")
            sf.write(real / f"{i:02d}.wav", librosa.resample(y, orig_sr=sr, target_sr=24000) if sr != 24000 else y, 24000)
        mos, wer = score(real, texts)
        (real / "score.txt").write_text(f"{mos:.3f}\t{wer:.2f}\n")
    rmos, rwer = map(float, (real / "score.txt").read_text().split())

    ck = torch.load(ckp, map_location="cpu", weights_only=False)
    step = ck["step"]; d = ck["config"]["data"]
    net, _, _ = build(ck["config"], ck["n_speakers"], DEV)
    net.load_state_dict(ck["g"], strict=False); net.eval()
    del ck
    # 3 seeds: one 20-clip run swings ~0.2 in naturalness, too noisy to flag on (seen at 125k)
    outs = []
    for k in range(SEEDS):
        out = TESTS / f"{step:07d}" / f"seed{k}"; out.mkdir(parents=True, exist_ok=True); outs.append(out)
        with torch.no_grad():
            for i, r in enumerate(rows):
                ids = intersperse([int(t) for t in r[2].split()])
                x = torch.LongTensor([ids]).to(DEV); xl = torch.LongTensor([len(ids)]).to(DEV)
                torch.manual_seed(1000 * k + i)
                o = net.infer(x, xl, sid=torch.LongTensor([int(r[1])]).to(DEV), max_len=3000)[0, 0].float().cpu().numpy()
                sf.write(out / f"{i:02d}.wav", o, 24000)
    # decoder ceiling: rebuild the real recordings from their posterior latent (no text path)
    import pyworld
    from ttsnet.audio import Features
    reb = TESTS / f"{step:07d}" / "rebuild"; reb.mkdir(parents=True, exist_ok=True)
    feats = Features(24000, d["n_fft"], 256, d["n_mels"], d["fmin"], d["fmax"]).to(DEV)
    with torch.no_grad():
        for i, r in enumerate(rows):
            y, _ = sf.read(real / f"{i:02d}.wav", dtype="float32")
            g = net._g(torch.LongTensor([int(r[1])]).to(DEV))
            spec = feats.linear(torch.from_numpy(y)[None].to(DEV)); T = spec.size(2)
            _, m_q, _, _ = net.enc_q(spec, torch.LongTensor([T]).to(DEV), g=g)
            kw = {}
            if getattr(net, "src", None) is not None:
                f0, _ = pyworld.dio(y.astype(np.float64), 24000, frame_period=256 / 24)
                f0 = torch.nn.functional.pad(torch.from_numpy(f0.astype(np.float32)), (0, max(0, T - len(f0))))[:T]
                kw["src"] = net.src(f0[None].to(DEV))
            sf.write(reb / f"{i:02d}.wav", net.dec(m_q, g=g, **kw)[0, 0].float().cpu().numpy(), 24000)
    del net
    sc = [score(o, texts) for o in outs]
    mos = float(np.mean([a for a, _ in sc])); wer = float(np.mean([b for _, b in sc]))
    rebuild = float(np.mean([x["predicted_mos"] for x in _M["mos"].predict(input_dir=str(reb), device=DEV, num_workers=0, verbose=False)]))

    prev = [l.split("\t") for l in TSV.read_text().splitlines()[1:]] if TSV.exists() else []
    flag = ""
    if prev:
        best_mos = max(float(p[1]) for p in prev); best_wer = min(float(p[2]) for p in prev)
        if mos < best_mos - 0.15:
            flag += f"NATURALNESS DROP (best {best_mos:.2f}) "
        if wer > best_wer + 3:
            flag += f"WORD ERRORS UP (best {best_wer:.1f}%) "
    if not TSV.exists():
        TSV.write_text("step\tutmos\twer\treal_utmos\treal_wer\tflag\trebuild\n")
    with open(TSV, "a") as f:
        f.write(f"{step}\t{mos:.3f}\t{wer:.2f}\t{rmos:.3f}\t{rwer:.2f}\t{flag.strip()}\t{rebuild:.3f}\n")
    print(f"step {step}: naturalness {mos:.2f} (real {rmos:.2f}), word errors {wer:.1f}% (real {rwer:.1f}%), "
          f"rebuild {rebuild:.2f} {flag}", flush=True)


if __name__ == "__main__":
    main()
