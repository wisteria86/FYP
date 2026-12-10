"""Sort her real clips (data/hutao/wav, 91 clips) into mood candidates for the mood-tag plan
(reports/TTS WER and mood tag control.md). CPU only, light: librosa YIN pitch, RMS loudness, spectral tilt.

Per clip: voiced share, loudness (dBFS, active frames), pitch median and range, tilt (1-4 kHz vs <1 kHz),
speaking rate (words/s), text cues (laughs, sighs, exclamations). A rule proposes moods; the user's ears decide.
Writes reports/mood_candidates.md (table sorted by proposed mood) and runs/mood_candidates.json.

  python mood_candidates.py
"""
import json, re, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, soundfile as sf, librosa

ROOT = Path("F:/TTS")
text = {}
for l in (ROOT / "data/hutao_ft/text.tsv").read_text(encoding="utf-8").splitlines():
    p, t = l.split("|", 1)
    text[Path(p).name] = t
meta = {Path(x["file"]).stem: x for x in json.loads((ROOT / "hutao_voices/dataset.json").read_text(encoding="utf-8"))
        if x["language"] == "english"}

rows = []
for f in sorted((ROOT / "data/hutao/wav").glob("*.wav")):
    y, sr = sf.read(f, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    f0 = librosa.yin(y, fmin=120, fmax=900, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-6)
    act = db > db.max() - 35
    n = min(len(f0), len(act))
    f0, act, db = f0[:n], act[:n], db[:n]
    # YIN always returns a value; call a frame voiced if its periodicity is plausible: stable vs neighbours
    stable = np.abs(np.diff(np.log(f0), prepend=np.log(f0[0]))) < 0.06
    voiced = act & stable
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=1024)
    tilt = float(S[(fr > 1000) & (fr < 4000)].sum() / max(S[fr < 1000].sum(), 1e-9))
    t = text.get(f.name) or ""
    if not t:  # multi-take combat entries: transcript is a run of "Media:...ogg" / URLs, often without words
        raw = meta.get(f.stem.rsplit("_", 1)[0], {}).get("transcript") or meta.get(f.stem, {}).get("transcript") or ""
        t = re.sub(r"\s+", " ", re.sub(r"Media:.*?\.ogg|https?://\S+", " ", raw)).strip()
        t = "" if len(t) > 60 else t  # a whole section's lines, not this clip's
    words = len(re.findall(r"[A-Za-z']+", t))
    dur = len(y) / sr
    fv = f0[voiced]
    st = 12 * np.log2(fv / np.median(fv)) if fv.size > 5 else np.zeros(1)
    rows.append({"file": f.name, "title": meta.get(f.stem, {}).get("title", ""), "text": t, "dur_s": round(dur, 2),
                 "voiced": round(float(voiced.sum() / max(act.sum(), 1)), 2),
                 "loud_db": round(float(np.percentile(db[act], 90)), 1),
                 "f0_med": round(float(np.median(fv)), 0) if fv.size > 5 else 0,
                 "f0_range_st": round(float(np.percentile(st, 95) - np.percentile(st, 5)), 1),
                 "tilt": round(tilt, 3), "wps": round(words / dur, 2) if dur else 0,
                 "laugh": bool(re.search(r"<laugh>|\bhe+(-| )?he+\b|\bha+(-| )?ha+\b|hehe|hee-hee|ahaha", t, re.I)),
                 "sigh": bool(re.search(r"<sigh>|\bsigh\b|\*sigh", t, re.I)),
                 "excl": t.count("!")})

loud = np.array([r["loud_db"] for r in rows]); f0m = np.array([r["f0_med"] for r in rows]); tl = np.array([r["tilt"] for r in rows])
qL, qF, qT = np.percentile(loud, 75), np.percentile(f0m[f0m > 0], 75), np.percentile(tl, 75)
lowL, lowF = np.percentile(loud, 25), np.percentile(f0m[f0m > 0], 25)
SAD = re.compile(r"\b(sad|miss|gone|lonely|sorry|bummer|tired|sleep|rest|death|die|pass(ed)? away|my time|farewell|alone)\b", re.I)
ANGRY = re.compile(r"\b(quit it|stop|enough|how dare|don't come|get away|ugh)\b", re.I)
for r in rows:
    tags = []
    if r["voiced"] < 0.35 and r["loud_db"] < lowL:
        tags.append("whisper?")
    hi = (r["loud_db"] >= qL) + (r["f0_med"] >= qF) + (r["tilt"] >= qT)
    if r["loud_db"] >= qL and (r["f0_med"] >= np.median(f0m) or r["tilt"] >= np.median(tl)) and r["dur_s"] < 2.5:
        tags.append("shout")
    if r["laugh"] and (r["f0_range_st"] > 10 or hi >= 2):
        tags.append("insane?")
    elif r["laugh"] or (r["excl"] and r["f0_med"] >= np.median(f0m)):
        tags.append("happy")
    if ANGRY.search(r["text"]):
        tags.append("angry")
    if r["sigh"] or SAD.search(r["text"]) or (r["f0_med"] and r["f0_med"] <= lowF and r["loud_db"] <= np.median(loud)):
        tags.append("sad")
    r["proposed"] = tags or ["neutral"]

order = ["shout", "angry", "insane?", "happy", "sad", "whisper?", "neutral"]
rows.sort(key=lambda r: (min(order.index(t) for t in r["proposed"]), -r["loud_db"]))
json.dump(rows, open(ROOT / "runs/mood_candidates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
cnt = {k: sum(k in r["proposed"] for r in rows) for k in order}
lines = ["# Mood candidates among her real clips (proposed by rule — please confirm by ear)", "",
         f"{len(rows)} clips in `data/hutao/wav`. Proposed counts: " + ", ".join(f"{k} {v}" for k, v in cnt.items()), "",
         "Columns: voiced = share of active frames with pitch; loud = 90th-percentile level (dBFS); pitch = median Hz;",
         "range = pitch range in semitones; tilt = 1-4 kHz vs <1 kHz energy (brightness/effort); wps = words per second.", "",
         "| proposed | file | text | dur | voiced | loud | pitch | range | tilt | wps |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    t = r["text"].replace("|", "/")
    t = t if len(t) <= 70 else t[:67] + "..."
    lines.append(f"| {', '.join(r['proposed'])} | {r['file']} | {t} | {r['dur_s']} | {r['voiced']} | {r['loud_db']} | "
                 f"{r['f0_med']:.0f} | {r['f0_range_st']} | {r['tilt']} | {r['wps']} |")
(ROOT / "reports/mood_candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("proposed:", cnt)
