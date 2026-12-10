#!/usr/bin/env python3
"""
Clean the scraped Hu Tao English voice-over metadata and shortlist reference
clips for the Qwen3-TTS teacher.

The scraper leaked the wiki "Media:<file>.ogg" link text onto the front of most
transcripts, and left some entries with no transcript at all. This fixes both,
attaches real durations via ffprobe, and ranks clips by how usable they are as a
zero-shot cloning reference.

Usage:
    python prep_refs.py                      # writes clips.csv + refs/ wavs
    python prep_refs.py --no-convert         # metadata only
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIO = ROOT / "hutao_voices" / "english"

# "Media:VO_Hu Tao Chat - Customers.ogg One client, ..." -> "One client, ..."
# Filenames contain spaces, so match non-greedily up to the first ".ogg".
LEAK = re.compile(r"^\s*Media:.*?\.ogg\s*", re.IGNORECASE)
# Wiki emphasis and links, in case any survived the scrape.
MARKUP = re.compile(r"\[\[([^\]|]*\|)?([^\]]*)\]\]")
# Non-verbal stage directions: *sigh*, (laughs), [sigh]
NONVERBAL = re.compile(r"[*(\[][^*)\]]{0,30}[*)\]]")


def clean(text: str) -> str:
    if not text:
        return ""
    t = LEAK.sub("", text)
    t = MARKUP.sub(r"\2", t)
    t = t.replace("'''", "").replace("''", "")
    return re.sub(r"\s+", " ", t).strip()


def duration(path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=True).stdout.strip()
        return float(out)
    except Exception:
        return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=ROOT / "path.json")
    ap.add_argument("--out", type=Path, default=ROOT / "clips.csv")
    ap.add_argument("--refdir", type=Path, default=ROOT / "refs")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--no-convert", action="store_true")
    a = ap.parse_args()

    data = json.loads(a.json.read_text(encoding="utf-8"))
    rows = []
    for e in data:
        if e.get("language") != "english":
            continue
        wav = AUDIO / e["file"].replace("/", "_")
        if not wav.exists():
            continue
        text = clean(e.get("transcript") or "")
        section = (e.get("section") or "").replace("[]", "")
        dur = duration(wav)
        rows.append({
            "file": wav.name,
            "section": section,
            "title": e.get("title") or "",
            "duration": round(dur, 2),
            "text": text,
            "has_text": bool(text),
            "nonverbal": bool(NONVERBAL.search(text)),
        })

    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # A good cloning reference is clean, calm, 5-14 s, with an exact transcript
    # and no stage directions. Prefer longer clips inside that window.
    cands = [r for r in rows
             if r["section"] == "Story" and r["has_text"] and not r["nonverbal"]
             and 5.0 <= r["duration"] <= 14.0]
    cands.sort(key=lambda r: -r["duration"])

    total = sum(r["duration"] for r in rows)
    story = sum(r["duration"] for r in rows if r["section"] == "Story")
    print(f"clips            {len(rows)}  ({total/60:.1f} min total, "
          f"{story/60:.1f} min Story)")
    print(f"missing text     {sum(1 for r in rows if not r['has_text'])}")
    print(f"has stage dirs   {sum(1 for r in rows if r['nonverbal'])}")
    print(f"ref candidates   {len(cands)}  (Story, 5-14 s, clean text)")
    print(f"wrote            {a.out}")

    if a.no_convert:
        return 0

    a.refdir.mkdir(exist_ok=True)
    print(f"\ntop {a.top} reference candidates -> {a.refdir}")
    manifest = []
    for i, r in enumerate(cands[: a.top], 1):
        dest = a.refdir / f"ref{i:02d}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(AUDIO / r["file"]),
             "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dest)],
            check=True)
        manifest.append({"ref": dest.name, "source": r["file"],
                         "title": r["title"], "duration": r["duration"],
                         "text": r["text"]})
        print(f"  {dest.name}  {r['duration']:5.2f}s  {r['title']}")
    (a.refdir / "refs.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ntranscripts in {a.refdir / 'refs.json'} - check each by ear "
          f"before using it as ref_text")
    return 0


if __name__ == "__main__":
    sys.exit(main())
