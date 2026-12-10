#!/usr/bin/env bash
# Resumable LibriTTS-R download (ELDA mirror), extract, then delete the archive.
# Two subsets download in parallel to use the full link.
set -u
DEST=/f/TTS/data/libritts_r
ARCH=/f/TTS/data/archives
MIRROR=https://openslr.elda.org/resources/141
mkdir -p "$DEST" "$ARCH"

fetch() {
  local s=$1
  if [ -f "$DEST/.done_$s" ]; then echo "skip $s (done)"; return 0; fi
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    echo "[$(date +%T)] $s attempt $attempt"
    curl -sS -L -C - --retry 10 --retry-delay 15 --speed-limit 50000 --speed-time 120 \
         -A "voice-distill-research/0.1" -o "$ARCH/$s.tar.gz" "$MIRROR/$s.tar.gz" && break
    sleep 20
  done
  echo "[$(date +%T)] $s downloaded, extracting"
  if tar -xzf "$ARCH/$s.tar.gz" -C "$DEST"; then
    rm -f "$ARCH/$s.tar.gz"; touch "$DEST/.done_$s"
    echo "[$(date +%T)] $s DONE"
  else
    echo "[$(date +%T)] $s EXTRACT FAILED (archive kept for retry)"
  fi
}

( fetch dev_clean; fetch train_clean_100 ) &
fetch train_clean_360 &
wait
du -sh "$DEST"
echo "ALL FINISHED $(date +%T)"
