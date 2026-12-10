#!/usr/bin/env bash
# Parallel, resumable LibriTTS-R download from the Hugging Face mirror.
# Each shard: download (resumable) -> unpack to wav/txt -> delete shard.
set -u
REPO=https://huggingface.co/datasets/mythicinfinity/libritts_r/resolve/main
API=https://huggingface.co/api/datasets/mythicinfinity/libritts_r/tree/main/data
DEST=/f/TTS/data/libritts_r
SHARDS=/f/TTS/data/hf_shards
PY="/f/TTS/venv/Scripts/python.exe"
UA="voice-distill-research/0.1"
JOBS=${JOBS:-4}
mkdir -p "$DEST" "$SHARDS"

list=$(for s in dev.clean train.clean.100 train.clean.360; do
  curl -sS -A "$UA" "$API/$s" | "$PY" -I -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]"
done | tr -d '\r')
echo "[$(date +%T)] $(echo "$list" | wc -l) shards to fetch with $JOBS parallel jobs"

one() {
  rel=$1   # data/<subset>/<file>.parquet
  name=$(basename "$rel"); sub=$(basename "$(dirname "$rel")")
  done_mark="$DEST/.done_$name"
  [ -f "$done_mark" ] && return 0
  mkdir -p "$SHARDS/$sub"
  out="$SHARDS/$sub/$name"
  for attempt in 1 2 3 4 5 6 7 8; do
    curl -sS -L -C - --retry 10 --retry-delay 10 --speed-limit 30000 --speed-time 90 \
         -A "$UA" -o "$out" "$REPO/$rel" && break
    sleep 15
  done
  if "$PY" -I /f/TTS/unpack_hf_parquet.py "$out" "$DEST"; then
    touch "$done_mark"; echo "[$(date +%T)] ok $sub/$name"
  else
    echo "[$(date +%T)] FAILED $sub/$name"
  fi
}
export -f one; export DEST SHARDS PY UA REPO

echo "$list" | xargs -P "$JOBS" -I{} bash -c 'one "$@"' _ {}
du -sh "$DEST"
echo "ALL FINISHED $(date +%T)"
