#!/usr/bin/env bash
# Hu Tao trial fine-tune from the frozen pitch base.
#  - resumes from the newest checkpoint on every (re)start
#  - restarts automatically after a crash (non-zero exit), after 30 s
#  - gives up after 3 crashes within an hour (so a real bug cannot loop forever)
#  - a clean exit (STOP file or total_steps reached) ends the loop
# Stop safely with:  powershell -ExecutionPolicy Bypass -File F:\TTS\stop_hutao.ps1
cd /f/TTS
RUN=runs/hutao_trial
STATE=$RUN/supervisor.state
export TTS_CUDNN_BENCH=0 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
# Reclaim fragmented cached blocks before the 8 GB card fills and spills to system RAM.
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.7,max_split_size_mb:128

crashes=()
while true; do
  echo "running $(date '+%F %T')" > "$STATE"
  venv/Scripts/python.exe -I train.py --config configs/hutao_trial.json --run "$RUN" >> "$RUN/train.log" 2>&1
  code=$?
  now=$(date +%s)
  if [ "$code" -eq 0 ]; then
    echo "[supervisor] $(date '+%F %T') training exited cleanly" >> "$RUN/train.log"
    echo "clean-exit $(date '+%F %T')" > "$STATE"
    break
  fi
  recent=()
  for t in "${crashes[@]}"; do [ $((now - t)) -lt 3600 ] && recent+=("$t"); done
  crashes=("${recent[@]}" "$now")
  echo "[supervisor] $(date '+%F %T') CRASH exit=$code (#${#crashes[@]} this hour)" >> "$RUN/train.log"
  if [ "${#crashes[@]}" -ge 3 ]; then
    echo "[supervisor] $(date '+%F %T') 3 crashes within an hour: giving up" >> "$RUN/train.log"
    echo "gave-up $(date '+%F %T')" > "$STATE"
    break
  fi
  echo "restarting $(date '+%F %T') after exit=$code" > "$STATE"
  sleep 30
done
