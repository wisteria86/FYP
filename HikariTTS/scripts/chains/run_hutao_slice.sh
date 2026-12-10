#!/usr/bin/env bash
# Hu Tao prosody predictors retrained on the enlarged teacher data (everything else frozen).
# Resumes from its newest checkpoint, restarts after a crash, gives up after 3 in an hour.
# Stop safely:  powershell -ExecutionPolicy Bypass -File F:\TTS\stop_hutao_slice.ps1
cd /f/TTS
export TTS_CUDNN_BENCH=0 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.7,max_split_size_mb:128
RUN=runs/hutao_slice CFG=configs/hutao_slice.json crashes=()
mkdir -p $RUN
while true; do
  echo "running $(date '+%F %T')" > $RUN/supervisor.state
  venv/Scripts/python.exe -I train_prosody.py --config $CFG --run $RUN >> $RUN/train.log 2>&1
  code=$?; now=$(date +%s)
  if [ $code -eq 0 ]; then
    echo "[supervisor] $(date '+%F %T') training exited cleanly" >> $RUN/train.log
    echo "clean-exit $(date '+%F %T')" > $RUN/supervisor.state; exit 0
  fi
  recent=(); for t in "${crashes[@]}"; do [ $((now - t)) -lt 3600 ] && recent+=("$t"); done
  crashes=("${recent[@]}" "$now")
  echo "[supervisor] $(date '+%F %T') CRASH exit=$code (#${#crashes[@]} this hour)" >> $RUN/train.log
  if [ ${#crashes[@]} -ge 3 ]; then
    echo "[supervisor] $(date '+%F %T') 3 crashes within an hour: giving up" >> $RUN/train.log
    echo "gave-up $(date '+%F %T')" > $RUN/supervisor.state; exit 1
  fi
  sleep 30
done
