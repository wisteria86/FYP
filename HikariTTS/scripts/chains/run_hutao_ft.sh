#!/usr/bin/env bash
# Hu Tao fine-tune (PLAN.md §7): stage A (speaker parts only), then stage B (all weights).
# Each stage resumes from its newest checkpoint, restarts after a crash, gives up after 3 in an hour.
# Stop safely:  powershell -ExecutionPolicy Bypass -File F:\TTS\stop_hutao_ft.ps1
cd /f/TTS
export TTS_CUDNN_BENCH=0 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.7,max_split_size_mb:128
stage() {  # $1 run dir, $2 config ; returns 0 on clean finish, 1 if stopped/gave up
  local RUN=$1 CFG=$2 crashes=() code now recent
  mkdir -p $RUN
  while true; do
    echo "running $(date '+%F %T')" > $RUN/supervisor.state
    venv/Scripts/python.exe -I train.py --config $CFG --run $RUN >> $RUN/train.log 2>&1
    code=$?; now=$(date +%s)
    if [ $code -eq 0 ]; then
      echo "[supervisor] $(date '+%F %T') training exited cleanly" >> $RUN/train.log
      echo "clean-exit $(date '+%F %T')" > $RUN/supervisor.state
      grep -q "STOP file seen" <(tail -3 $RUN/train.log) && return 1
      return 0
    fi
    recent=(); for t in "${crashes[@]}"; do [ $((now - t)) -lt 3600 ] && recent+=("$t"); done
    crashes=("${recent[@]}" "$now")
    echo "[supervisor] $(date '+%F %T') CRASH exit=$code (#${#crashes[@]} this hour)" >> $RUN/train.log
    if [ ${#crashes[@]} -ge 3 ]; then
      echo "[supervisor] $(date '+%F %T') 3 crashes within an hour: giving up" >> $RUN/train.log
      echo "gave-up $(date '+%F %T')" > $RUN/supervisor.state; return 1
    fi
    sleep 30
  done
}
if [ ! -f runs/hutao_ft_a/ckpt_111300.pt ]; then
  stage runs/hutao_ft_a configs/hutao_ft_a.json || exit 0
fi
stage runs/hutao_ft_b configs/hutao_ft_b.json
