#!/bin/bash
# PLAN_predictors.md step 2: LibriTTS pretraining of fdp/fpp (+ restart on crash, max 3/hour), then the
# no-fine-tune check on the 100 Hu Tao test lines. Log: runs/pre_prosody/train.log, chain: runs/pre_prosody_chain.log
cd /f/TTS
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1
RUN=runs/pre_prosody; mkdir -p $RUN; crashes=()
echo "$(date '+%F %T') start pretrain" >> runs/pre_prosody_chain.log
while true; do
  venv/Scripts/python.exe -I pretrain_prosody.py --config configs/pre_prosody.json --run $RUN >> $RUN/train.log 2>&1
  code=$?; now=$(date +%s)
  if [ $code -eq 0 ]; then
    grep -q "STOP file seen" <(tail -3 $RUN/train.log) && { echo "$(date '+%F %T') stopped" >> runs/pre_prosody_chain.log; exit 0; }
    break
  fi
  recent=(); for t in "${crashes[@]}"; do [ $((now - t)) -lt 3600 ] && recent+=("$t"); done
  crashes=("${recent[@]}" "$now")
  echo "$(date '+%F %T') CRASH exit=$code (#${#crashes[@]} this hour)" >> runs/pre_prosody_chain.log
  [ ${#crashes[@]} -ge 3 ] && { echo "$(date '+%F %T') GAVE UP" >> runs/pre_prosody_chain.log; exit 1; }
  sleep 30
done
echo "$(date '+%F %T') pretrain done; check on Hu Tao test lines" >> runs/pre_prosody_chain.log
venv/Scripts/python.exe -I single_take_eval.py runs/pre_prosody_check --model $RUN/ckpt_60000.pt --takes 4 --devoice > runs/pre_prosody_check.log 2>&1
echo "$(date '+%F %T') ALLDONE" >> runs/pre_prosody_chain.log
