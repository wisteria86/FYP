#!/usr/bin/env bash
# Hu Tao chain v2 (configs from make_hutao2.py). Each stage is supervised (resume + restart on crash,
# give up after 3 crashes/hour); a STOP file in the current run dir stops the chain cleanly.
# Done stages are skipped (their final checkpoint exists). Log: runs/hutao2_chain.log
cd /f/TTS
export TTS_CUDNN_BENCH=0 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.7,max_split_size_mb:128
stage() {  # $1 name, $2 script ; 0 = finished, 1 = stopped or gave up
  RUN=runs/hutao2_$1; CFG=configs/hutao2_$1.json; mkdir -p $RUN; crashes=()
  echo "$(date '+%F %T') start $1" >> runs/hutao2_chain.log
  while true; do
    echo "running $(date '+%F %T')" > $RUN/supervisor.state
    venv/Scripts/python.exe -I $2 --config $CFG --run $RUN >> $RUN/train.log 2>&1
    code=$?; now=$(date +%s)
    if [ $code -eq 0 ]; then
      echo "clean-exit $(date '+%F %T')" > $RUN/supervisor.state
      grep -q "STOP file seen" <(tail -3 $RUN/train.log) && { echo "$(date '+%F %T') stopped in $1" >> runs/hutao2_chain.log; return 1; }
      echo "$(date '+%F %T') done $1" >> runs/hutao2_chain.log; return 0
    fi
    recent=(); for t in "${crashes[@]}"; do [ $((now - t)) -lt 3600 ] && recent+=("$t"); done
    crashes=("${recent[@]}" "$now")
    echo "[supervisor] $(date '+%F %T') CRASH exit=$code (#${#crashes[@]} this hour)" >> $RUN/train.log
    [ ${#crashes[@]} -ge 3 ] && { echo "gave-up $(date '+%F %T')" > $RUN/supervisor.state; echo "$(date '+%F %T') GAVE UP in $1" >> runs/hutao2_chain.log; return 1; }
    sleep 30
  done
}
final() { python -c "import json;c=json.load(open('configs/hutao2_$1.json'));t=c.get('train',c);print(t['total_steps'])"; }
for st in ft_a ft_b dec prior; do
  [ -f runs/hutao2_$st/ckpt_$(final $st).pt ] || stage $st train.py || exit 0
done
[ -f runs/hutao2_fm/ckpt_7000.pt ] || stage fm train_prosody.py || exit 0
[ -f runs/hutao2_ctx/ckpt_6000.pt ] || stage ctx train_prosody.py || exit 0
[ -f runs/hutao2_fma/ckpt_20000.pt ] || stage fma train_acoustic.py || exit 0
echo "$(date '+%F %T') CHAIN DONE" >> runs/hutao2_chain.log
