#!/bin/bash
# PLAN_predictors.md step 3+4: Hu Tao fine-tune of the LibriTTS-pretrained predictors, then single-take test of
# the checkpoint with the best held-out timing+pitch loss and of the last one. Chain log: runs/ft_prosody_chain.log
cd /f/TTS
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1 TTS_CUDNN_BENCH=0
RUN=runs/ft_prosody; mkdir -p $RUN
echo "$(date '+%F %T') start fine-tune" >> runs/ft_prosody_chain.log
venv/Scripts/python.exe -I train_prosody.py --config configs/ft_prosody.json --run $RUN >> $RUN/train.log 2>&1 || { echo "$(date '+%F %T') CRASH" >> runs/ft_prosody_chain.log; exit 1; }
BEST=$(grep "^VAL" $RUN/train.log | sed -E 's/.*step=([0-9]+) val_dur_fm=([0-9.]+) val_f0_fm=([0-9.]+).*/\1 \2 \3/' | awk '$1>0{print $1, $2+$3}' | sort -k2 -g | head -1 | cut -d' ' -f1)
echo "$(date '+%F %T') best held-out step $BEST; testing it and 4000" >> runs/ft_prosody_chain.log
for s in $BEST 4000; do
  [ -d runs/ft_prosody_eval_$s ] && continue
  venv/Scripts/python.exe -I single_take_eval.py runs/ft_prosody_eval_$s --model $RUN/ckpt_$s.pt --takes 4 --devoice > runs/ft_prosody_eval_$s.log 2>&1
done
echo "$(date '+%F %T') ALLDONE" >> runs/ft_prosody_chain.log
