#!/bin/bash
# Decoder fine-tune on generated latents (configs/dec_gta.json, 254k -> 258k), then splice the decoder into
# polished.pt -> runs/dec_gta/gta.pt and run the 600-sentence test (dev+test, 3 takes, raw + EQ 7).
cd /f/TTS
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1 TTS_CUDNN_BENCH=0
RUN=runs/dec_gta; mkdir -p $RUN; n=0
while [ ! -f $RUN/ckpt_258000.pt ]; do
  venv/Scripts/python.exe -I train.py --config configs/dec_gta.json --run $RUN >> $RUN/train.log 2>&1 && break
  n=$((n+1)); echo "$(date '+%F %T') CRASH #$n" >> $RUN/train.log; [ $n -ge 3 ] && exit 1; sleep 30
done
venv/Scripts/python.exe -I splice_dec.py $RUN/ckpt_258000.pt runs/hutao2_fma/polished.pt $RUN/gta.pt >> $RUN/train.log 2>&1
venv/Scripts/python.exe -I testset_eval.py runs/ts2_gta --model $RUN/gta.pt --split both --takes 3 --eq 0 7 > runs/ts2_gta.log 2>&1
echo "$(date '+%F %T') ALLDONE" >> $RUN/train.log
