#!/bin/bash
# Decoder fine-tune 2 (configs/dec_gta2.json): single-pass model, generated latents (1 acoustic step), targets =
# teacher clips brightened with the live post-filter + real clips at ~half the lines. 258k -> 262k. Then splice the
# decoder into the single-pass model and run the 600-sentence test (raw output, no post-filter).
cd /f/TTS
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1 TTS_CUDNN_BENCH=0
RUN=runs/dec_gta2; mkdir -p $RUN; n=0
while [ ! -f $RUN/ckpt_262000.pt ]; do
  venv/Scripts/python.exe -I train.py --config configs/dec_gta2.json --run $RUN >> $RUN/train.log 2>&1 && break
  n=$((n+1)); echo "$(date '+%F %T') CRASH #$n" >> $RUN/train.log; [ $n -ge 3 ] && exit 1; sleep 30
done
venv/Scripts/python.exe -I splice_dec.py $RUN/ckpt_262000.pt runs/onepass/ckpt_6000.pt $RUN/onepass_dec2.pt >> $RUN/train.log 2>&1
venv/Scripts/python.exe -I testset_eval.py runs/ts2_dec2 --model $RUN/onepass_dec2.pt --onepass --split both --takes 3 --eq 0 > runs/ts2_dec2.log 2>&1
echo "$(date '+%F %T') ALLDONE" >> $RUN/train.log
