#!/bin/bash
# Single-pass plan (PLAN_onepass.md): teacher targets on GPU, then train the one-step students. Resumable.
cd /f/TTS
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1
venv/Scripts/python.exe -I onepass_data.py runs/onepass_data --device cuda >> runs/onepass_data.log 2>&1 || exit 1
venv/Scripts/python.exe -I train_onepass.py --data runs/onepass_data --run runs/onepass --steps 6000 --accum 4 --ckpt-every 1500 >> runs/onepass_train.log 2>&1
echo "$(date '+%F %T') ALLDONE" >> runs/onepass_train.log
