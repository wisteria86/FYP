#!/bin/bash
# Single-pass evaluation: 600-sentence test (GPU) on runs/onepass/ckpt_6000.pt with one pass per part, then ONNX export.
cd /f/TTS
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf HF_HUB_OFFLINE=1
venv/Scripts/python.exe -I testset_eval.py runs/ts2_onepass --model runs/onepass/ckpt_6000.pt --onepass --split both --takes 3 --eq 0 > runs/ts2_onepass.log 2>&1
CUDA_VISIBLE_DEVICES=-1 venv/Scripts/python.exe -I ttsnet/onnx_export.py runs/onepass/ckpt_6000.pt runs/onnx_onepass > runs/onnx_onepass_export.log 2>&1
echo "$(date '+%F %T') ALLDONE" >> runs/ts2_onepass.log
