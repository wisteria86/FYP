#!/bin/bash
# Phase 2: preference-train timing+pitch, then single-take test the checkpoints (one GPU job at a time).
cd /f/TTS
PY="venv/Scripts/python.exe -I"
$PY train_pref.py --run runs/pref_train --steps 1000 --ckpt-every 250 > runs/pref_train.log 2>&1 || exit 1
for s in 500 1000; do
  $PY single_take_eval.py runs/pref_eval_$s --model runs/pref_train/ckpt_$s.pt --takes 4 --devoice > runs/pref_eval_$s.log 2>&1
done
echo ALLDONE >> runs/pref_train.log
