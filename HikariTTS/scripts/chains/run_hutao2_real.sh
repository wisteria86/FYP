#!/usr/bin/env bash
# Real-only decoder polish (configs/hutao2_dec_real.json, 424 real clips / 56.6 min, 250k -> 254k),
# then splice the decoder into the final model and run the 40-line test. Reuses run_hutao2.sh's stage().
cd /f/TTS
eval "$(sed -n '/^export/p;/^stage()/,/^}/p' run_hutao2.sh)"
stage dec_real train.py || exit 0
venv/Scripts/python.exe -I splice_dec.py runs/hutao2_dec_real/ckpt_254000.pt runs/hutao2_fma/ckpt_20000.pt runs/hutao2_fma/polished.pt >> runs/hutao2_chain.log 2>&1
venv/Scripts/python.exe -I slice_eval.py runs/hutao2_fma/compare_real --seeds 3 polished=runs/hutao2_fma/polished.pt > runs/hutao2_fma/compare_real.log 2>&1
echo "$(date '+%F %T') POLISH TEST DONE" >> runs/hutao2_chain.log
