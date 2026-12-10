#!/usr/bin/env bash
# Chain v3 = single-word lessons. Waits for the running tests, generates ~2000 single words with the
# teacher, filters them, adds them to the fine-tune data, then retrains stages 4-7 (prior 250k->260k,
# fm, ctx, fma) and splices in the real-polished decoder -> runs/hutao3_fma/polished.pt, then the 40-line test.
# Log: runs/hutao3_chain.log. Stop: touch runs/<current run>/STOP (or teacher/raw_words/STOP).
cd /f/TTS
eval "$(sed -n '/^export/p;/^stage()/,/^}/p' run_hutao2.sh | sed 's/hutao2_/hutao3_/g')"
LOGC=runs/hutao3_chain.log
say() { echo "$(date '+%F %T') $*" >> $LOGC; }
say "waiting for tests"
until grep -qE "version|Traceback" runs/hutao2_fma/compare_best4.log 2>/dev/null; do sleep 60; done
say "words: generating"
cd teacher; env -u HF_HUB_OFFLINE bash run_teacher_words.sh; cd ..
grep -q "^clean-exit" teacher/raw_words/supervisor.state || { say "GAVE UP: word generation failed"; exit 0; }
say "words: $(ls teacher/raw_words/*.wav | wc -l) takes"
REFS=$(cut -d'|' -f1 data/hutao/train.txt data/hutao/val.txt | tr '\n' ' ')
[ -f teacher/filtered_words/metadata.loose.csv ] || (cd teacher && /f/TTS/venv/Scripts/python.exe filter_teacher.py --raw raw_words --ref $REFS --lang en --out filtered_words --device cuda --min-dur 0.25 > filter_filtered_words.log 2>&1)
say "filter: words kept $(grep -c . teacher/filtered_words/metadata.csv) (voice >= 0.25)"
venv/Scripts/python.exe -I prep_more.py teacher/filtered2:teacher2 teacher/filtered_lessons:lessons teacher/filtered_words:words >> $LOGC 2>&1
F0_SRC=F:/TTS/data/hutao_ft/wav F0_DST=F:/TTS/data/hutao_ft/f0 venv/Scripts/python.exe extract_f0.py data/hutao_ft/train.txt data/hutao_ft/val.txt --workers 8 2>&1 | tail -1 >> $LOGC
venv/Scripts/python.exe -I prep_context.py 2>&1 | grep -v -i warn | tail -2 >> $LOGC
say "data ready"
[ -f runs/hutao3_prior/ckpt_260000.pt ] || stage prior train.py || exit 0
[ -f runs/hutao3_fm/ckpt_7000.pt ] || stage fm train_prosody.py || exit 0
[ -f runs/hutao3_ctx/ckpt_6000.pt ] || stage ctx train_prosody.py || exit 0
[ -f runs/hutao3_fma/ckpt_20000.pt ] || stage fma train_acoustic.py || exit 0
venv/Scripts/python.exe -I splice_dec.py runs/hutao2_dec_real/ckpt_254000.pt runs/hutao3_fma/ckpt_20000.pt runs/hutao3_fma/polished.pt >> $LOGC 2>&1
say "CHAIN DONE"
HF_HOME=F:/TTS/.cache/hf venv/Scripts/python.exe -I slice_eval.py runs/hutao3_fma/compare --seeds 3 words=runs/hutao3_fma/polished.pt > runs/hutao3_fma/compare.log 2>&1
say "TEST DONE $(grep -A3 version runs/hutao3_fma/compare.log | tail -2 | tr '
' ' ')"
