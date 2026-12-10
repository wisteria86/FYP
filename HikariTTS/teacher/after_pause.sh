#!/usr/bin/env bash
# After the 6 h pause of teacher set 2: generate the targeted lessons, filter both new sets,
# add them to the fine-tune data (val untouched), pitch tracks, word-meaning features.
# Log: teacher/after_pause.log. Each step stops the chain if it fails.
set -e
cd /f/TTS/teacher
LOG=/f/TTS/teacher/after_pause.log
export HF_HOME=F:/TTS/.cache/hf PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
say() { echo "[after_pause] $(date '+%F %T') $*" >> $LOG; }
say "waiting for set 2 to pause"
until grep -q "^clean-exit\|^gave-up" raw2/supervisor.state 2>/dev/null; do sleep 60; done
say "set 2 state: $(cat raw2/supervisor.state); $(ls raw2/*.wav | wc -l) takes"
say "lessons: generating"
env -u HF_HUB_OFFLINE bash run_teacher_lessons.sh  # the Qwen loader queries the hub API
grep -q "^clean-exit" raw_lessons/supervisor.state || { say "lessons generation failed"; exit 1; }
say "lessons: $(ls raw_lessons/*.wav | wc -l) takes"
REFS=$(cut -d'|' -f1 /f/TTS/data/hutao/train.txt /f/TTS/data/hutao/val.txt | tr '\n' ' ')
for s in raw2:filtered2 raw_lessons:filtered_lessons; do
  say "filter ${s%%:*} -> ${s##*:}"
  /f/TTS/venv/Scripts/python.exe filter_teacher.py --raw ${s%%:*} --ref $REFS --lang en --out ${s##*:} --device cuda > filter_${s##*:}.log 2>&1
  say "$(tail -2 filter_${s##*:}.log | tr '\n' ' ')"
done
cd /f/TTS
say "prep_more"
venv/Scripts/python.exe -I prep_more.py teacher/filtered2:teacher2 teacher/filtered_lessons:lessons >> $LOG 2>&1
say "pitch tracks"
F0_SRC=F:/TTS/data/hutao_ft/wav F0_DST=F:/TTS/data/hutao_ft/f0 venv/Scripts/python.exe extract_f0.py data/hutao_ft/train.txt data/hutao_ft/val.txt --workers 8 2>&1 | tail -2 >> $LOG
say "word-meaning features"
venv/Scripts/python.exe -I prep_context.py 2>&1 | grep -v -i warn | tail -3 >> $LOG
say "DONE"
