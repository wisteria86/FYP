#!/bin/bash
# Mood data: teacher reads mood/mood_lines.txt (600) once per mood from refs/mood/<mood>.wav. Resumable; restarts on crash.
cd /f/TTS
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HOME=F:/TTS/.cache/hf
for n in 1 2 3; do
  venv/Scripts/python.exe -I mood/gen_mood_pilot.py --lines mood/mood_lines.txt --out mood/data --takes 1 --batch 6 \
     --moods happy sad angry shout insane >> mood/data_gen.log 2>&1 && break
  echo "$(date '+%F %T') CRASH #$n" >> mood/data_gen.log; sleep 30
done
echo "$(date '+%F %T') GEN DONE" >> mood/data_gen.log
