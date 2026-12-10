#!/usr/bin/env bash
# Supervised Hu Tao teacher generation (resumable; restarts after a crash, gives up after 3 in an hour).
# Stop safely:  touch /f/TTS/teacher/raw_lessons/STOP
cd /f/TTS/teacher
OUT=raw_lessons; LOG=$OUT/gen.log; STATE=$OUT/supervisor.state
mkdir -p $OUT
export HF_HOME=F:/TTS/.cache/hf PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
crashes=()
while true; do
  echo "running $(date '+%F %T')" > $STATE
  /f/TTS/venv/Scripts/python.exe gen_teacher.py --prompts lessons.txt \
     --refs ref01.wav ref03.wav ref04.wav ref05.wav ref06.wav ref07.wav ref08.wav \
     --takes 1 --batch 4 --out $OUT >> $LOG 2>&1
  code=$?; now=$(date +%s)
  if [ $code -eq 0 ]; then echo "[supervisor] $(date '+%F %T') exited cleanly" >> $LOG; echo "clean-exit $(date '+%F %T')" > $STATE; break; fi
  recent=(); for t in "${crashes[@]}"; do [ $((now - t)) -lt 3600 ] && recent+=("$t"); done
  crashes=("${recent[@]}" "$now")
  echo "[supervisor] $(date '+%F %T') CRASH exit=$code (#${#crashes[@]} this hour)" >> $LOG
  if [ ${#crashes[@]} -ge 3 ]; then echo "[supervisor] giving up" >> $LOG; echo "gave-up $(date '+%F %T')" > $STATE; break; fi
  sleep 30
done
