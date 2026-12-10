"""Hikari's own character voice (our from-scratch TTS in ../HikariTTS) as a VoiceBot TTS engine.

Wraps HikariTTS/ttsnet/live.py (LiveTTS): one take per sentence with the best single-take setting
(600-sentence test: 1.51% Whisper WER), a +7 dB presence EQ. Runs on the CPU by default (about 0.5x real time with 4 threads, ~0.8 s to first audio);
the GPU is optional (~0.25 s per sentence).
Each sentence is yielded as soon as it is ready, as float32 PCM bytes at 24 kHz like the other engines.

Settings (environment):
  HIKARI_TTS_DIR    folder with the TTS code (default: ../HikariTTS next to this VoiceBot folder)
  HIKARI_TTS_MODEL  model weights (.pt); default: HikariTTS/weights/hutao_tts.pt, else the local training copy
  HIKARI_TTS_EQ_DB  presence boost in dB (default 7; 0 = raw model output)
  HIKARI_TTS_DEVICE cpu / cuda (default: cpu)
  HIKARI_TTS_THREADS CPU threads for torch (default 4)
"""
import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from core.interfaces import ITTSModel

logger = logging.getLogger(__name__)
BASE = Path(__file__).resolve().parent.parent
LOCAL_FALLBACK = Path("F:/TTS/runs/dec_gta/gta.pt")  # the training workstation's copy


def code_directory() -> Path:
    return Path(os.getenv("HIKARI_TTS_DIR", str(BASE.parent / "HikariTTS"))).expanduser().resolve()


def model_path() -> Path | None:
    for candidate in (os.getenv("HIKARI_TTS_MODEL", ""), code_directory() / "weights" / "hutao_tts.pt", LOCAL_FALLBACK):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def installed() -> bool:
    return (code_directory() / "ttsnet" / "live.py").is_file() and model_path() is not None


class TimedAudio(bytes):
    def __new__(cls, data, timing):
        instance = super().__new__(cls, data)
        instance.tts_timing = timing
        return instance


class HutaoTTS(ITTSModel):
    def __init__(self):
        root, weights = code_directory(), model_path()
        if not (root / "ttsnet" / "live.py").is_file():
            raise FileNotFoundError(f"Hikari TTS code not found in {root}")
        if weights is None:
            raise FileNotFoundError("Hikari TTS weights not found; set HIKARI_TTS_MODEL or add HikariTTS/weights/hutao_tts.pt")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from ttsnet.live import LiveTTS
        started = time.perf_counter()
        self.weights = weights
        self.eq_db = float(os.getenv("HIKARI_TTS_EQ_DB", "7"))
        device = (os.getenv("HIKARI_TTS_DEVICE") or "cpu").lower()
        if device == "cpu":
            import torch
            torch.set_num_threads(max(1, int(os.getenv("HIKARI_TTS_THREADS", "4"))))
        self.tts = LiveTTS(model=weights, device=device, eq_db=self.eq_db)
        self.load_ms = round((time.perf_counter() - started) * 1000, 1)
        self._lock = threading.Lock()
        logger.info("Hikari TTS loaded from %s in %.0f ms on %s", weights, self.load_ms, self.tts.dev)

    @property
    def output_sample_rate(self) -> int:
        return int(self.tts.sr)

    def runtime_info(self):
        return dict(engine="hutao", backend="torch", device=str(self.tts.dev), model=self.weights.name,
                    eq_db=self.eq_db, load_ms=self.load_ms)

    def synthesize(self, text: str, speed: float = 1.0):
        if speed <= 0:
            raise ValueError("Speech speed must be positive")
        with self._lock:
            self.tts.kw["length_scale"] = 1.0 / speed
            for sentence, wav in self.tts.stream(text):
                samples = np.asarray(wav, dtype=np.float32)
                if not samples.size:
                    continue
                timing = dict(engine="hutao", chars=len(sentence), audio_seconds=round(samples.size / self.tts.sr, 3))
                yield TimedAudio(samples.tobytes(), timing)

    def close(self):
        try:
            import torch
            del self.tts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            logger.debug("Hikari TTS release failed", exc_info=True)
