"""Speed tags for any TTS engine: "[slow] Take your time. [normal] Okay! [fast] Hurry, hurry!" or "[speed=1.2]".

Wraps an engine so every caller gets the same behaviour: tags are removed from the text (no engine ever reads
"[slow]" aloud) and turned into the engine's own `speed` argument, multiplied with the caller's speed.

A tag holds until the next tag. Callers often send a reply one sentence at a time, so the current speed is carried
across calls that arrive close together (one reply) and falls back to normal after a pause (the next reply).

  slowest 0.6   slower 0.72  slow 0.85  normal 1.0   fast 1.15   faster 1.3   fastest 1.45   [speed=x] (0.5-2)
"""
import re
import threading
import time

SPEEDS = {"slowest": 0.6, "slower": 0.72, "slow": 0.85, "normal": 1.0, "fast": 1.15, "faster": 1.3, "fastest": 1.45}  # slow side set lower: whole-frame rounding damps slowing (measured)
SPEED_TAG = re.compile(r"\[\s*(?:speed\s*[=: ]\s*([0-9]*\.?[0-9]+)|(" + "|".join(SPEEDS) + r"))\s*\]", re.I)
REPLY_GAP_S = 3.0  # a call this long after the previous one starts a new reply (speed back to normal)


def strip_tags(text):
    return re.sub(r"\s+", " ", SPEED_TAG.sub(" ", text)).strip()


def split_speed(text, start=1.0):
    """-> ([(segment, tag speed)], speed in force at the end). Segments keep their text without the tags."""
    out, pos, cur = [], 0, start
    for m in SPEED_TAG.finditer(text):
        if text[pos:m.start()].strip():
            out.append((text[pos:m.start()].strip(), cur))
        cur = min(2.0, max(0.5, float(m.group(1)) if m.group(1) else SPEEDS[m.group(2).lower()]))
        pos = m.end()
    if text[pos:].strip():
        out.append((text[pos:].strip(), cur))
    return out, cur


class SpeedTagTTS:
    """Delegates everything to the wrapped engine; synthesize() understands speed tags."""

    def __init__(self, engine):
        self._engine = engine
        self._speed, self._last = 1.0, 0.0
        self._state_lock = threading.Lock()

    def __getattr__(self, name):  # output_sample_rate, runtime_info, close, voice, ...
        attr = getattr(self._engine, name)  # AttributeError if the engine lacks it, so hasattr() stays truthful
        if name == "synthesize_participant":
            return lambda text, voice_index=0: attr(strip_tags(text), voice_index)
        if name == "synthesize_streaming":  # only engines that have it (ChatTTS); callers fall back to synthesize()
            def streaming(text, speed=1.0, **kw):
                for seg, tag_speed in self._segments(text):
                    yield from attr(seg, speed=min(2.0, max(0.5, speed * tag_speed)), **kw)
            return streaming
        return attr

    def __setattr__(self, name, value):  # e.g. server sets model.voice = ... on Kokoro
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._engine, name, value)

    @property
    def wrapped(self):
        return self._engine

    def _segments(self, text):
        with self._state_lock:
            now = time.monotonic()
            start = self._speed if now - self._last < REPLY_GAP_S else 1.0
            segs, end = split_speed(text, start)
            self._speed, self._last = end, now
        return segs

    def synthesize(self, text, speed=1.0, **kw):
        for seg, tag_speed in self._segments(text):
            yield from self._engine.synthesize(seg, speed=min(2.0, max(0.5, speed * tag_speed)), **kw)
