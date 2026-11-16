"""Push-to-talk voice: record from the Mac's microphone, transcribe in the cloud.

Phase 0 uses the Mac mic because it is simplest; the S22's mic comes later
when the phone is on the ceiling and the Mac is not nearby.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import wave

from . import cloudflare

RATE = 16000


def record(seconds: float = 4.0) -> bytes:
    """Record mono 16 kHz audio and return WAV bytes."""
    import numpy as np
    import sounddevice as sd

    audio = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="int16")
    sd.wait()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.asarray(audio).tobytes())
    return buf.getvalue()


def listen(seconds: float = 4.0) -> str:
    return cloudflare.transcribe(record(seconds))


def say(text: str) -> None:
    """Speak using macOS's built-in voice; print-only elsewhere."""
    print(f"  🔊 {text}")
    if shutil.which("say"):
        subprocess.Popen(["say", text])
