"""Microphone capture and language names used by the two-player study game."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import soundcard as sc

SAMPLE_RATE = 16_000
BLOCK_SECONDS = 0.032
BLOCK_FRAMES = round(SAMPLE_RATE * BLOCK_SECONDS)

LANG_NAMES = {
    "ar": "Arabic", "zh": "Chinese", "nl": "Dutch", "en": "English", "fr": "French",
    "de": "German", "el": "Greek", "he": "Hebrew", "hi": "Hindi", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "pl": "Polish", "pt": "Portuguese",
    "ru": "Russian", "es": "Spanish", "sv": "Swedish", "tl": "Tagalog", "th": "Thai",
    "tr": "Turkish", "uk": "Ukrainian", "vi": "Vietnamese",
}


@dataclass
class SourceChoice:
    label: str
    kind: str  # "default_mic" or "mic"
    device_id: str = ""


def list_microphones() -> list[SourceChoice]:
    """List the default microphone and selectable microphone devices."""
    choices: list[SourceChoice] = []
    try:
        default_mic = sc.default_microphone()
    except Exception:
        default_mic = None
    if default_mic is not None:
        choices.append(SourceChoice(f"Default microphone ({default_mic.name})", "default_mic"))
    for mic in sc.all_microphones(include_loopback=False):
        choices.append(SourceChoice(mic.name, "mic", str(mic.id)))
    return choices


class AudioSource:
    """Capture microphone audio as 16 kHz mono blocks and reopen stalled devices."""

    def __init__(self, choice: SourceChoice, on_block, on_status, stall_seconds: float = 3.0):
        self.choice = choice
        self.on_block = on_block
        self.on_status = on_status
        self.stall_seconds = stall_seconds
        self.device_name = choice.label
        self.last_audio = time.monotonic()
        self.audio_since_open = False
        self.generation = 0
        self.closed = False
        self.lock = threading.Lock()

    def _resolve(self):
        try:
            microphones = sc.all_microphones(include_loopback=False)
            if self.choice.kind == "default_mic":
                wanted_id = sc.default_microphone().id
            else:
                wanted_id = self.choice.device_id
            current = next((mic for mic in microphones if str(mic.id) == str(wanted_id)), None)
            if current is not None:
                self.device_name = current.name
                return current
            raise RuntimeError(f"no current microphone matches device id {wanted_id}")
        except Exception as selected_error:
            microphones = sc.all_microphones(include_loopback=False)
            if not microphones:
                raise RuntimeError(
                    f"selected microphone is unavailable ({selected_error}); no microphones found") \
                    from selected_error
            fallback = next((mic for mic in microphones if mic.name), None)
            if fallback is None:
                raise RuntimeError(
                    f"selected microphone is unavailable ({selected_error}); no usable microphones found") \
                    from selected_error
            print(f"Selected microphone unavailable ({selected_error}); using '{fallback.name}' instead.",
                  file=sys.stderr)
            return fallback

    def _run(self, gen: int, dev) -> None:
        try:
            with dev.recorder(samplerate=SAMPLE_RATE, channels=1) as rec:
                while gen == self.generation and not self.closed:
                    data = rec.record(numframes=BLOCK_FRAMES)
                    if gen != self.generation or self.closed:
                        break
                    self.last_audio = time.monotonic()
                    self.audio_since_open = True
                    self.on_block(data[:, 0].astype(np.float32, copy=True))
        except Exception as e:
            if gen == self.generation and not self.closed:
                print(f"audio: {e}", file=sys.stderr)
                self.on_status(False, f"Audio capture failed: {e}. Retrying…")
                self.last_audio = time.monotonic() - self.stall_seconds

    def open(self) -> None:
        with self.lock:
            dev = self._resolve()
            self.device_name = dev.name
            self.generation += 1
            self.last_audio = time.monotonic()
            self.audio_since_open = False
            threading.Thread(target=self._run, args=(self.generation, dev), daemon=True).start()

    def close(self) -> None:
        self.closed = True
        self.generation += 1

    def watch(self, stop: threading.Event) -> None:
        """Reopen the device when audio stops arriving."""
        healthy = True
        while not stop.wait(0.25):
            idle = time.monotonic() - self.last_audio
            if idle < self.stall_seconds:
                if not healthy and self.audio_since_open:
                    healthy = True
                    self.on_status(True, "")
                continue
            healthy = False
            msg = f"No audio from '{self.device_name}'. Check that it's connected. Retrying…"
            print(msg, file=sys.stderr)
            self.on_status(False, msg)
            try:
                self.open()
            except Exception as e:
                print(f"Could not open audio source: {e}", file=sys.stderr)
                self.on_status(False, f"Could not open audio source: {e}. Retrying…")
                self.last_audio = time.monotonic()


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


API_MAX_RETRIES = 2
