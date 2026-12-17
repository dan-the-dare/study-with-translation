"""The game's audio out: background music, sound effects and the reading voice.

The music and effects are written here as MIDI note numbers and rendered with a
small synthesizer, so there are no sound files or instruments to install.
Everything goes through one Mixer, so music can play under the other sounds.
"""

from __future__ import annotations

import sys
import threading

import numpy as np
import soundcard as sc
import sounddevice as sd

RATE = 24_000  # the rate of the speech API's raw PCM output
MUSIC_UNDER_SOUND = 0.3  # music volume while a voice or effect plays
FADE_SECONDS = 0.08

# --------------------------------------------------------------------------- #
# Synthesizer
# --------------------------------------------------------------------------- #

def frequency(note: float) -> float:
    """The pitch of a MIDI note number (69 is the A above middle C, 440 Hz)."""
    return 440.0 * 2 ** ((note - 69) / 12)


def tone(note: float, seconds: float, volume: float, *, harmonics=(1.0, 0.3, 0.1),
         attack: float = 0.01, release: float = 0.08, decay: float = 0.0,
         vibrato: float = 0.0, slide: float = 0.0) -> np.ndarray:
    """One note. `slide` is how many semitones the pitch falls by its end."""
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    pitch = note - slide * (t / seconds) ** 2 + vibrato * np.sin(2 * np.pi * 5.5 * t)
    phase = 2 * np.pi * np.cumsum(frequency(pitch)) / RATE
    wave = sum(h * np.sin((i + 1) * phase) for i, h in enumerate(harmonics))
    envelope = np.minimum(1.0, t / attack) * np.minimum(1.0, (seconds - t) / release)
    if decay:
        envelope *= np.exp(-t / decay)
    return (volume * envelope * wave / sum(harmonics)).astype(np.float32)


def sequence(length: float, notes, loop: bool = False) -> np.ndarray:
    """Mixes (start_seconds, samples) pairs. A loop wraps tails round to the beginning."""
    out = np.zeros(int(length * RATE), dtype=np.float32)
    for start, samples in notes:
        i = int(start * RATE)
        if loop:
            np.add.at(out, (i + np.arange(len(samples))) % len(out), samples)
        else:
            out[i:i + len(samples)] += samples[:len(out) - i]
    return out


def music_loop() -> np.ndarray:
    """An original, gentle eight-bar tune that repeats without a seam."""
    beat = 60 / 92
    # One chord per bar (C, Am, F, G, C, Am, Dm, G): the bass note, then the notes plucked over it.
    chords = [(36, (60, 64, 67)), (45, (57, 60, 64)), (41, (57, 60, 65)), (43, (55, 59, 62)),
              (36, (60, 64, 67)), (45, (57, 60, 64)), (38, (57, 62, 65)), (43, (55, 59, 62))]
    # The melody as (note, beats) for each bar; None is a rest.
    melody = [((76, 1.5), (79, .5), (76, 2)), ((72, 1), (76, 1), (69, 2)),
              ((77, 1.5), (76, .5), (72, 2)), ((74, 1), (71, 1), (67, 1), (None, 1)),
              ((76, 1), (79, 1), (84, 2)), ((81, 1.5), (79, .5), (76, 2)),
              ((74, 1), (77, 1), (81, 1), (77, 1)), ((79, 2), (74, 1), (None, 1))]
    notes = []
    for bar, ((bass, pluck), tune) in enumerate(zip(chords, melody)):
        start = bar * 4 * beat
        for half in (0, 2):
            notes.append((start + half * beat, tone(bass, 1.9 * beat, 0.09, decay=1.0)))
        for eighth, i in enumerate((0, 1, 2, 1, 0, 1, 2, 1)):
            notes.append((start + eighth * beat / 2,
                          tone(pluck[i], beat, 0.045, harmonics=(1.0, 0.5, 0.2), decay=0.25)))
        at = start
        for note, beats in tune:
            if note is not None:
                notes.append((at, tone(note, beats * beat, 0.055, harmonics=(1.0, 0.15),
                                       attack=0.03, release=0.2, vibrato=0.08)))
            at += beats * beat
    return sequence(len(chords) * 4 * beat, notes, loop=True)


def turn_sound() -> np.ndarray:
    """Two rising bell notes: someone's turn is starting."""
    bell = dict(harmonics=(1.0, 0.0, 0.4, 0.0, 0.15), decay=0.2, release=0.1)
    return sequence(0.65, [(0.0, tone(79, 0.45, 0.45, **bell)),
                           (0.14, tone(86, 0.5, 0.45, **bell))])


def trim_silence(audio: np.ndarray) -> np.ndarray:
    """Cuts the dead air off both ends of a voice, keeping a few milliseconds of margin."""
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    if not len(loud):
        return audio[:0]
    margin = int(0.03 * RATE)
    return audio[max(0, loud[0] - margin):loud[-1] + margin]


def turn_alert(name_voice: np.ndarray | None = None) -> np.ndarray:
    """The player's name, if there is one to say, then the chime, with no gap to wait through."""
    if name_voice is None:
        return turn_sound()
    return np.concatenate([trim_silence(name_voice), turn_sound()])


def point_sound() -> np.ndarray:
    """A quick rising fanfare."""
    brass = dict(harmonics=(1.0, 0.6, 0.35, 0.2), release=0.12)
    return sequence(1.3, [(0.0, tone(72, 0.16, 0.4, **brass)), (0.13, tone(76, 0.16, 0.4, **brass)),
                          (0.26, tone(79, 0.16, 0.4, **brass)), (0.39, tone(84, 0.85, 0.4, **brass)),
                          (0.39, tone(76, 0.85, 0.25, **brass))])


def miss_sound() -> np.ndarray:
    """A sad trombone: wah, wah, wah, waaaah."""
    trombone = dict(harmonics=(1.0, 0.8, 0.5, 0.3, 0.15), attack=0.05, release=0.1)
    return sequence(2.2, [(0.0, tone(58, 0.36, 0.45, **trombone)),
                          (0.38, tone(57, 0.36, 0.45, **trombone)),
                          (0.76, tone(56, 0.36, 0.45, **trombone)),
                          (1.14, tone(55, 1.05, 0.45, vibrato=0.35, slide=1.5, **trombone))])


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

class Voice:
    def __init__(self, audio: np.ndarray):
        self.audio, self.pos = audio, 0
        self.done = threading.Event()


class Mixer:
    """Plays looping music with voices and effects over it, on the default speaker."""

    def __init__(self, music: np.ndarray, music_on: bool = True):
        self.music, self.music_on = music, music_on
        self.held = False  # True while music must be silent, so the mic can't record it
        self.music_pos = 0
        self.gain = 0.0
        self.voices: list[Voice] = []
        self.lock = threading.Lock()
        self.stream: sd.OutputStream | None = None
        self.closed = threading.Event()

    def render(self, frames: int) -> np.ndarray:
        """The next `frames` samples of output."""
        with self.lock:
            if not self.music_on or self.held:
                target = 0.0
            else:
                target = MUSIC_UNDER_SOUND if self.voices else 1.0
            step = frames / (FADE_SECONDS * RATE)
            gain = self.gain + max(-step, min(step, target - self.gain))
            index = (self.music_pos + np.arange(frames)) % len(self.music)
            out = self.music[index] * np.linspace(self.gain, gain, frames, dtype=np.float32)
            self.gain = gain
            self.music_pos = (self.music_pos + frames) % len(self.music)
            for voice in list(self.voices):
                part = voice.audio[voice.pos:voice.pos + frames]
                out[:len(part)] += part
                voice.pos += len(part)
                if voice.pos >= len(voice.audio):
                    self.voices.remove(voice)
                    voice.done.set()
        return np.clip(out, -1.0, 1.0)

    def play(self, audio: np.ndarray, stop: threading.Event) -> None:
        """Plays 24 kHz mono audio and returns when it ends or `stop` is set."""
        if stop.is_set() or self.stream is None:
            return
        voice = Voice(audio)
        with self.lock:
            self.voices.append(voice)
        # The time limit covers a speaker that disappears mid-sound.
        for _ in range(int((len(audio) / RATE + 2) / 0.05)):
            if voice.done.wait(0.05) or stop.is_set() or self.closed.is_set():
                break
        with self.lock:
            if voice in self.voices:
                self.voices.remove(voice)
        stop.wait(0.15)  # what is already buffered is still coming out of the speaker

    def _callback(self, out, frames, _time, _status) -> None:
        out[:, 0] = self.render(frames)

    def _open(self) -> None:
        try:
            # ~43 ms blocks: PortAudio's own choice is tiny, which makes Python crackle.
            self.stream = sd.OutputStream(samplerate=RATE, channels=1, dtype="float32",
                                          blocksize=1024, callback=self._callback)
            self.stream.start()
        except Exception as e:
            self.stream = None
            print(f"Could not open the speaker: {e}", file=sys.stderr)

    def _close_stream(self) -> None:
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass

    def start(self) -> None:
        self._open()
        threading.Thread(target=self._follow_default_speaker, daemon=True).start()

    def _follow_default_speaker(self) -> None:
        """PortAudio stays on the speaker it opened, so reopen when the default changes."""
        def current() -> str:
            try:
                return str(sc.default_speaker().id)
            except Exception:
                return ""

        speaker = current()
        while not self.closed.wait(2.0):
            latest = current()
            if latest == speaker and self.stream is not None and self.stream.active:
                continue
            speaker = latest
            self._close_stream()
            try:  # PortAudio only sees new devices after being restarted
                sd._terminate()
                sd._initialize()
            except Exception as e:
                print(f"Could not rescan speakers: {e}", file=sys.stderr)
            if not self.closed.is_set():
                self._open()

    def close(self) -> None:
        self.closed.set()
        self._close_stream()
