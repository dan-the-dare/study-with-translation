"""The game's audio out: background music, sound effects and the reading voice.

The effects here and the songs in music.py are written as MIDI note numbers and
rendered with a small synthesizer, so there are no sound files or instruments to
install.
Everything goes through one Mixer, so music can play under the other sounds.
"""

from __future__ import annotations

import random
import sys
import threading

import numpy as np
import soundcard as sc
import sounddevice as sd

RATE = 24_000  # the rate of the speech API's raw PCM output
MUSIC_UNDER_SOUND = 0.3  # music volume while a voice or effect plays
FADE_SECONDS = 0.08
SONG_SECONDS = 120  # roughly how long a song plays before the next one
SONG_FADE_SECONDS = 3.0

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


def applause_sound() -> np.ndarray:
    """A short burst of applause: lots of hand claps that swell and then die away."""
    seconds, clap_seconds = 1.5, 0.03
    rng = np.random.default_rng(7)  # the same applause every time
    n = int(clap_seconds * RATE)
    pitches = np.fft.rfftfreq(n, 1 / RATE)
    fade = np.exp(-np.arange(n) / (0.006 * RATE)) * np.minimum(1.0, np.arange(n) / (0.001 * RATE))

    def clap() -> np.ndarray:
        """A tick of noise, mostly around the pitch of one pair of cupped hands."""
        hands = rng.uniform(900, 2500)
        noise = np.fft.rfft(rng.standard_normal(n)) * np.exp(-((pitches - hands) / 900) ** 2)
        burst = np.fft.irfft(noise, n) * fade
        return (rng.uniform(0.3, 1.0) * burst / np.abs(burst).max()).astype(np.float32)

    starts = rng.uniform(0.0, seconds - clap_seconds, 180)
    out = sequence(seconds, [(start, clap()) for start in starts])
    t = np.arange(len(out)) / RATE
    swell = np.minimum(1.0, t / 0.15) * np.minimum(1.0, (seconds - t) / 0.7)
    out *= swell.astype(np.float32)
    return out * (0.8 / np.abs(out).max())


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
    """Plays a shuffled list of looping songs, with voices and effects over them."""

    def __init__(self, songs: list[np.ndarray], music_on: bool = True):
        self.songs, self.music_on = songs, music_on
        self.queue: list[int] = []  # the songs still to come in this shuffle
        self.song = -1
        self.held = False  # True while music must be silent, so the mic can't record it
        self._next_song()
        self.gain = 0.0
        self.voices: list[Voice] = []
        self.lock = threading.Lock()
        self.stream: sd.OutputStream | None = None
        self.closed = threading.Event()

    def _next_song(self) -> None:
        """Every song gets a turn before any repeats, and none plays twice running."""
        if not self.queue:
            self.queue = random.sample(range(len(self.songs)), len(self.songs))
            if len(self.queue) > 1 and self.queue[0] == self.song:
                self.queue.append(self.queue.pop(0))
        self.song = self.queue.pop(0)
        self.music = self.songs[self.song]
        self.music_pos = 0
        # Whole times through, so a song always ends at the end of its tune.
        self.song_length = max(1, round(SONG_SECONDS * RATE / len(self.music))) * len(self.music)

    def _music(self, frames: int) -> np.ndarray:
        """The next `frames` samples of music, fading each song in and out."""
        out = np.empty(frames, dtype=np.float32)
        done = 0
        while done < frames:
            n = min(frames - done, self.song_length - self.music_pos)
            pos = self.music_pos + np.arange(n)
            fade = np.minimum(pos, self.song_length - pos) / (SONG_FADE_SECONDS * RATE)
            out[done:done + n] = self.music[pos % len(self.music)] * np.minimum(1.0, fade)
            done += n
            self.music_pos += n
            if self.music_pos >= self.song_length:
                self._next_song()
        return out

    def render(self, frames: int) -> np.ndarray:
        """The next `frames` samples of output."""
        with self.lock:
            if not self.music_on or self.held:
                target = 0.0
            else:
                target = MUSIC_UNDER_SOUND if self.voices else 1.0
            step = frames / (FADE_SECONDS * RATE)
            gain = self.gain + max(-step, min(step, target - self.gain))
            out = self._music(frames) * np.linspace(self.gain, gain, frames, dtype=np.float32)
            self.gain = gain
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
