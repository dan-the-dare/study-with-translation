"""The background music: ten original, relaxed beats, written out as MIDI note numbers."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from sound import RATE, sequence, tone

# Semitones above the root.
CHORDS = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10),
          "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10)}
ROOTS = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5,
         "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}

# Keyword arguments for `tone`.
INSTRUMENTS = {
    "flute": dict(harmonics=(1.0, 0.15), attack=0.03, release=0.2, vibrato=0.08),
    "bells": dict(harmonics=(1.0, 0.0, 0.3, 0.0, 0.1), decay=0.5, release=0.2),
    "keys": dict(harmonics=(1.0, 0.5, 0.15, 0.05), decay=0.7, release=0.15),
    "soft": dict(harmonics=(1.0, 0.05), attack=0.08, release=0.3),
}

# Which chord notes are plucked, one per eighth note; None is a gap.
ARPEGGIOS = {
    "rocking": (0, 1, 2, 1, 0, 1, 2, 1),
    "rising": (0, 1, 2, 3, None, 2, 1, None),
    "sparse": (0, None, 2, None, 1, None, 3, None),
    "rolling": (0, 2, 1, 3, 2, 1, 0, 1),
}

# The beats in a bar (counting from 0) where each drum is hit.
DRUMS = {
    "lofi": dict(kick=(0, 2.5), snare=(1, 3), hat=(0, .5, 1, 1.5, 2, 2.5, 3, 3.5)),
    "laidback": dict(kick=(0, 1.5, 2), snare=(1, 3), hat=(.5, 1.5, 2.5, 3.5)),
    "halftime": dict(kick=(0, 3.5), snare=(2,), hat=(0, 1, 2, 3)),
    "brushed": dict(kick=(0, 2), snare=(1, 3), hat=(.5, 1.5, 2.5, 3, 3.5)),
}


class Song(NamedTuple):
    name: str
    bpm: int
    swing: float  # how late the off-beat eighths land, in beats
    lead: str
    arpeggio: str
    drums: str
    chords: str  # one per bar
    melody: str  # bars split by "|", each note as pitch:beats, "-" for a rest


SONGS = (
    Song("Morning Desk", 82, 0.08, "flute", "rocking", "lofi",
         "C Am F G C Am Dm G",
         "76:1.5 79:.5 76:2 | 72:1 76:1 69:2 | 77:1.5 76:.5 72:2 | 74:1 71:1 67:1 -:1 |"
         "76:1 79:1 84:2 | 81:1.5 79:.5 76:2 | 74:1 77:1 81:1 77:1 | 79:2 74:1 -:1"),
    Song("Rainy Window", 70, 0.12, "keys", "sparse", "halftime",
         "Am7 Dm7 G7 Cmaj7 Fmaj7 Dm7 E7 Am7",
         "-:1 76:1 72:2 | 74:1.5 77:.5 74:2 | -:1 71:1 74:1 77:1 | 76:3 -:1 |"
         "-:1 81:1 76:2 | 77:1.5 74:.5 69:2 | 71:2 68:2 | 69:3 -:1"),
    Song("Paper Lanterns", 76, 0.0, "bells", "rising", "brushed",
         "Fmaj7 Em7 Dm7 Cmaj7 Fmaj7 Em7 Dm7 G7",
         "81:2 76:2 | 79:2 74:2 | 77:1 74:1 72:2 | 76:4 |"
         "81:1 84:1 81:2 | 79:1 83:1 79:2 | 77:1 81:1 77:2 | 74:2 -:2"),
    Song("Slow Tram", 86, 0.1, "soft", "rolling", "laidback",
         "Dm7 G7 Cmaj7 Am7 Dm7 G7 Em7 A7",
         "69:1 72:1 74:2 | 71:1.5 69:.5 67:2 | 64:1 67:1 71:2 | 72:3 -:1 |"
         "74:1 77:1 76:1 74:1 | 71:2 74:2 | 76:1.5 74:.5 71:2 | 73:3 -:1"),
    Song("Green Tea", 74, 0.06, "flute", "sparse", "brushed",
         "G Em C D G Bm C D",
         "74:2 71:2 | 76:1.5 74:.5 71:2 | 72:1 76:1 79:2 | 78:3 -:1 |"
         "79:2 74:2 | 78:1.5 74:.5 71:2 | 76:1 74:1 72:1 76:1 | 74:3 -:1"),
    Song("Library Cat", 80, 0.14, "keys", "rising", "lofi",
         "Ebmaj7 Cm7 Fm7 Bb7 Ebmaj7 Cm7 Abmaj7 Bb7",
         "-:.5 79:.5 77:1 74:2 | -:.5 75:.5 72:1 70:2 | 68:1 72:1 75:2 | 74:2 -:2 |"
         "-:.5 79:.5 82:1 79:2 | -:.5 75:.5 79:1 75:2 | 72:1 75:1 79:1 80:1 | 77:3 -:1"),
    Song("Night Bus", 68, 0.1, "soft", "rocking", "halftime",
         "Em7 Cmaj7 Am7 B7 Em7 Cmaj7 Am7 B7",
         "71:2 67:2 | 72:2 71:2 | 69:2 72:2 | 71:3 -:1 |"
         "74:2 76:2 | 79:2 76:2 | 76:1 72:1 69:2 | 75:3 -:1"),
    Song("Warm Socks", 78, 0.08, "bells", "rolling", "laidback",
         "Dmaj7 Bm7 Gmaj7 A7 Dmaj7 Gbm7 Gmaj7 A7",
         "78:1 81:1 -:2 | 74:1 78:1 -:2 | 71:1 74:1 78:2 | 76:3 -:1 |"
         "81:1 85:1 -:2 | 81:1 76:1 -:2 | 78:1 74:1 71:2 | 73:2 76:1 -:1"),
    Song("Pond Ripples", 72, 0.0, "keys", "rocking", "brushed",
         "Bbmaj7 Gm7 Cm7 F7 Bbmaj7 Dm7 Ebmaj7 F7",
         "74:3 77:1 | 74:2 70:2 | 72:1 75:1 79:2 | 77:3 -:1 |"
         "81:3 77:1 | 81:2 77:2 | 79:1 75:1 74:2 | 72:3 -:1"),
    Song("Last Page", 66, 0.12, "flute", "rising", "lofi",
         "Cmaj7 Fmaj7 Cmaj7 Fmaj7 Am7 Em7 Fmaj7 G7",
         "-:2 76:2 | 77:1 81:1 76:2 | -:2 79:2 | 81:1 77:1 72:2 |"
         "72:1.5 76:.5 79:2 | 74:1.5 71:.5 67:2 | 69:1 72:1 77:2 | 74:3 -:1"),
)


def parse_chord(name: str) -> tuple[int, tuple[int, ...]]:
    """"Am7" as its bass note and the notes plucked over it."""
    root = name[:2] if name[:2] in ROOTS else name[:1]
    pitch, intervals = ROOTS[root], CHORDS[name[len(root):]]
    low = 55 + (pitch - 7) % 12  # keeps the plucked notes within G3 to F#4
    return 36 + pitch, tuple(low + i for i in intervals)


def parse_melody(text: str) -> list[list[tuple[int | None, float]]]:
    return [[(None if note == "-" else int(note), float(beats))
             for note, beats in (item.split(":") for item in bar.split())]
            for bar in text.split("|")]


def drum_hits() -> dict[str, np.ndarray]:
    noise = np.random.default_rng(0).standard_normal(int(0.2 * RATE) + 1)

    def burst(seconds: float, decay: float, volume: float, wave: np.ndarray) -> np.ndarray:
        t = np.arange(int(seconds * RATE)) / RATE
        fade = np.exp(-t / decay) * np.minimum(1.0, (seconds - t) / 0.01)
        return (volume * fade * wave[:len(t)]).astype(np.float32)

    return {
        "kick": tone(43, 0.22, 0.13, harmonics=(1.0,), attack=0.003, decay=0.09, slide=-12),
        # Averaging neighbours dulls the snare; differencing them thins the hat.
        "snare": burst(0.14, 0.04, 0.045, np.convolve(noise, np.ones(4) / 3, mode="same")),
        "hat": burst(0.05, 0.012, 0.012, np.diff(noise)),
    }


def render(song: Song) -> np.ndarray:
    """One time through a song, as audio that repeats without a seam."""
    beat = 60 / song.bpm

    def at(bar: int, position: float) -> float:
        late = song.swing if position % 1 == 0.5 else 0.0
        return (bar * 4 + position + late) * beat

    hits = drum_hits()
    chords, melody = song.chords.split(), parse_melody(song.melody)
    notes = []
    for bar, (chord, tune) in enumerate(zip(chords, melody, strict=True)):
        bass, pluck = parse_chord(chord)
        for position in (0, 2):
            notes.append((at(bar, position), tone(bass, 1.9 * beat, 0.09, decay=1.0)))
        for eighth, i in enumerate(ARPEGGIOS[song.arpeggio]):
            if i is not None:
                notes.append((at(bar, eighth / 2),
                              tone(pluck[i % len(pluck)], beat, 0.04,
                                   harmonics=(1.0, 0.5, 0.2), decay=0.25)))
        position = 0.0
        for note, beats in tune:
            if note is not None:
                notes.append((at(bar, position),
                              tone(note, beats * beat, 0.055, **INSTRUMENTS[song.lead])))
            position += beats
        for drum, positions in DRUMS[song.drums].items():
            notes.extend((at(bar, p), hits[drum]) for p in positions)
    return sequence(len(chords) * 4 * beat, notes, loop=True)


def playlist() -> list[np.ndarray]:
    return [render(song) for song in SONGS]
