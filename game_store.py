"""Saved flash cards, collections, answers and settings (SQLite), and the order cards are played in."""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# A missed card comes back after this many other cards (or sooner if fewer are left).
RETURN_AFTER = 3

# How long each player has to answer, unless the card says otherwise.
DEFAULT_SECONDS = 20
MIN_SECONDS, MAX_SECONDS = 5, 300

# Where cards from before collections go. Also the id that the first collection gets.
FIRST_COLLECTION_ID, FIRST_COLLECTION_NAME = 1, "General"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS collections (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE
);
CREATE TABLE IF NOT EXISTS cards (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    wrong_count INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    seconds     INTEGER NOT NULL DEFAULT {DEFAULT_SECONDS},
    -- A card counts as private until someone says it isn't.
    private     INTEGER NOT NULL DEFAULT 1,
    collection_id INTEGER NOT NULL DEFAULT {FIRST_COLLECTION_ID}
);
-- The question and answer are copied here so the history survives editing or deleting a card.
CREATE TABLE IF NOT EXISTS attempts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id         INTEGER NOT NULL,
    at              TEXT NOT NULL,
    question        TEXT NOT NULL,
    card_answer     TEXT NOT NULL,
    p1_language     TEXT NOT NULL,
    p1_said         TEXT NOT NULL,
    p1_translation  TEXT NOT NULL,
    p1_correct      INTEGER NOT NULL,
    p2_language     TEXT NOT NULL,
    p2_said         TEXT NOT NULL,
    p2_translation  TEXT NOT NULL,
    p2_correct      INTEGER NOT NULL,
    agree           INTEGER NOT NULL,
    point           INTEGER NOT NULL,
    -- Set when the players marked a miss as correct; the columns above keep the game's judgment.
    overridden      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS solo_attempts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id      INTEGER NOT NULL,
    at           TEXT NOT NULL,
    question     TEXT NOT NULL,
    card_answer  TEXT NOT NULL,
    language     TEXT NOT NULL,
    said         TEXT NOT NULL,
    correct      INTEGER NOT NULL,
    overridden   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass
class Card:
    id: int
    question: str
    answer: str
    wrong_count: int = 0
    seconds: int = DEFAULT_SECONDS
    private: bool = True  # contains private info
    collection_id: int = FIRST_COLLECTION_ID

    def __post_init__(self):
        self.private = bool(self.private)  # SQLite gives 0 or 1


@dataclass
class Collection:
    id: int
    name: str


@dataclass
class PlayerAnswer:
    language: str
    said: str  # "" if the player said nothing
    translation: str = ""
    correct: bool = False


@dataclass
class Verdict:
    p1: PlayerAnswer
    p2: PlayerAnswer
    agree: bool
    reason: str = ""
    card_answer_translation: str = ""

    @property
    def point(self) -> bool:
        """Both players must be right and agree with each other."""
        return self.p1.correct and self.p2.correct and self.agree


@dataclass
class SoloVerdict:
    answer: PlayerAnswer
    reason: str
    card_answer_translation: str


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


CARD_COLUMNS = "id, question, answer, wrong_count, seconds, private, collection_id"


class Store:
    """Used from the UI thread only."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        # Databases made before cards had their own timer get the column added.
        if "seconds" not in [row[1] for row in self.db.execute("PRAGMA table_info(cards)")]:
            with self.db:
                self.db.execute("ALTER TABLE cards ADD COLUMN"
                                f" seconds INTEGER NOT NULL DEFAULT {DEFAULT_SECONDS}")
        # Likewise the private mark. Nobody has checked those cards, so they start private.
        if "private" not in [row[1] for row in self.db.execute("PRAGMA table_info(cards)")]:
            with self.db:
                self.db.execute("ALTER TABLE cards ADD COLUMN private INTEGER NOT NULL DEFAULT 1")

        # Cards saved before collections all go into the first one, as do unfinished games.
        if "collection_id" not in [row[1] for row in self.db.execute("PRAGMA table_info(cards)")]:
            with self.db:
                self.db.execute("ALTER TABLE cards ADD COLUMN collection_id"
                                f" INTEGER NOT NULL DEFAULT {FIRST_COLLECTION_ID}")
        with self.db:
            self.db.execute("INSERT INTO collections (id, name) SELECT ?, ?"
                            " WHERE NOT EXISTS (SELECT 1 FROM collections)",
                            (FIRST_COLLECTION_ID, FIRST_COLLECTION_NAME))
            for mode in ("two", "solo"):
                self.db.execute("UPDATE OR IGNORE settings SET key = ? WHERE key = ?",
                                (self._game_key(mode, FIRST_COLLECTION_ID), f"game_{mode}"))

        for table in ("attempts", "solo_attempts"):
            if "overridden" not in [row[1] for row in self.db.execute(f"PRAGMA table_info({table})")]:
                with self.db:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN"
                                    " overridden INTEGER NOT NULL DEFAULT 0")

    def collections(self) -> list[Collection]:
        """Oldest first; there is always at least one."""
        return [Collection(*row) for row in
                self.db.execute("SELECT id, name FROM collections ORDER BY id")]

    def add_collection(self, name: str) -> Collection:
        name = self._clean_name(name)
        with self.db:
            cur = self.db.execute("INSERT INTO collections (name) VALUES (?)", (name,))
        return Collection(cur.lastrowid, name)

    def rename_collection(self, collection_id: int, name: str) -> None:
        name = self._clean_name(name, collection_id)
        with self.db:
            self.db.execute("UPDATE collections SET name = ? WHERE id = ?", (name, collection_id))

    def delete_collection(self, collection_id: int) -> None:
        """Only an empty collection can go, and never the last one."""
        if self.cards(collection_id=collection_id):
            raise ValueError("Move or delete its cards first.")
        if len(self.collections()) == 1:
            raise ValueError("You need at least one collection.")
        with self.db:
            self.db.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
        for mode in ("two", "solo"):
            self.clear_game(mode, collection_id)

    def _clean_name(self, name: str, collection_id: int | None = None) -> str:
        name = " ".join(name.split())
        if not name:
            raise ValueError("A collection needs a name.")
        # Compared here because SQLite only ignores case for ASCII letters.
        if any(c.name.casefold() == name.casefold() and c.id != collection_id
               for c in self.collections()):
            raise ValueError(f"There is already a collection called {name}.")
        return name

    def add_card(self, question: str, answer: str,
                 seconds: int | str = DEFAULT_SECONDS, private: bool = True,
                 collection_id: int = FIRST_COLLECTION_ID) -> Card:
        question, answer, seconds = self._clean(question, answer, seconds)
        with self.db:
            cur = self.db.execute(
                "INSERT INTO cards (question, answer, seconds, private, collection_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (question, answer, seconds, private, collection_id, now()))
        return Card(cur.lastrowid, question, answer, seconds=seconds, private=private,
                    collection_id=collection_id)

    def update_card(self, card_id: int, question: str, answer: str, seconds: int | str,
                    private: bool | None = None, collection_id: int | None = None) -> None:
        """Leaves the private mark and collection as they were if they aren't given."""
        question, answer, seconds = self._clean(question, answer, seconds)
        with self.db:
            self.db.execute("UPDATE cards SET question = ?, answer = ?, seconds = ?,"
                            " private = COALESCE(?, private),"
                            " collection_id = COALESCE(?, collection_id) WHERE id = ?",
                            (question, answer, seconds, private, collection_id, card_id))

    @staticmethod
    def _clean(question: str, answer: str, seconds: int | str) -> tuple[str, str, int]:
        question, answer = question.strip(), answer.strip()
        if not question or not answer:
            raise ValueError("A card needs both a question and an answer.")
        try:
            seconds = int(str(seconds).strip() or DEFAULT_SECONDS)  # blank means the default
        except ValueError:
            seconds = 0
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise ValueError(f"The timer must be {MIN_SECONDS} to {MAX_SECONDS} whole seconds.")
        return question, answer, seconds

    def delete_card(self, card_id: int) -> None:
        with self.db:
            self.db.execute("DELETE FROM cards WHERE id = ?", (card_id,))

    def card(self, card_id: int) -> Card | None:
        row = self.db.execute(
            f"SELECT {CARD_COLUMNS} FROM cards WHERE id = ?",
            (card_id,)).fetchone()
        return Card(*row) if row else None

    def cards(self, include_private: bool = True, collection_id: int | None = None) -> list[Card]:
        """The cards of one collection, or of all of them."""
        return [Card(*row) for row in self.db.execute(
            f"SELECT {CARD_COLUMNS} FROM cards WHERE (? OR NOT private)"
            " AND collection_id = COALESCE(?, collection_id) ORDER BY id",
            (include_private, collection_id))]

    def record_attempt(self, card: Card, v: Verdict) -> int:
        """Saves both answers and, if no point was won, counts a miss against the card."""
        with self.db:
            cur = self.db.execute(
                "INSERT INTO attempts (card_id, at, question, card_answer,"
                " p1_language, p1_said, p1_translation, p1_correct,"
                " p2_language, p2_said, p2_translation, p2_correct, agree, point)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (card.id, now(), card.question, card.answer,
                 v.p1.language, v.p1.said, v.p1.translation, v.p1.correct,
                 v.p2.language, v.p2.said, v.p2.translation, v.p2.correct,
                 v.agree, v.point))
            if not v.point:
                self.db.execute("UPDATE cards SET wrong_count = wrong_count + 1 WHERE id = ?",
                                (card.id,))
        return cur.lastrowid

    def record_solo_attempt(self, card: Card, verdict: SoloVerdict) -> int:
        answer = verdict.answer
        with self.db:
            cur = self.db.execute(
                "INSERT INTO solo_attempts (card_id, at, question, card_answer, language, said, correct)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (card.id, now(), card.question, card.answer, answer.language,
                 answer.said, answer.correct))
        return cur.lastrowid

    def override_attempt(self, attempt_id: int, solo: bool) -> None:
        """Marks a missed answer as correct after all."""
        with self.db:
            if solo:  # solo misses aren't counted against the card
                self.db.execute("UPDATE solo_attempts SET overridden = 1 WHERE id = ?",
                                (attempt_id,))
            else:
                self.db.execute("UPDATE cards SET wrong_count = wrong_count - 1 WHERE id ="
                                " (SELECT card_id FROM attempts WHERE id = ? AND NOT overridden)",
                                (attempt_id,))
                self.db.execute("UPDATE attempts SET overridden = 1 WHERE id = ?", (attempt_id,))

    @staticmethod
    def _game_key(mode: str, collection_id: int) -> str:
        return f"game_{mode}_{collection_id}"

    def has_game(self, mode: str, collection_id: int) -> bool:
        return bool(self.get_setting(self._game_key(mode, collection_id)))

    def save_game(self, mode: str, collection_id: int, deck: Deck) -> None:
        """Keeps an unfinished game per study mode and collection; a finished one is forgotten."""
        if not deck.queue:
            return self.clear_game(mode, collection_id)
        self.set_setting(self._game_key(mode, collection_id), json.dumps(
            {"queue": deck.queue, "done": deck.done, "points": deck.points,
             "misses": deck.misses}))

    def load_game(self, mode: str, collection_id: int, card_ids: list[int]) -> Deck | None:
        """The unfinished game, limited to `card_ids`, or None if there is nothing to resume.

        Cards that have not scored yet and are new to the game join at the end.
        """
        saved = self.get_setting(self._game_key(mode, collection_id))
        if not saved:
            return None
        game = json.loads(saved)
        queue = [i for i in game["queue"] if i in card_ids]
        new = Deck([i for i in card_ids if i not in queue and i not in game["done"]])
        deck = Deck([])
        deck.queue, deck.done = queue + new.queue, game["done"]
        deck.points, deck.misses = game["points"], game["misses"]
        return deck if deck.queue else None

    def clear_game(self, mode: str, collection_id: int) -> None:
        with self.db:
            self.db.execute("DELETE FROM settings WHERE key = ?",
                            (self._game_key(mode, collection_id),))

    def get_setting(self, key: str, default: str = "") -> str:
        row = self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))

    def close(self) -> None:
        self.db.close()


class Deck:
    """One run through the cards: each stays in until it wins a point."""

    def __init__(self, card_ids: list[int], rng: random.Random | None = None):
        self.queue = list(card_ids)
        (rng or random).shuffle(self.queue)
        self.done: list[int] = []  # cards that have won their point
        self.points = 0
        self.misses = 0

    def current(self) -> int | None:
        return self.queue[0] if self.queue else None

    def finish_current(self, point: bool) -> None:
        card_id = self.queue.pop(0)
        if point:
            self.points += 1
            self.done.append(card_id)
        else:
            self.misses += 1
            self.queue.insert(min(RETURN_AFTER, len(self.queue)), card_id)

    def override_miss(self, card_id: int) -> None:
        """Turns a card's just-counted miss into its point."""
        self.queue.remove(card_id)
        self.done.append(card_id)
        self.points += 1
        self.misses -= 1
