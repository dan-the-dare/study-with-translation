import random
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game_store import Deck, PlayerAnswer, Store, Verdict  # noqa: E402
from game_audio import LANG_NAMES  # noqa: E402
from sound import (RATE, TURN_PHRASES, Mixer, miss_sound, music_loop,  # noqa: E402
                   point_sound, turn_sound)


def verdict(p1: bool, p2: bool, agree: bool) -> Verdict:
    return Verdict(PlayerAnswer("en", "Paris", "Paris", p1),
                   PlayerAnswer("es", "París", "Paris", p2), agree)


class StoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data" / "study.db"
        self.store = Store(self.path)
        self.addCleanup(lambda: self.store.close())

    def reopen(self):
        self.store.close()
        self.store = Store(self.path)

    def test_cards_answers_and_settings_survive_reopening(self):
        card = self.store.add_card("  Capital of France? ", "Paris")
        self.store.record_attempt(card, verdict(True, False, False))
        self.store.set_setting("p1", "fr")
        self.store.set_setting("p1", "ja")
        self.reopen()
        saved = self.store.card(card.id)
        self.assertEqual((saved.question, saved.answer, saved.wrong_count),
                         ("Capital of France?", "Paris", 1))
        self.assertEqual(self.store.get_setting("p1"), "ja")
        row = self.store.db.execute("SELECT p1_said, p2_said, point FROM attempts").fetchall()
        self.assertEqual(row, [("Paris", "París", 0)])

    def test_point_needs_both_correct_and_agreeing(self):
        card = self.store.add_card("Q", "A")
        for p1, p2, agree in ((False, False, True), (True, False, False), (True, True, False)):
            v = verdict(p1, p2, agree)
            self.assertFalse(v.point)
            self.store.record_attempt(card, v)
        self.assertEqual(self.store.card(card.id).wrong_count, 3)
        self.store.record_attempt(card, verdict(True, True, True))
        self.assertEqual(self.store.card(card.id).wrong_count, 3)

    def test_edit_and_delete(self):
        card = self.store.add_card("Q", "A")
        self.store.update_card(card.id, "Q2", "A2", "90")
        self.assertEqual(self.store.card(card.id).question, "Q2")
        self.assertEqual(self.store.card(card.id).seconds, 90)
        self.store.record_attempt(card, verdict(True, True, True))
        self.store.delete_card(card.id)
        self.reopen()
        self.assertEqual(self.store.cards(), [])
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0], 1)

    def test_timer_defaults_to_20_and_rejects_nonsense(self):
        self.assertEqual(self.store.add_card("Q", "A").seconds, 20)
        self.assertEqual(self.store.add_card("Q", "A", "  ").seconds, 20)
        for bad in ("abc", "1.5", 4, 301):
            with self.assertRaises(ValueError):
                self.store.add_card("Q", "A", bad)

    def test_cards_saved_before_timers_get_the_default(self):
        self.store.close()
        self.path.unlink()
        old = sqlite3.connect(self.path)
        with old:
            old.execute("CREATE TABLE cards (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                        " question TEXT NOT NULL, answer TEXT NOT NULL,"
                        " wrong_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)")
            old.execute("INSERT INTO cards VALUES (7, 'Q', 'A', 3, 'then')")
        old.close()
        self.store = Store(self.path)
        card = self.store.card(7)
        self.assertEqual((card.question, card.wrong_count, card.seconds), ("Q", 3, 20))
        self.reopen()  # adding the column only happens once
        self.assertEqual(len(self.store.cards()), 1)

    def test_blank_cards_are_rejected(self):
        for question, answer in (("", "A"), ("Q", "  ")):
            with self.assertRaises(ValueError):
                self.store.add_card(question, answer)


class DeckTest(unittest.TestCase):
    def test_each_new_game_is_shuffled(self):
        rng = random.Random(1)
        orders = {tuple(Deck(list(range(8)), rng).queue) for _ in range(5)}
        self.assertEqual(len(orders), 5)

    def test_missed_card_returns_after_three_others(self):
        deck = Deck(list(range(6)), random.Random(1))
        missed = deck.current()
        deck.finish_current(False)
        self.assertEqual(deck.queue.index(missed), 3)

    def test_every_card_is_played_until_it_scores(self):
        deck = Deck([1, 2], random.Random(1))
        first = deck.current()
        deck.finish_current(False)
        deck.finish_current(True)
        self.assertEqual(deck.current(), first)
        deck.finish_current(False)
        self.assertEqual(deck.current(), first)
        deck.finish_current(True)
        self.assertIsNone(deck.current())
        self.assertEqual((deck.points, deck.misses), (2, 2))


class SoundTest(unittest.TestCase):
    def test_every_language_has_a_turn_phrase(self):
        self.assertEqual(set(TURN_PHRASES), set(LANG_NAMES))

    def test_music_and_effects_are_audible_and_do_not_clip(self):
        for make in (music_loop, turn_sound, point_sound, miss_sound):
            peak = np.abs(make()).max()
            self.assertTrue(0.1 < peak < 1.0, f"{make.__name__} peaks at {peak}")

    def test_held_or_switched_off_music_is_silent(self):
        for setting in ("held", "off"):
            mixer = Mixer(music_loop())
            self.assertTrue(np.any(mixer.render(RATE)))
            if setting == "held":
                mixer.held = True
            else:
                mixer.music_on = False
            mixer.render(RATE // 2)  # fade out
            self.assertFalse(np.any(mixer.render(RATE)))

    def test_play_returns_when_the_sound_has_been_rendered(self):
        mixer = Mixer(music_loop(), music_on=False)
        mixer.stream = object()  # stands in for an open speaker
        player = threading.Thread(target=mixer.play, args=(turn_sound(), threading.Event()))
        player.start()
        heard = []
        while player.is_alive():
            heard.append(mixer.render(2400))
            player.join(0.01)
        self.assertTrue(np.any(np.concatenate(heard)))
        self.assertEqual(mixer.voices, [])


if __name__ == "__main__":
    unittest.main()
