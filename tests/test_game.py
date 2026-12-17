import json
import random
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game_ai import GameAI  # noqa: E402
from game_store import Card, Deck, PlayerAnswer, SoloVerdict, Store, Verdict  # noqa: E402
from music import SONGS, parse_melody, playlist  # noqa: E402
from sound import (RATE, SONG_SECONDS, Mixer, applause_sound, miss_sound,  # noqa: E402
                   turn_alert, turn_sound)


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

    def test_solo_attempts_survive_reopening_separately_from_two_player_attempts(self):
        card = self.store.add_card("Capital of France?", "Paris")
        self.store.record_attempt(card, verdict(True, False, False))
        self.store.db.execute("DROP TABLE solo_attempts")  # Database created before solo mode.
        self.reopen()
        self.store.record_solo_attempt(card, SoloVerdict(PlayerAnswer("es", "Madrid"), "No", "París"))
        self.store.record_solo_attempt(
            card, SoloVerdict(PlayerAnswer("es", "París", correct=True), "Sí", "París"))
        self.reopen()
        rows = self.store.db.execute(
            "SELECT card_id, language, said, correct FROM solo_attempts ORDER BY id").fetchall()
        self.assertEqual(rows, [(card.id, "es", "Madrid", 0), (card.id, "es", "París", 1)])
        self.assertEqual(self.store.db.execute("SELECT point FROM attempts").fetchall(), [(0,)])
        self.assertEqual(self.store.card(card.id).wrong_count, 1)

    def test_miss_marked_correct_is_uncounted_and_remembered(self):
        card = self.store.add_card("Q", "A")
        for table in ("attempts", "solo_attempts"):  # Database created before overrides.
            self.store.db.execute(f"ALTER TABLE {table} DROP COLUMN overridden")
        self.reopen()
        two = self.store.record_attempt(card, verdict(True, False, False))
        solo = self.store.record_solo_attempt(
            card, SoloVerdict(PlayerAnswer("en", "A"), "No", "A"))
        for _ in range(2):  # a repeat changes nothing
            self.store.override_attempt(two, solo=False)
        self.store.override_attempt(solo, solo=True)
        self.reopen()
        self.assertEqual(self.store.card(card.id).wrong_count, 0)
        for table in ("attempts", "solo_attempts"):
            self.assertEqual(
                self.store.db.execute(f"SELECT overridden FROM {table}").fetchall(), [(1,)])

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
        self.assertTrue(card.private)
        self.reopen()  # adding the column only happens once
        self.assertEqual(len(self.store.cards()), 1)

    def test_private_cards_can_be_left_out(self):
        private = self.store.add_card("Q1", "A")
        public = self.store.add_card("Q2", "A", private=False)
        self.reopen()
        self.assertEqual([c.id for c in self.store.cards()], [private.id, public.id])
        self.assertEqual([c.id for c in self.store.cards(include_private=False)], [public.id])
        self.store.update_card(public.id, "Q2", "A", 20)  # not given: the mark stays
        self.assertFalse(self.store.card(public.id).private)
        self.store.update_card(public.id, "Q2", "A", 20, True)
        self.assertEqual(self.store.cards(include_private=False), [])

    def test_unfinished_game_survives_reopening(self):
        ids = [self.store.add_card(f"Q{i}", "A").id for i in range(5)]
        deck = Deck(ids, random.Random(1))
        deck.finish_current(True)
        deck.finish_current(False)
        self.store.save_game("two", 1, deck)
        self.reopen()
        saved = self.store.load_game("two", 1, ids)
        self.assertEqual((saved.queue, saved.done, saved.points, saved.misses),
                         (deck.queue, deck.done, 1, 1))
        self.assertIsNone(self.store.load_game("solo", 1, ids))
        self.store.clear_game("two", 1)
        self.assertIsNone(self.store.load_game("two", 1, ids))

    def test_resumed_game_follows_the_cards_now_allowed(self):
        deck = Deck([1, 2, 3], random.Random(1))
        deck.finish_current(True)
        first, second = deck.queue
        self.store.save_game("two", 1, deck)
        saved = self.store.load_game("two", 1, [*deck.done, second, 4])  # one removed, one added
        self.assertEqual(saved.queue, [second, 4])
        self.assertIsNone(self.store.load_game("two", 1, deck.done))

    def test_finished_game_is_not_resumed(self):
        deck = Deck([1])
        self.store.save_game("solo", 1, deck)
        deck.finish_current(True)
        self.store.save_game("solo", 1, deck)
        self.assertIsNone(self.store.load_game("solo", 1, [1, 2]))

    def test_cards_and_games_from_before_collections_go_into_general(self):
        self.store.close()
        self.path.unlink()
        old = sqlite3.connect(self.path)
        with old:
            old.execute("CREATE TABLE cards (id INTEGER PRIMARY KEY AUTOINCREMENT,"
                        " question TEXT NOT NULL, answer TEXT NOT NULL,"
                        " wrong_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)")
            old.execute("INSERT INTO cards VALUES (7, 'Q', 'A', 0, 'then')")
            old.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            old.execute("INSERT INTO settings VALUES ('game_two', ?)",
                        (json.dumps({"queue": [7], "done": [], "points": 2, "misses": 1}),))
        old.close()
        self.store = Store(self.path)
        self.reopen()  # migrating happens only once
        self.assertEqual([(c.id, c.name) for c in self.store.collections()], [(1, "General")])
        self.assertEqual([c.id for c in self.store.cards(collection_id=1)], [7])
        deck = self.store.load_game("two", 1, [7])
        self.assertEqual((deck.queue, deck.points, deck.misses), ([7], 2, 1))

    def test_each_collection_has_its_own_cards(self):
        chapter = self.store.add_collection("Chapter 2")
        first = self.store.add_card("Q1", "A")
        second = self.store.add_card("Q2", "A", collection_id=chapter.id)
        self.reopen()
        self.assertEqual([c.id for c in self.store.cards(collection_id=1)], [first.id])
        self.assertEqual([c.id for c in self.store.cards(collection_id=chapter.id)], [second.id])
        self.assertEqual(len(self.store.cards()), 2)
        self.store.update_card(second.id, "Q2", "A", 20)  # not given: it stays put
        self.assertEqual(self.store.card(second.id).collection_id, chapter.id)
        self.store.update_card(first.id, "Q1", "A", 20, collection_id=chapter.id)
        self.assertEqual(self.store.cards(collection_id=1), [])

    def test_collection_names_must_be_given_and_unique(self):
        chapter = self.store.add_collection("  Été   1 ")
        self.assertEqual(chapter.name, "Été 1")
        for bad in ("  ", "general", "été 1"):
            with self.assertRaises(ValueError):
                self.store.add_collection(bad)
        with self.assertRaises(ValueError):
            self.store.rename_collection(chapter.id, "General")
        self.store.rename_collection(chapter.id, "ÉTÉ 1")  # its own name in other letters
        self.reopen()
        self.assertEqual([c.name for c in self.store.collections()], ["General", "ÉTÉ 1"])

    def test_only_an_empty_collection_can_be_deleted_and_never_the_last(self):
        with self.assertRaises(ValueError):
            self.store.delete_collection(1)
        chapter = self.store.add_collection("Chapter 2")
        card = self.store.add_card("Q", "A", collection_id=chapter.id)
        with self.assertRaises(ValueError):
            self.store.delete_collection(chapter.id)
        self.store.save_game("two", chapter.id, Deck([card.id]))
        self.store.delete_card(card.id)
        self.store.delete_collection(chapter.id)
        self.reopen()
        self.assertEqual([c.id for c in self.store.collections()], [1])
        self.assertFalse(self.store.has_game("two", chapter.id))

    def test_each_collection_keeps_its_own_game(self):
        first, second = Deck([1]), Deck([2])
        self.store.save_game("two", 1, first)
        self.store.save_game("two", 2, second)
        self.assertEqual(self.store.load_game("two", 1, [1]).queue, [1])
        self.assertEqual(self.store.load_game("two", 2, [2]).queue, [2])
        self.store.clear_game("two", 1)
        self.assertTrue(self.store.has_game("two", 2))

    def test_blank_cards_are_rejected(self):
        for question, answer in (("", "A"), ("Q", "  ")):
            with self.assertRaises(ValueError):
                self.store.add_card(question, answer)


class SoloJudgeTest(unittest.TestCase):
    def test_solo_grades_one_transcript_and_disallows_points_for_silence(self):
        ai = GameAI.__new__(GameAI)
        ai.client = Mock()
        create = ai.client.chat.completions.create
        card = Card(1, "Capital of France?", "Paris")
        cases = (("París", True, True), ("Madrid", False, False), ("", True, False))
        for transcript, model_correct, correct in cases:
            with self.subTest(transcript=transcript):
                payload = {"correct": model_correct, "reason": "Comentario",
                           "card_answer_translation": "París"}
                create.reset_mock(return_value=True)
                create.return_value = SimpleNamespace(choices=[
                    SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

                result = ai.judge_solo(card, transcript, "es")

                self.assertEqual(result.answer, PlayerAnswer("es", transcript, correct=correct))
                self.assertEqual(result.card_answer_translation, "París")
                self.assertEqual(result.reason, "Comentario")
                create.assert_called_once()
                messages = create.call_args.kwargs["messages"]
                self.assertIn("Spanish", messages[0]["content"])
                self.assertEqual(json.loads(messages[1]["content"]), {
                    "question": card.question, "card_answer": card.answer, "transcript": transcript})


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

    def test_overridden_miss_scores_the_card(self):
        deck = Deck(list(range(6)), random.Random(1))
        missed = deck.current()
        deck.finish_current(False)
        deck.override_miss(missed)
        self.assertNotIn(missed, deck.queue)
        self.assertEqual((deck.done, deck.points, deck.misses), ([missed], 1, 0))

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
    def test_turn_alert_is_the_trimmed_name_then_the_chime(self):
        silence = np.zeros(RATE, dtype=np.float32)
        voice = np.full(RATE // 4, 0.5, dtype=np.float32)
        alert = turn_alert(np.concatenate([silence, voice, silence]))
        chime = turn_sound()
        np.testing.assert_array_equal(alert[-len(chime):], chime)
        self.assertLess(len(alert), len(voice) + len(chime) + RATE // 10)
        np.testing.assert_array_equal(turn_alert(), chime)

    def test_music_and_effects_are_audible_and_do_not_clip(self):
        sounds = [turn_sound(), applause_sound(), miss_sound(), *playlist()]
        for i, sound in enumerate(sounds):
            peak = np.abs(sound).max()
            self.assertTrue(0.1 < peak < 1.0, f"sound {i} peaks at {peak}")

    def test_there_are_ten_songs_with_whole_bars(self):
        self.assertEqual(len({song.name for song in SONGS}), 10)
        for song in SONGS:
            bars = parse_melody(song.melody)
            self.assertEqual(len(bars), len(song.chords.split()), song.name)
            for bar in bars:
                self.assertEqual(sum(beats for _, beats in bar), 4, song.name)

    def test_every_song_gets_a_turn_and_none_plays_twice_running(self):
        mixer = Mixer([np.zeros(SONG_SECONDS * RATE, dtype=np.float32) for _ in range(3)])
        played = [mixer.song]
        for _ in range(29):
            mixer.render(SONG_SECONDS * RATE)
            played.append(mixer.song)
        self.assertEqual(set(played[:3]), {0, 1, 2})
        self.assertTrue(all(a != b for a, b in zip(played, played[1:])))

    def test_held_or_switched_off_music_is_silent(self):
        for setting in ("held", "off"):
            mixer = Mixer(playlist())
            mixer.render(RATE)  # past the song's quiet start
            self.assertTrue(np.any(mixer.render(RATE)))
            if setting == "held":
                mixer.held = True
            else:
                mixer.music_on = False
            mixer.render(RATE // 2)  # fade out
            self.assertFalse(np.any(mixer.render(RATE)))

    def test_play_returns_when_the_sound_has_been_rendered(self):
        mixer = Mixer(playlist(), music_on=False)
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
