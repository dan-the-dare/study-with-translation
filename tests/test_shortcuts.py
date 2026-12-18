import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from study_game import App, GameScreen, SAVE_KEY, SourceChoice, Store, set_enabled  # noqa: E402


class ShortcutTest(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(self.root.destroy)
        self.root.geometry("640x560")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = Store(Path(tmp.name) / "cards.db")
        self.addCleanup(store.close)
        store.add_card("One plus one?", "Two")
        self.app = App(self.root, store, Mock(), [SourceChoice("Test", "mic")], Mock(music_on=False))
        self.root.update()
        self.root.focus_force()
        self.root.update()
        self.enterContext(patch("study_game.AudioSource"))
        self.enterContext(patch.object(GameScreen, "_read"))
        self.enterContext(patch.object(GameScreen, "_prepare_name_voices"))

    def key(self, key, state=0):
        for event in ("KeyPress", "KeyRelease"):
            (self.root.focus_get() or self.root).event_generate(f"<{event}-{key}>", state=state)
            self.root.update()

    def test_primary_action_follows_the_turn_and_does_not_repeat(self):
        self.assertIn("[Enter]", self.app.screen.start_btn["text"])
        self.key("Return")
        game = self.app.screen
        game.body.focus_force()
        game._main("Checking answer…")
        self.assertNotIn("[Space]", game.main_btn["text"])
        self.key("space")
        done, advance = Mock(), Mock()
        game._main("Done", done)
        game.body.event_generate("<KeyPress-space>")
        game._main("Next card", advance)
        game.body.event_generate("<KeyPress-space>")
        game.body.event_generate("<KeyRelease-space>")
        done.assert_called_once_with()
        advance.assert_not_called()
        self.assertIn("[Space]", game.main_btn["text"])
        self.key("space")
        advance.assert_called_once_with()
        self.key("Escape")
        self.assertEqual(self.app.screen.start_btn["text"], "Resume game [Enter]")

    def test_hidden_and_disabled_controls_do_not_fire(self):
        self.key("Return")
        game = self.app.screen
        game.replay_btn.command = Mock()
        game.override_btn.command = Mock()
        set_enabled(game.replay_btn, False)
        self.key("r")
        self.key("c")
        game.replay_btn.command.assert_not_called()
        game.override_btn.command.assert_not_called()
        set_enabled(game.replay_btn, True)
        game.override_btn.pack(side="left", padx=8)
        game._main("See the score ▶", Mock())
        self.root.update()
        self.key("r")
        self.key("c")
        game.replay_btn.command.assert_called_once_with()
        game.override_btn.command.assert_called_once_with()
        for btn in game.shortcuts.values():
            self.assertIn(f"[{btn.shortcut}]", btn["text"])
            self.assertGreaterEqual(btn.winfo_width(), btn.winfo_reqwidth())

    def test_card_editor_owns_the_keyboard(self):
        self.key("Return")
        game = self.app.screen
        game._main("Next card", Mock())
        self.key("e")
        editor = game.fix
        editor.shortcuts[SAVE_KEY].command = Mock()
        for key in ("m", "space", "r", "e", "c"):
            self.key(key)
        self.assertIn("m rec", editor.question.get("1.0", "end"))
        game.main_btn.command.assert_not_called()
        self.assertFalse(self.app.mixer.music_on)
        self.key("s", state=8 if sys.platform == "darwin" else 4)
        editor.shortcuts[SAVE_KEY].command.assert_called_once_with()
        self.key("Escape")
        self.assertIsNone(game.fix)
        self.assertIs(self.app.screen, game)
        self.key("m")
        self.assertTrue(self.app.mixer.music_on)
        self.assertIn("[M]", game.shortcuts["M"]["text"])
