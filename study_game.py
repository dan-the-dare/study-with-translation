#!/usr/bin/env python3
"""
Flash card study game for one or two players.

A flash card is read aloud in both languages, each player answers out loud for up
to 20 seconds (or what the card allows), and the answers are translated into a common language and judged.
The players win a point when both match the card's answer and each other.

Usage:
    pipenv run start

Requires OPENAI_API_KEY in the environment (or in a .env file next to this
script; `pipenv run` loads it automatically).
"""

from __future__ import annotations

import argparse
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import messagebox, simpledialog

from game_ai import GameAI
from game_store import (DEFAULT_SECONDS, FIRST_COLLECTION_ID, Card, Deck, SoloVerdict, Store,
                        Verdict)
from game_audio import LANG_NAMES, SAMPLE_RATE, AudioSource, SourceChoice, list_microphones
from music import playlist
from sound import Mixer, applause_sound, miss_sound, turn_alert

BG, PANEL = "#111111", "#1c1c1c"
FG, GREY = "#ffffff", "#a8a8a8"
GREEN, ORANGE, RED = "#7ddc7d", "#ffb74d", "#ff7961"
BTN_BG, BTN_OFF = "#2a2a2a", "#555555"


def button(parent, text: str, command, primary: bool = False) -> tk.Label:
    """A flat clickable label (tk.Button ignores colours on macOS)."""
    btn = tk.Label(parent, text=text, padx=14, pady=6, font=("Helvetica", -16))
    btn.command, btn.primary = command, primary
    btn.bind("<Button-1>", lambda _e: btn.enabled and btn.command())
    set_enabled(btn, True)
    return btn


def set_enabled(btn: tk.Label, enabled: bool) -> None:
    btn.enabled = enabled
    bg, fg = (GREEN, BG) if btn.primary and enabled else (BTN_BG, FG if enabled else BTN_OFF)
    btn.configure(bg=bg, fg=fg, cursor="hand2" if enabled else "arrow")


def label(parent, text: str = "", size: int = 16, fg: str = FG, bold: bool = False) -> tk.Label:
    font = ("Helvetica", -size, "bold") if bold else ("Helvetica", -size)
    return tk.Label(parent, text=text, bg=BG, fg=fg, font=font, anchor="w", justify="left")


def collection_options(store: Store) -> dict[str, str]:
    """For a Picker, whose keys are strings."""
    return {str(c.id): c.name for c in store.collections()}


def chosen_collection(store: Store) -> str:
    """The collection last studied or edited, or the first if that one is gone."""
    options = collection_options(store)
    saved = store.get_setting("collection")
    return saved if saved in options else next(iter(options))


SAVE_KEY = "⌘S" if sys.platform == "darwin" else "Ctrl+S"


def caption(btn: tk.Label, text: str) -> None:
    hint = f" [{btn.shortcut}]" if text and btn.enabled else ""
    btn.configure(text=text + hint)


class ShortcutFrame(tk.Frame):
    """Only the visible screen (or its card editor) handles shortcuts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shortcuts = {}

    def action(self, parent, key, text, command, primary=False):
        btn = button(parent, text, command, primary)
        btn.shortcut = key
        btn.configure(padx=6, font=("Helvetica", -15))
        caption(btn, text)
        self.shortcuts[key] = btn
        return btn


def music_button(screen, parent, app: "App") -> tk.Label:
    def text() -> str:
        return f"♫ Music: {'on' if app.mixer.music_on else 'off'}"

    def toggle() -> None:
        app.toggle_music()
        caption(btn, text())

    btn = screen.action(parent, "M", text(), toggle)
    return btn


class Picker:
    """A button showing the chosen option that opens a menu of the others."""

    def __init__(self, parent, options: dict[str, str], value: str, on_change=None):
        self.options, self.value = options, value
        self.on_change = on_change
        self.widget = button(parent, "", self._open)
        self._show()

    def set(self, value: str, options: dict[str, str] | None = None) -> None:
        """Changes what is shown without calling `on_change`."""
        self.value, self.options = value, options or self.options
        self._show()

    def _show(self) -> None:
        self.widget.configure(text=f"{self.options[self.value]} ▾")

    def _open(self) -> None:
        menu = tk.Menu(self.widget, tearoff=0)
        for key, name in self.options.items():
            menu.add_command(label=("✓ " if key == self.value else "    ") + name,
                             command=lambda k=key: self._choose(k))
        try:
            menu.tk_popup(self.widget.winfo_rootx(),
                          self.widget.winfo_rooty() + self.widget.winfo_height())
        finally:
            menu.grab_release()

    def _choose(self, key: str) -> None:
        self.value = key
        self._show()
        if self.on_change is not None:
            self.on_change()


class SetupScreen(ShortcutFrame):
    def __init__(self, app: "App"):
        super().__init__(app.root, bg=BG)
        self.app = app
        store = app.store
        label(self, "Study together", 30, bold=True).pack(anchor="w", pady=(0, 16))

        languages = dict(sorted(LANG_NAMES.items(), key=lambda kv: kv[1]))
        form = tk.Frame(self, bg=BG)
        form.pack(anchor="w")
        modes = {"two": "Two players", "solo": "One player"}
        mode = store.get_setting("mode", "two")
        self.mode = Picker(form, modes, mode if mode in modes else "two", self._update_mode)
        self._row(form, 0, "Study mode", self.mode.widget)
        self.pickers = {}
        self.language_rows = {}
        self.names = {}
        self.name_rows = []
        rows = (("p1", "Player 1 speaks", "en"), ("p2", "Player 2 speaks", "es"),
                ("common", "Compare answers in", "en"), ("solo_language", "Study language", "en"))
        row = 1
        for key, text, default in rows:
            if key in ("p1", "p2"):
                entry = tk.Entry(
                    form, width=18, bg=PANEL, fg=FG, insertbackground=FG, borderwidth=0,
                    highlightthickness=1, highlightbackground=BTN_BG, highlightcolor=GREEN,
                    font=("Helvetica", -16))
                entry.insert(0, store.get_setting(f"{key}_name"))
                self.names[key] = entry
                self.name_rows.append(self._row(form, row, f"Player {key[1]} name", entry))
                row += 1
            saved = store.get_setting(key, default)
            self.pickers[key] = Picker(form, languages, saved if saved in LANG_NAMES else default)
            self.language_rows[key] = self._row(form, row, text, self.pickers[key].widget)
            row += 1

        self.sources = {c.label: c for c in app.microphones}
        saved = store.get_setting("microphone")
        names = {name: name for name in self.sources}
        self.mic = Picker(form, names, saved if saved in names else next(iter(names)))
        self._row(form, row, "Microphone", self.mic.widget)

        row += 1
        self.collection = Picker(form, collection_options(store), chosen_collection(store),
                                 self._choose_collection)
        self._row(form, row, "Collection", self.collection.widget)

        row += 1
        card_sets = {"all": "All cards", "public": "Only cards without private info"}
        saved = store.get_setting("cards", "all")
        # Anything unrecognised falls back to the set that shows less.
        self.card_set = Picker(form, card_sets, saved if saved in card_sets else "public",
                               self.refresh)
        self._row(form, row, "Cards to study", self.card_set.widget)

        self.count = label(self, "", fg=GREY)
        self.count.pack(anchor="w", pady=(16, 8))
        self.saved = label(self, "", fg=GREEN)
        self.saved.pack(anchor="w", pady=(0, 8))
        buttons = tk.Frame(self, bg=BG)
        buttons.pack(anchor="w")
        self.start_btn = self.action(buttons, "Enter", "Start studying", self.start, primary=True)
        self.start_btn.pack(side="left")
        self.reset_btn = self.action(buttons, "N", "New game state", self.reset_game)
        self.reset_btn.pack(side="left", padx=(8, 0))
        self.action(buttons, "E", "Edit cards", app.show_editor).pack(side="left", padx=8)
        music_button(self, buttons, app).pack(side="left")
        self._update_mode()

    @staticmethod
    def _row(form, row: int, text: str, widget: tk.Widget) -> tuple[tk.Label, tk.Widget]:
        caption = label(form, text)
        caption.grid(row=row, column=0, sticky="w", pady=4, padx=(0, 16))
        widget.grid(row=row, column=1, sticky="w", pady=4)
        return caption, widget

    def _update_mode(self) -> None:
        solo = self.mode.value == "solo"
        for key, widgets in self.language_rows.items():
            for widget in widgets:
                if solo == (key == "solo_language"):
                    widget.grid()
                else:
                    widget.grid_remove()
        for widgets in self.name_rows:
            for widget in widgets:
                widget.grid_remove() if solo else widget.grid()
        self.refresh()  # each mode has its own saved game

    def _choose_collection(self) -> None:
        self.app.store.set_setting("collection", self.collection.value)
        self.refresh()

    def refresh(self) -> None:
        collection_id = int(self.collection.value)
        cards = self.app.store.cards(collection_id=collection_id)
        total, public = len(cards), sum(not c.private for c in cards)
        text = (f"{total} card{'' if total == 1 else 's'} in this collection,"
                f" {public} without private info"
                if total else "No cards in this collection. Add some with Edit cards.")
        usable = total if self.card_set.value == "all" else public
        if total and not usable:
            text += ". Untick them in Edit cards, or study all cards."
        self.count.configure(text=text)
        set_enabled(self.start_btn, usable > 0)

        include_private = self.card_set.value == "all"
        deck = self.app.store.load_game(
            self.mode.value, collection_id,
            [c.id for c in cards if include_private or not c.private])
        caption(self.start_btn, "Resume game" if deck else "Start studying")
        set_enabled(self.reset_btn, self.app.store.has_game(self.mode.value, collection_id))
        left = len(deck.queue) if deck else 0
        self.saved.configure(
            text=f"Game in progress: {deck.points} point{'' if deck.points == 1 else 's'}, "
                 f"{deck.misses} miss{'' if deck.misses == 1 else 'es'}, "
                 f"{left} card{'' if left == 1 else 's'} left." if deck else "")

    def reset_game(self) -> None:
        if messagebox.askyesno("New game state",
                               "Forget the game in progress and start over?", parent=self):
            self.app.store.clear_game(self.mode.value, int(self.collection.value))
            self.refresh()

    def start(self) -> None:
        store = self.app.store
        store.set_setting("mode", self.mode.value)
        store.set_setting("microphone", self.mic.value)
        store.set_setting("cards", self.card_set.value)
        store.set_setting("collection", self.collection.value)
        collection_id = int(self.collection.value)
        include_private = self.card_set.value == "all"
        if self.mode.value == "solo":
            language = self.pickers["solo_language"].value
            store.set_setting("solo_language", language)
            self.app.show_game((language,), language, self.sources[self.mic.value],
                               include_private=include_private, collection_id=collection_id)
        else:
            for key in ("p1", "p2", "common"):
                store.set_setting(key, self.pickers[key].value)
            names = []
            for key, entry in self.names.items():
                name = entry.get().strip()
                store.set_setting(f"{key}_name", name)
                names.append(name or f"Player {key[1]}")
            self.app.show_game((self.pickers["p1"].value, self.pickers["p2"].value),
                               self.pickers["common"].value, self.sources[self.mic.value],
                               tuple(names), include_private, collection_id)


class EditorScreen(ShortcutFrame):
    """Lists the saved cards; the fields below add a new one or edit the selected one."""

    def __init__(self, app: "App"):
        super().__init__(app.root, bg=BG)
        self.app = app
        self.editing: Card | None = None
        self.cards: list[Card] = []
        self.visible_cards: list[Card] = []

        header = tk.Frame(self, bg=BG)
        header.pack(fill="x")
        label(header, "Flash cards", 24, bold=True).pack(side="left")
        self.action(header, "Esc", "◀ Back", self.back).pack(side="right")

        chooser = tk.Frame(self, bg=BG)
        chooser.pack(fill="x", pady=(10, 0))
        label(chooser, "Collection", 13, GREY).pack(side="left", padx=(0, 8))
        options, current = collection_options(app.store), chosen_collection(app.store)
        self.shown = int(current)  # the collection whose cards are listed
        self.collection = Picker(chooser, options, current, self._switch_collection)
        self.collection.widget.pack(side="left")
        button(chooser, "New", self.new_collection).pack(side="left", padx=(8, 0))
        button(chooser, "Rename", self.rename_collection).pack(side="left", padx=8)
        self.delete_collection_btn = button(chooser, "Delete collection", self.delete_collection)
        self.delete_collection_btn.pack(side="left")

        # Packed from the bottom up so the card list takes whatever height is left.
        buttons = tk.Frame(self, bg=BG)
        buttons.pack(side="bottom", fill="x", pady=(10, 0))
        self.save_btn = self.action(buttons, SAVE_KEY, "Add card", self.save, primary=True)
        self.save_btn.pack(side="left")
        button(buttons, "New card", self.clear).pack(side="left", padx=8)
        self.delete_btn = button(buttons, "Delete", self.delete)
        self.delete_btn.pack(side="left")
        self.note = label(buttons, "", fg=GREY)
        self.note.pack(side="left", padx=12)

        timer = tk.Frame(self, bg=BG)
        timer.pack(side="bottom", fill="x", pady=(8, 0))
        label(timer, "Seconds to answer", 13, GREY).pack(side="left")
        self.seconds = tk.Entry(
            timer, width=5, bg=PANEL, fg=FG, insertbackground=FG, borderwidth=0,
            highlightthickness=1, highlightbackground=BTN_BG, highlightcolor=GREEN,
            font=("Helvetica", -15), justify="center")
        self.seconds.pack(side="left", padx=8, ipady=3)
        self.private = True
        self.private_btn = button(timer, "", self._toggle_private)
        self.private_btn.pack(side="left", padx=8)
        label(timer, "In collection", 13, GREY).pack(side="left", padx=(8, 8))
        self.card_collection = Picker(timer, options, current)
        self.card_collection.widget.pack(side="left")

        self.answer = self._field("Answer")
        self.question = self._field("Question")

        search = tk.Frame(self, bg=BG)
        search.pack(fill="x", pady=(10, 0))
        label(search, "Filter cards", 13, GREY).pack(side="left", padx=(0, 8))
        self.filter_var = tk.StringVar()
        self.filter_entry = tk.Entry(
            search, textvariable=self.filter_var, bg=PANEL, fg=FG,
            insertbackground=FG, borderwidth=0, highlightthickness=1,
            highlightbackground=BTN_BG, highlightcolor=GREEN, font=("Helvetica", -15))
        self.filter_entry.pack(side="left", fill="x", expand=True, ipady=4)
        self.filter_var.trace_add("write", self._filter_changed)

        self.listbox = tk.Listbox(
            self, bg=PANEL, fg=FG, selectbackground="#3a5a3a", selectforeground=FG,
            highlightthickness=0, borderwidth=0, font=("Helvetica", -15), activestyle="none",
            exportselection=False)
        self.listbox.pack(fill="both", expand=True, pady=10)
        self.listbox.bind("<<ListboxSelect>>", self.select)
        self.reload()
        self._fill(None)
        self.question.focus_set()

    def _field(self, title: str) -> tk.Text:
        text = tk.Text(self, height=3, wrap="word", bg=PANEL, fg=FG, insertbackground=FG,
                       highlightthickness=1, highlightbackground=BTN_BG, highlightcolor=GREEN,
                       borderwidth=0, padx=8, pady=6, font=("Helvetica", -15), undo=True)
        text.pack(side="bottom", fill="x")
        label(self, title, 13, GREY).pack(side="bottom", anchor="w", pady=(6, 2))

        def focus_next(event):
            event.widget.tk_focusNext().focus_set()
            return "break"

        text.bind("<Tab>", focus_next)
        return text

    def reload(self) -> None:
        self.cards = self.app.store.cards(collection_id=self.shown)
        set_enabled(self.delete_collection_btn,
                    not self.cards and len(self.collection.options) > 1)
        self._filter_changed()

    def _filter_changed(self, *_args) -> None:
        query = self.filter_var.get().strip().casefold()
        self.visible_cards = [
            card for card in self.cards
            if not query or query in card.question.casefold() or query in card.answer.casefold()
        ]
        self.listbox.delete(0, "end")
        for c in self.visible_cards:
            missed = f"   (missed {c.wrong_count}×)" if c.wrong_count else ""
            timer = f"   [{c.seconds}s]" if c.seconds != DEFAULT_SECONDS else ""
            lock = "🔒 " if c.private else ""
            self.listbox.insert("end", lock + " ".join(c.question.split()) + timer + missed)

    def _show_collection(self, collection_id: int) -> None:
        """Lists that collection's cards and starts a new card in it."""
        self.shown = collection_id
        self.app.store.set_setting("collection", str(collection_id))
        options = collection_options(self.app.store)
        self.collection.set(str(collection_id), options)
        self.card_collection.set(str(collection_id), options)
        self.filter_var.set("")
        self.reload()
        self._fill(None)

    def _switch_collection(self) -> None:
        if not self._ok_to_discard():
            self.collection.set(str(self.shown))
            return
        self.note.configure(text="")
        self._show_collection(int(self.collection.value))

    def _ask_name(self, title: str, initial: str = "") -> str | None:
        return simpledialog.askstring(title, "Collection name", initialvalue=initial, parent=self)

    def new_collection(self) -> None:
        if not self._ok_to_discard():
            return
        name = self._ask_name("New collection")
        if name is None:
            return
        try:
            collection = self.app.store.add_collection(name)
        except ValueError as e:
            self.note.configure(text=str(e), fg=ORANGE)
            return
        self._show_collection(collection.id)
        self.note.configure(text="Collection added.", fg=GREEN)

    def rename_collection(self) -> None:
        name = self._ask_name("Rename collection", self.collection.options[str(self.shown)])
        if name is None:
            return
        try:
            self.app.store.rename_collection(self.shown, name)
        except ValueError as e:
            self.note.configure(text=str(e), fg=ORANGE)
            return
        # Only the names change, so a card being typed is left alone.
        options = collection_options(self.app.store)
        self.collection.set(self.collection.value, options)
        self.card_collection.set(self.card_collection.value, options)
        self.note.configure(text="Collection renamed.", fg=GREEN)

    def delete_collection(self) -> None:
        name = self.collection.options[str(self.shown)]
        if not self._ok_to_discard() or not messagebox.askyesno(
                "Delete collection", f"Delete the empty collection {name}?", parent=self):
            return
        try:
            self.app.store.delete_collection(self.shown)
        except ValueError as e:
            self.note.configure(text=str(e), fg=ORANGE)
            return
        self._show_collection(self.app.store.collections()[0].id)
        self.note.configure(text="Collection deleted.", fg=GREY)

    def _values(self) -> tuple[str, str, str, bool, int]:
        return (self.question.get("1.0", "end").strip(), self.answer.get("1.0", "end").strip(),
                self.seconds.get().strip(), self.private, int(self.card_collection.value))

    def _set_private(self, private: bool) -> None:
        self.private = private
        self.private_btn.configure(text=f"{'☑' if private else '☐'} Contains private info")

    def _toggle_private(self) -> None:
        self._set_private(not self.private)

    def _fill(self, card: Card | None) -> None:
        self.editing = card
        for field, value in ((self.question, card.question if card else ""),
                             (self.answer, card.answer if card else "")):
            field.delete("1.0", "end")
            field.insert("1.0", value)
            field.edit_reset()
        self.seconds.delete(0, "end")
        self.seconds.insert(0, str(card.seconds if card else DEFAULT_SECONDS))
        self._set_private(card.private if card else True)
        self.card_collection.set(str(card.collection_id if card else self.shown))
        caption(self.save_btn, "Save changes" if card else "Add card")
        set_enabled(self.delete_btn, card is not None)

    def _unsaved(self) -> bool:
        card = self.editing
        before = ((card.question, card.answer, str(card.seconds), card.private,
                   card.collection_id) if card
                  else ("", "", str(DEFAULT_SECONDS), True, self.shown))
        return self._values() != before

    def _ok_to_discard(self) -> bool:
        return not self._unsaved() or messagebox.askyesno(
            "Unsaved card", "Throw away what you typed?", parent=self)

    def select(self, _event=None) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        card = self.visible_cards[sel[0]]
        if self.editing and card.id == self.editing.id:
            return
        if not self._ok_to_discard():
            return
        self.note.configure(text="")
        self._fill(card)

    def clear(self) -> None:
        if not self._ok_to_discard():
            return
        self.listbox.selection_clear(0, "end")
        self.note.configure(text="")
        self._fill(None)
        self.question.focus_set()

    def save(self) -> None:
        store = self.app.store
        adding = self.editing is None
        target = int(self.card_collection.value)
        try:
            if adding:
                store.add_card(*self._values())
            else:
                store.update_card(self.editing.id, *self._values())
        except ValueError as e:
            self.note.configure(text=str(e), fg=ORANGE)
            return
        self.reload()
        self._fill(None)
        self.listbox.see("end" if adding else 0)
        note = "Card added" if adding else "Saved"
        if target != self.shown:  # it isn't in this list, so say where it went
            note += f" {'to' if adding else 'and moved to'} {self.collection.options[str(target)]}"
        self.note.configure(text=f"{note}.", fg=GREEN)
        self.question.focus_set()

    def delete(self) -> None:
        if self.editing and messagebox.askyesno("Delete card", "Delete this card?", parent=self):
            self.app.store.delete_card(self.editing.id)
            self.reload()
            self._fill(None)
            self.note.configure(text="Card deleted.", fg=GREY)

    def back(self) -> None:
        if self._ok_to_discard():
            self.app.show_setup()


class CardFix(ShortcutFrame):
    """Covers the game to correct the current card's question or answer."""

    def __init__(self, game: "GameScreen", card: Card):
        super().__init__(game, bg=BG)
        self.game, self.card = game, card
        label(self, "Edit card", 24, bold=True).pack(anchor="w")
        self.question = self._field("Question", card.question)
        self.answer = self._field("Answer", card.answer)

        buttons = tk.Frame(self, bg=BG)
        buttons.pack(fill="x", pady=(12, 0))
        self.action(buttons, SAVE_KEY, "Save changes", self.save, primary=True).pack(side="left")
        self.action(buttons, "Esc", "Cancel", game.close_fix).pack(side="left", padx=8)
        self.note = label(buttons, "", fg=ORANGE)
        self.note.pack(side="left", padx=12)

        self.place(x=0, y=0, relwidth=1, relheight=1)
        self.question.focus_set()

    def _field(self, title: str, value: str) -> tk.Text:
        label(self, title, 13, GREY).pack(anchor="w", pady=(12, 2))
        text = tk.Text(self, height=5, wrap="word", bg=PANEL, fg=FG, insertbackground=FG,
                       highlightthickness=1, highlightbackground=BTN_BG, highlightcolor=GREEN,
                       borderwidth=0, padx=8, pady=6, font=("Helvetica", -15), undo=True)
        text.pack(fill="x")
        text.insert("1.0", value)
        text.edit_reset()

        def focus_next(event):
            event.widget.tk_focusNext().focus_set()
            return "break"

        text.bind("<Tab>", focus_next)
        return text

    def save(self) -> None:
        store = self.game.app.store
        try:
            store.update_card(self.card.id, self.question.get("1.0", "end"),
                              self.answer.get("1.0", "end"), self.card.seconds)
        except ValueError as e:
            self.note.configure(text=str(e))
            return
        self.game.card_fixed(store.card(self.card.id))


class GameScreen(ShortcutFrame):
    """One run through the deck.

    Each round reads the question, records each player's turn, then grades the answers.
    Network and audio workers post back with `_post`; earlier rounds are ignored.
    """

    def __init__(self, app: "App", languages: tuple[str, ...], common: str, source: SourceChoice,
                 names: tuple[str, ...] = (), include_private: bool = True,
                 collection_id: int = FIRST_COLLECTION_ID):
        super().__init__(app.root, bg=BG)
        self.app, self.languages, self.common = app, languages, common
        self.names = names  # empty in solo play
        self.solo = len(languages) == 1
        self.events: queue.Queue = queue.Queue()
        self.closed = False
        self.round = 0
        self.translations: dict[tuple[int, str, str], str] = {}  # (card, question, language)
        self.mode = "solo" if self.solo else "two"
        self.collection_id = collection_id
        ids = [c.id for c in app.store.cards(include_private, collection_id)]
        self.deck = app.store.load_game(self.mode, collection_id, ids) or Deck(ids)
        app.store.save_game(self.mode, collection_id, self.deck)
        self.card: Card | None = None
        self.scored = False  # whether this round's result has been counted
        self.attempt_id = 0  # this round's saved result
        self.fix: CardFix | None = None  # open while the card is being corrected

        self.record_lock = threading.Lock()
        self.blocks: list[np.ndarray] | None = None  # a list only while recording
        self.record_started = 0.0
        self.order: list[int] = []  # player indices in turn order for this card
        self.clips: dict[int, np.ndarray] = {}  # by player
        self.stop_sound = threading.Event()
        self.reader: threading.Thread | None = None
        self.reading = False
        self.spoken: list[np.ndarray] = []  # the question as audio, for Replay

        header = tk.Frame(self, bg=BG)
        header.pack(fill="x")
        self.score = label(header, "", 18, bold=True)
        self.action(header, "Esc", "Pause game", app.show_setup).pack(side="right")
        music_button(self, header, app).pack(side="right", padx=8)
        self.score.pack(side="left", fill="x", expand=True)
        self.score.bind("<Configure>", lambda e: self.score.configure(wraplength=max(100, e.width)))

        footer = tk.Frame(self, bg=BG)
        footer.pack(side="bottom", fill="x", pady=(8, 0))
        self.main_btn = self.action(footer, "Space", "", lambda: None, primary=True)
        self.main_btn.pack(side="left")
        self.replay_btn = self.action(footer, "R", "🔊 Replay", self.replay)
        self.replay_btn.pack(side="left", padx=8)
        self.edit_btn = self.action(footer, "E", "✎ Edit card", self.edit_card)
        self.edit_btn.pack(side="left")
        # Shown only after a miss, for when the game misunderstood.
        self.override_btn = self.action(footer, "C", "✔ Mark as correct", self.mark_correct)
        self.status = label(self, "", 15, GREY)
        self.status.pack(side="bottom", fill="x")
        self.status.bind("<Configure>",
                         lambda e: self.status.configure(wraplength=max(200, e.width - 8)))
        self.timer = label(self, "", 44, ORANGE, bold=True)
        self.timer.pack(side="bottom", anchor="w")

        self.body = tk.Text(self, wrap="word", bg=BG, fg=FG, borderwidth=0, highlightthickness=0,
                            padx=0, pady=10, cursor="arrow", state="disabled", height=1)
        self.body.pack(fill="both", expand=True)
        for tag, size, colour, bold in (
                ("question", 28, FG, True), ("heading", 20, FG, True), ("text", 17, FG, False),
                ("small", 14, GREY, False), ("missed", 15, ORANGE, True),
                ("good", 26, GREEN, True), ("bad", 26, RED, True)):
            font = ("Helvetica", -size, "bold") if bold else ("Helvetica", -size)
            self.body.tag_configure(tag, font=font, foreground=colour, spacing3=6)

        self.mic_stop = threading.Event()
        self.mic = AudioSource(source, self._on_block,
                               lambda ok, msg: self._post(None, self._mic_status, ok, msg))
        try:
            self.mic.open()
        except Exception as e:
            self.status.configure(text=f"⚠ Could not open the microphone: {e}", fg=RED)
        threading.Thread(target=self.mic.watch, args=(self.mic_stop,), daemon=True).start()
        threading.Thread(target=self._prepare_name_voices, daemon=True).start()
        self.after(50, self._poll)
        self.next_card()

    # -- threads ------------------------------------------------------------- #

    def _post(self, round_id: int | None, fn, *args) -> None:
        """Run fn(*args) on the UI thread, unless its round is over."""
        self.events.put((round_id, fn, args))

    def _poll(self) -> None:
        while not self.closed:
            try:
                round_id, fn, args = self.events.get_nowait()
            except queue.Empty:
                break
            if round_id is None or round_id == self.round:
                fn(*args)
        if not self.closed:
            self.after(50, self._poll)

    def _on_block(self, block: np.ndarray) -> None:
        with self.record_lock:
            if self.blocks is not None:
                self.blocks.append(block)

    def _mic_status(self, ok: bool, message: str) -> None:
        self.status.configure(text="" if ok else f"⚠ {message}", fg=GREY if ok else RED)

    def _prepare_name_voices(self) -> None:
        """Voices the players' names ahead of time, so turns start without a delay."""
        for name in self.names:
            self.app.name_voice(name)

    def _new_sound(self) -> threading.Event:
        """Cuts off whatever this screen is playing; the result cuts off the next sound."""
        self.stop_sound.set()
        self.stop_sound = threading.Event()
        return self.stop_sound

    def _player(self) -> int:
        """Whose turn is next (0 or 1)."""
        return self.order[len(self.clips)]

    # -- display ------------------------------------------------------------- #

    def _write(self, *parts: tuple[str, str], clear: bool = True) -> None:
        self.body.configure(state="normal")
        if clear:
            self.body.delete("1.0", "end")
        for text, tag in parts:
            self.body.insert("end", text + "\n", tag)
        self.body.configure(state="disabled")

    def _main(self, text: str, command=None) -> None:
        self.main_btn.command = command
        set_enabled(self.main_btn, command is not None)
        caption(self.main_btn, text)

    def _show_score(self) -> None:
        left = len(self.deck.queue)
        self.score.configure(text=f"Points: {self.deck.points}   ·   Misses: {self.deck.misses}"
                                  f"   ·   {left} card{'' if left == 1 else 's'} left")

    def _show_card(self) -> None:
        card = self.card
        parts = []
        if not self.solo and card.wrong_count:
            times = "time" if card.wrong_count == 1 else "times"
            parts.append((f"Missed {card.wrong_count} {times} before", "missed"))
        shown = []
        for code in self.languages:
            text = self.translations.get((card.id, card.question, code))
            if text and text not in shown:
                shown.append(text)
                parts.append((LANG_NAMES[code], "small"))
                parts.append((text, "question"))
        if not shown and not self.solo:
            parts.append((card.question, "question"))
        parts.append((f"⏱ {card.seconds} seconds to answer", "small"))
        if not self.solo:
            first = self.order[0]
            parts.append((f"\n🎲 {self.names[first]} ({LANG_NAMES[self.languages[first]]}) answers first",
                          "heading"))
        self._write(*parts)

    # -- a round -------------------------------------------------------------- #

    def next_card(self) -> None:
        self.round += 1
        self.scored = False
        self.override_btn.pack_forget()
        card_id = self.deck.current()
        self._show_score()
        if card_id is None:
            return self._finished()
        self.card = self.app.store.card(card_id)
        self.order = [0] if self.solo else random.sample((0, 1), 2)
        self.clips, self.spoken = {}, []
        self.status.configure(text="")
        self.timer.configure(text="")
        self._write(("Getting the card ready…", "small"))
        self._read(prepare=True)

    def _finished(self) -> None:
        self._write(("All cards done!", "good"),
                    (f"{self.deck.points} points, {self.deck.misses} misses along the way.", "text"))
        self.timer.configure(text="")
        self.status.configure(text="")
        set_enabled(self.replay_btn, False)
        set_enabled(self.edit_btn, False)
        self._main("Play again", lambda: self.app.restart_game())

    def edit_card(self) -> None:
        self._new_sound()  # stop reading while the card is being corrected
        self.fix = CardFix(self, self.card)

    def close_fix(self, resume_reading: bool = True) -> None:
        self.fix.destroy()
        self.fix = None
        if resume_reading and self.reading:
            self.replay()

    def card_fixed(self, card: Card) -> None:
        """Carries on with the corrected card; a counted result stays as it was."""
        old, self.card = self.card, card
        question_changed = not self.scored and card.question != old.question
        self.close_fix(resume_reading=not question_changed)
        note = "Card saved."
        if self.scored:
            note += " This result stays as scored."
        elif question_changed:
            self.next_card()  # still first in the deck: read it and take the turns again
        self.status.configure(text=note, fg=GREEN)

    def replay(self) -> None:
        with self.record_lock:
            self.blocks = None
        self.app.mixer.held = False
        self.timer.configure(text="")
        self.status.configure(text="")
        self._read(prepare=not self.spoken)  # try again if it failed the first time

    def _read(self, prepare: bool) -> None:
        """Reads the question aloud, first translating and voicing it if `prepare`."""
        stop = self._new_sound()
        self.reading = True
        self._main("Reading the question…")
        set_enabled(self.replay_btn, False)
        set_enabled(self.edit_btn, True)
        round_id, card, ai = self.round, self.card, self.app.ai
        languages = list(dict.fromkeys(self.languages))
        known = dict(self.translations)

        def work() -> None:
            spoken = list(self.spoken)
            error = None
            try:
                if prepare:
                    texts = []
                    for code in languages:
                        key = (card.id, card.question, code)
                        text = known.get(key) or ai.translate(card.question, code)
                        self._post(round_id, self.translations.__setitem__, key, text)
                        texts.append(text)
                    self._post(round_id, self._show_card)
                    spoken = [ai.speech(t) for t in dict.fromkeys(texts)]
                    self._post(round_id, setattr, self, "spoken", spoken)
                for index, audio in enumerate(spoken):
                    if stop.is_set() or (index and stop.wait(0.4)):
                        return
                    self.app.mixer.play(audio, stop)
            except Exception as e:
                print(f"reading the question failed: {e!r}", file=sys.stderr)
                error = str(e)
            self._post(round_id, self._question_read, stop, error)

        self.reader = threading.Thread(target=work, daemon=True)
        self.reader.start()

    def _question_read(self, stop: threading.Event, error: str | None) -> None:
        if stop.is_set():
            return
        self.reading = False
        if error is None:
            return self.start_turn()
        self._show_card()
        self.status.configure(text=f"⚠ Couldn't read the question aloud: {error[:150]}", fg=ORANGE)
        self._retry_turn()

    def _retry_turn(self) -> None:
        """Let the player recover from a question or microphone failure."""
        player = self._player()
        if self.solo:
            key = (self.card.id, self.card.question, self.languages[player])
            if key in self.translations:
                self._main("Try answering", self.start_turn)
            else:
                self._main("Retry question", self.replay)
        else:
            self._main(f"Try answering, {self.names[player]}",
                       self.start_turn)
        set_enabled(self.replay_btn, True)
        set_enabled(self.edit_btn, True)
        self.timer.configure(text="")

    def start_turn(self) -> None:
        """Alerts the player (by name when there are two), then starts recording."""
        player = self._player()
        stop = self._new_sound()
        self.app.mixer.held = True  # no music until the answer is recorded
        self._main("Get ready…" if self.solo else f"Get ready, {self.names[player]}…")
        set_enabled(self.replay_btn, False)
        set_enabled(self.edit_btn, False)  # not during a turn
        self.status.configure(text="")
        round_id, name = self.round, None if self.solo else self.names[player]

        def work() -> None:
            voice = None if name is None else self.app.name_voice(name)
            self.app.mixer.play(turn_alert(voice), stop)
            if not stop.is_set():
                self._post(round_id, self.start_recording)

        self.reader = threading.Thread(target=work, daemon=True)
        self.reader.start()

    def start_recording(self) -> None:
        with self.record_lock:
            self.blocks = []
        self.record_started = time.monotonic()
        prompt = "Say your answer" if self.solo else f"{self.names[self._player()]}, say your answer"
        self.status.configure(text=f"🔴 {prompt}", fg=RED)
        self._main("Done", self.stop_recording)
        set_enabled(self.replay_btn, True)
        self._tick(self.round, self.record_started)

    def _tick(self, round_id: int, started: float) -> None:
        if self.closed or round_id != self.round or started != self.record_started \
                or self.blocks is None:
            return
        left = self.card.seconds - (time.monotonic() - started)
        if left <= 0:
            return self.stop_recording()
        self.timer.configure(text=f"{int(left) + 1}")
        self.after(100, self._tick, round_id, started)

    def stop_recording(self) -> None:
        with self.record_lock:
            blocks, self.blocks = self.blocks, None
        if blocks is None:
            return
        self.app.mixer.held = False
        elapsed = time.monotonic() - self.record_started
        audio = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
        self.timer.configure(text="")
        # A broken or blocked mic delivers little or nothing (macOS gives pure zeros
        # without permission). That is not the player's miss, so the turn is redone.
        if len(audio) < 0.5 * elapsed * SAMPLE_RATE or (elapsed > 0.5 and not np.any(audio)):
            self.status.configure(
                text="⚠ No sound came from the microphone, so that turn didn't count. Check it "
                     "and its permission in System Settings, then try again.", fg=RED)
            return self._retry_turn()
        self.clips[self._player()] = audio
        self.status.configure(text="")
        if self.solo:
            self.judge_solo()
        elif len(self.clips) < 2:
            self.start_turn()
        else:
            self.judge()

    def judge_solo(self, transcript: str | None = None) -> None:
        self._main("Checking answer…")
        set_enabled(self.replay_btn, False)
        set_enabled(self.edit_btn, False)
        self.status.configure(text="Checking your answer…", fg=GREY)
        round_id, card, ai = self.round, self.card, self.app.ai
        clip, language = self.clips[0], self.languages[0]

        def work() -> None:
            said = transcript
            try:
                if said is None:
                    said = ai.transcribe(clip, language)
                verdict = ai.judge_solo(card, said, language)
            except Exception as e:
                print(f"checking solo answer failed: {e!r}", file=sys.stderr)
                self._post(round_id, self._judge_failed, str(e), lambda: self.judge_solo(said))
            else:
                self._post(round_id, self._show_solo_verdict, verdict)

        threading.Thread(target=work, daemon=True).start()

    def judge(self) -> None:
        self._main("Checking answers…")
        set_enabled(self.replay_btn, False)
        set_enabled(self.edit_btn, False)
        self.status.configure(text="Translating and comparing…", fg=GREY)
        round_id, card, ai = self.round, self.card, self.app.ai
        clips = [self.clips[0], self.clips[1]]  # in player order, whoever went first
        languages, common = self.languages, self.common

        def work() -> None:
            try:
                said = tuple(ai.transcribe(clip, code) for clip, code in zip(clips, languages))
                verdict = ai.judge(card, said, languages, common)
            except Exception as e:
                print(f"checking answers failed: {e!r}", file=sys.stderr)
                self._post(round_id, self._judge_failed, str(e))
            else:
                self._post(round_id, self._show_verdict, verdict)

        threading.Thread(target=work, daemon=True).start()

    def _judge_failed(self, message: str, retry=None) -> None:
        answers = "your answer" if self.solo else "the answers"
        self.status.configure(
            text=f"⚠ Couldn't check {answers} (nothing was counted): {message[:150]}", fg=ORANGE)
        self._main("Retry", retry or self.judge)
        set_enabled(self.edit_btn, True)

    def _score_answer(self, point: bool) -> None:
        self.deck.finish_current(point)
        self.app.store.save_game(self.mode, self.collection_id, self.deck)
        self.scored = True
        self._play(applause_sound() if point else miss_sound())
        self._show_score()
        if not point:
            self.override_btn.pack(side="left", padx=8)

    def _play(self, sound: np.ndarray) -> None:
        threading.Thread(target=self.app.mixer.play, args=(sound, self._new_sound()),
                         daemon=True).start()

    def mark_correct(self) -> None:
        """The players say the game got it wrong: the miss becomes a point."""
        self.override_btn.pack_forget()
        self.app.store.override_attempt(self.attempt_id, self.solo)
        self.deck.override_miss(self.card.id)
        self.app.store.save_game(self.mode, self.collection_id, self.deck)
        self._play(applause_sound())
        self._show_score()
        self.body.configure(state="normal")
        self.body.delete("1.0", "2.0")  # the result line
        self.body.insert("1.0", "✔ Marked as correct\n", "good")
        self.body.configure(state="disabled")
        self._continue_from_result()

    def _show_solo_verdict(self, verdict: SoloVerdict) -> None:
        card, answer = self.card, verdict.answer
        self.attempt_id = self.app.store.record_solo_attempt(card, verdict)
        self._score_answer(answer.correct)
        question = self.translations[(card.id, card.question, answer.language)]
        self._write(("✔ Correct!" if answer.correct else "✘ Review this card",
                     "good" if answer.correct else "bad"),
                    (verdict.reason, "text"),
                    ("\nYour answer", "heading"), (answer.said or "(no answer heard)", "text"),
                    ("\nCard answer", "heading"), (verdict.card_answer_translation, "text"),
                    (f"\nQuestion: {question}", "small"))
        self._continue_from_result()

    def _show_verdict(self, v: Verdict) -> None:
        card = self.card
        self.attempt_id = self.app.store.record_attempt(card, v)
        self._score_answer(v.point)
        misses = self.app.store.card(card.id).wrong_count
        times = "time" if misses == 1 else "times"
        parts = [("✔ Point!" if v.point else f"✘ No point. Missed {misses} {times}.",
                  "good" if v.point else "bad")]
        if v.reason:
            parts.append((v.reason, "text"))
        for n, p in enumerate((v.p1, v.p2), 1):
            mark = "✔ correct" if p.correct else "✘ not correct"
            parts.append((f"\n{self.names[n - 1]}: {mark}", "heading"))
            if p.said:
                parts.append((p.translation, "text"))
                if p.language != self.common:
                    parts.append((f"{LANG_NAMES[p.language]}: {p.said}", "small"))
            else:
                parts.append(("(no answer heard)", "small"))
        parts.append(("\nCard answer", "heading"))
        parts.append((v.card_answer_translation or card.answer, "text"))
        if v.card_answer_translation and v.card_answer_translation != card.answer:
            parts.append((card.answer, "small"))
        parts.append((f"\nQuestion: {card.question}", "small"))
        self._write(*parts)
        self._continue_from_result()

    def _continue_from_result(self) -> None:
        self.status.configure(text="")
        self._main("Next card ▶" if self.deck.queue else "See the score ▶", self.next_card)
        set_enabled(self.edit_btn, True)

    def close(self) -> None:
        self.closed = True
        self.stop_sound.set()
        self.app.mixer.held = False
        if self.reader is not None:
            self.reader.join(timeout=1.0)
        self.mic_stop.set()
        self.mic.close()


class App:
    def __init__(self, root: tk.Tk, store: Store, ai: GameAI, microphones: list[SourceChoice],
                 mixer: Mixer):
        self.root, self.store, self.ai, self.microphones = root, store, ai, microphones
        self.mixer = mixer
        self.name_voices: dict[str, np.ndarray] = {}  # player name -> the name spoken
        self.screen: ShortcutFrame | None = None
        self.game_args: tuple | None = None
        self.held_keys = set()
        root.bind("<KeyPress>", self.key_press)
        root.bind("<KeyRelease>", lambda event: self.held_keys.discard(event.keycode))
        root.bind("<FocusOut>", self.focus_out)
        self.show_setup()

    def focus_out(self, event):
        if event.widget is self.root:
            self.held_keys.clear()

    def key_press(self, event):
        if event.keycode in self.held_keys or self.root.grab_current() is not None:
            return
        self.held_keys.add(event.keycode)
        screen = self.screen
        if isinstance(screen, GameScreen) and screen.fix is not None:
            screen = screen.fix
        key = event.keysym
        modifiers = event.state & (0x04 | 0x08 | 0x20000)  # Control, Mod1, Windows Alt
        if modifiers:
            save_modifier = 0x08 if sys.platform == "darwin" else 0x04
            if key.lower() != "s" or modifiers != save_modifier:
                return
            shortcut = SAVE_KEY
        elif key in ("Return", "KP_Enter"):
            shortcut = "Enter"
        elif key == "Escape":
            shortcut = "Esc"
        elif isinstance(event.widget, (tk.Entry, tk.Text)) and event.widget["state"] != "disabled":
            return
        else:
            shortcut = "Space" if key == "space" else key.upper()

        btn = screen.shortcuts.get(shortcut)
        if btn and btn.enabled and btn.winfo_viewable():
            btn.command()
            return "break"

    def name_voice(self, name: str) -> np.ndarray | None:
        """The player's name spoken aloud, or None if it can't be made. Any thread."""
        if name not in self.name_voices:
            try:
                self.name_voices[name] = self.ai.speech(name)
            except Exception as e:
                print(f"could not voice a player's name: {e!r}", file=sys.stderr)
        return self.name_voices.get(name)

    def toggle_music(self) -> None:
        self.mixer.music_on = not self.mixer.music_on
        self.store.set_setting("music", "on" if self.mixer.music_on else "off")

    def _show(self, make) -> None:
        if isinstance(self.screen, GameScreen):
            self.screen.close()
        if self.screen is not None:
            self.screen.destroy()
        self.screen = make()
        self.screen.pack(fill="both", expand=True, padx=24, pady=18)

    def show_setup(self) -> None:
        self._show(lambda: SetupScreen(self))

    def show_editor(self) -> None:
        self._show(lambda: EditorScreen(self))

    def show_game(self, languages: tuple[str, ...], common: str, source: SourceChoice,
                  names: tuple[str, ...] = (), include_private: bool = True,
                  collection_id: int = FIRST_COLLECTION_ID) -> None:
        self.game_args = (languages, common, source, names, include_private, collection_id)
        self._show(lambda: GameScreen(self, *self.game_args))

    def restart_game(self) -> None:
        self.show_game(*self.game_args)

    def quit(self) -> None:
        if isinstance(self.screen, EditorScreen) and not self.screen._ok_to_discard():
            return
        if isinstance(self.screen, GameScreen):
            self.screen.close()
        self.mixer.close()
        self.store.close()
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Flash card study game for one or two players.")
    parser.add_argument("--db", default=str(Path(__file__).resolve().parent / "data" / "study.db"),
                        help="where cards, answers and settings are saved")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set (export it or put it in a .env file).", file=sys.stderr)
        return 1
    try:
        microphones = list_microphones()
    except Exception as e:
        print(f"Could not list microphones: {e}", file=sys.stderr)
        return 1
    if not microphones:
        print("No microphone found.", file=sys.stderr)
        return 1

    root = tk.Tk()
    root.title("Study together")
    root.configure(bg=BG)
    w, h = 860, min(760, root.winfo_screenheight() - 100)
    root.geometry(f"{w}x{h}+{(root.winfo_screenwidth() - w) // 2}+30")
    root.minsize(640, 560)
    store = Store(Path(args.db))
    mixer = Mixer(playlist(), music_on=store.get_setting("music", "on") == "on")
    mixer.start()
    app = App(root, store, GameAI(), microphones, mixer)
    root.protocol("WM_DELETE_WINDOW", app.quit)
    root.createcommand("tk::mac::Quit", app.quit)  # ⌘Q
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
