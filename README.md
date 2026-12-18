# Study Together

A flash card game for one or two players. Practice aloud in one language or study with someone who speaks a different language.

## Run

Requirements: Python 3.14 with working Tk support, Pipenv, a microphone, and an OpenAI API key.

```bash
pipenv install
pipenv run start
```

Set `OPENAI_API_KEY` in the environment or in a `.env` file in this folder.

1. Choose **Edit cards** and enter questions and answers in any language. Cards are grouped into collections, such as the chapters of a book; pick one at the top and use **New**, **Rename** or **Delete collection** (only an empty one can be deleted). To move a card, select it, change **In collection** and save. Each card can have its own answer timer, and is marked **Contains private info** unless you untick that. Private cards show 🔒 in the list.
2. Choose **One player** and a study language to practice solo. For **Two players**, enter both players' names (blank means Player 1 and Player 2) and choose their languages and the language used to compare their answers. Under **Collection**, pick the cards to play with; a game uses one collection. Under **Cards to study**, pick all cards or only the cards without private info. Choose the microphone and select **Start studying**.
3. The game shuffles the cards and reads each question aloud in the chosen language or languages. The first turn starts automatically after the reading. In two-player mode, the game calls each player by name and starts their timer after the chime. Answer aloud before time runs out, or choose **Done** to finish early. The second turn starts automatically when the first ends. **🔊 Replay** reads the question again and restarts the current turn.
4. In solo mode, you earn a point when your answer matches the card in meaning. In two-player mode, both answers must match the card and agree with each other. Missed cards return later, and the game ends when every card has earned a point.

**Keyboard controls** — Press **Enter** to start or resume. During play, press **Space** for the current main action, including Done, Retry, Next card, See the score, or Play again.

| Key | Action |
| --- | --- |
| R | Replay the question and restart the turn |
| C | Mark a missed card as correct |
| E | Edit the current card, or open the card editor from setup |
| M | Toggle music |
| Esc | Pause, cancel a card correction, or go back from the editor |
| ⌘S on Mac, Ctrl+S elsewhere | Save in either card editor |
| N | Start a new game state from setup after confirmation |

Only visible, enabled buttons respond. Letters and spaces work normally while typing.

If the game misunderstood an answer, choose **✔ Mark as correct** on the result before moving on. The miss becomes a point, and the card doesn't come back. With two players, this awards the point for the whole card.

An unfinished game is saved as you play. If the app closes, or you choose **Pause game**, open it again and select **Resume game** to keep the score and the remaining cards; the card you were on starts over from the first turn. One-player and two-player games are saved separately, and so is each collection's. Cards added in the meantime join the game. To start over, choose **New game state**.

Spotted a mistake? **✎ Edit card** changes the current question or answer without ending the game (it is unavailable while an answer is being recorded or checked). A new question is read again and the turns start over; a new answer is used when the answers are checked. A result already counted stays as it was.

People's names may be said as written or translated: Yaneth and Janet are the same name, so either is correct, and two players who each use a different one agree.

Relaxed background music plays while you study, changing to another of its ten songs about every two minutes. **♫ Music** turns it off.

Cards, attempts, scores and setup choices are saved in `data/study.db`. Solo attempts have their own history. Use `--db PATH` to use a different database.

A turn with no recorded microphone audio can be redone. If an answer cannot be checked, use **Retry**. The game displays the transcripts used for judging; the AI can make mistakes, especially when speech is misheard.

The models can be configured with `STUDY_TRANSLATE_MODEL` (default `gpt-4.1-mini`), `STUDY_JUDGE_MODEL` (`gpt-4.1`), `STUDY_TRANSCRIBE_MODEL` (`gpt-4o-transcribe`), `STUDY_TTS_MODEL` (`gpt-4o-mini-tts`) and `STUDY_TTS_VOICE` (`alloy`).

## Audio and platform notes

- On macOS, allow microphone access for the terminal app in System Settings → Privacy & Security → Microphone.
- On Linux (Debian/Ubuntu), install Tk and PortAudio with `sudo apt install python3-tk libportaudio2`.
- On Windows, use the Python installer that includes Tk.
- If Tk fails to load after Homebrew upgrades Tcl/Tk, rebuild pyenv's Python against Tcl/Tk 8.6, then recreate the Pipenv environment if needed:

  ```bash
  brew install tcl-tk@8
  TCLTK_PREFIX="$(brew --prefix tcl-tk@8)"
  CPPFLAGS="-I$TCLTK_PREFIX/include" \
  LDFLAGS="-L$TCLTK_PREFIX/lib" \
  PKG_CONFIG_PATH="$TCLTK_PREFIX/lib/pkgconfig" \
    pyenv install -f 3.14.2
  ```

Run the game tests with `pipenv run python -m unittest discover tests`.
