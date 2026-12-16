# Study Together

A two-player flash card game for people who speak different languages. The game reads each question aloud in both players' languages, records each player's spoken answer, translates the answers into a shared language, and checks them against the card.

## Run

Requirements: Python 3.14 with working Tk support, Pipenv, a microphone, and an OpenAI API key.

```bash
pipenv install
pipenv run start
```

Set `OPENAI_API_KEY` in the environment or in a `.env` file in this folder.

1. Choose **Edit cards** and enter questions and answers in any language. Each card can have its own answer timer.
2. Choose each player's language, the language used to compare answers, and the microphone. Select **Start studying**.
3. The game shuffles the cards. Each player answers aloud in turn before the timer ends. **Done** ends a turn early, and **🔊 Replay** reads the question again.
4. A point is awarded only when both answers match the card's answer in meaning and agree with each other. Missed cards return later; the game ends when every card has earned a point.

Cards, attempts, scores and setup choices are saved in `data/study.db`. Use `--db PATH` to use a different database.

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
