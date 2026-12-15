# AI Dungeon Story Generator

Interactive generative-AI storytelling web app built with **Python**, **Hugging Face Transformers (`GPT-2` / `GPT-Neo`)**, and **Streamlit**.

## Features

1. **Hugging Face Pretrained Models**: Load and switch between `gpt2`, `distilgpt2`, `gpt2-medium`, and `EleutherAI/gpt-neo-125M` directly from Hugging Face.
2. **Genre Selection & Curated Starters**: Choose from High Fantasy, Noir Mystery, Sci-Fi Odyssey, Gothic Horror, Cyberpunk, and Mythic Adventure—each with curated opening hooks, tone framing, and suggested actions.
3. **Prompt-Based Interactive Input**: Play using **Do (Action)**, **Say (Dialogue)**, or **Story (Narrate)** modes, optionally customize protagonist & world notes, and inspect the constructed prompt.
4. **Multiple Branching Continuations**: Generate 1 to 4 alternative story continuations per turn, compare them side-by-side, pick the path you want, edit a continuation before committing, regenerate paths, or undo turns.
5. **Save & Export Stories (`.txt`)**: Download your complete adventure as a `.txt` file or save directly into `saved_stories/` and browse saved runs from the sidebar.
6. **Interactive Story Samples**: Pre-generated multi-turn branching samples are included in `samples/` and viewable inside the app.

## Project Structure

```text
AI Dungeon Story Generator/
├── app.py                   # Streamlit web application
├── story_engine.py          # Hugging Face GPT-2 / GPT-Neo loader & generator
├── prompts.py               # Prompt builder, input modes, continuation cleaner
├── genres.py                # Genre configs, tone cues, starters, suggested actions
├── storage.py               # .txt story formatting, saving, and listing
├── generate_samples.py      # Script to produce interactive samples via GPT-2
├── samples/                 # Pre-generated interactive story samples (.txt)
├── saved_stories/           # User-saved adventures (.txt)
├── tests/
│   └── test_story_app.py    # Unit tests for prompts, genres, storage, and engine
├── .streamlit/
│   └── config.toml          # Dark-fantasy Streamlit theme configuration
└── requirements.txt         # Pinned Python dependencies
```

## Setup & Running Locally

1. Create and activate the virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Launch the Streamlit app:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
3. Run the unit tests:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
4. Regenerate interactive story samples (downloads `gpt2` on first run):
   ```powershell
   .\.venv\Scripts\python.exe generate_samples.py
   ```
