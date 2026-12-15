"""Unit tests for the AI Dungeon Story Generator codebase."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from genres import GENRES, get_genre, list_genres
from numpy_backend import _gelu_new, _sample_next_tokens
from prompts import (
    StoryTurn,
    build_generation_prompt,
    clean_continuation,
    format_player_input,
)
from storage import format_story_as_text, list_saved_stories, save_story_to_file, slugify_title
from story_engine import SUPPORTED_MODELS, GenerationConfig, StoryEngine


def test_genres_registry_populated() -> None:
    genres = list_genres()
    assert len(genres) >= 4
    assert "fantasy" in GENRES
    assert "mystery" in GENRES
    for genre in genres:
        assert genre.starters, f"{genre.key} must have at least one starter"
        assert genre.suggested_actions, f"{genre.key} must have suggested actions"
    assert get_genre("nonexistent").key == "fantasy"


def test_format_player_input_modes() -> None:
    assert format_player_input("draw your sword", mode="do") == "You draw your sword"
    assert format_player_input("You inspect the lock", mode="do") == "You inspect the lock"
    assert format_player_input("Who goes there?", mode="say") == 'You say, "Who goes there?"'
    assert format_player_input("Thunder shakes the hall.", mode="story") == "Thunder shakes the hall."


def test_build_generation_prompt_and_trimming() -> None:
    turns = [
        StoryTurn(role="narrator", text="Opening scene at the Obsidian Gate."),
        StoryTurn(role="player", text="You light your lantern.", mode="do"),
        StoryTurn(role="narrator", text="A" * 1200),
        StoryTurn(role="narrator", text="B" * 1200),
        StoryTurn(role="narrator", text="Most recent chamber description."),
    ]
    prompt, action = build_generation_prompt(
        genre_key="fantasy",
        turns=turns,
        player_input="open the iron door",
        mode="do",
        character_name="Kael",
        world_note="Magic is fading.",
        max_history_chars=400,
    )
    assert "Main Character: Kael." in prompt
    assert "World Setting: Magic is fading." in prompt
    assert "Opening scene at the Obsidian Gate." in prompt
    assert "Most recent chamber description." in prompt
    assert "You open the iron door." in prompt
    assert action == "You open the iron door"


def test_clean_continuation_strips_noise_and_fragments() -> None:
    raw = (
        "[Genre: High Fantasy] You step across the threshold into a cold hall. "
        "Lantern light gleams on ancient bronze shields. Suddenly you hear\n"
        "> You draw your sword"
    )
    cleaned = clean_continuation(raw)
    assert "[Genre:" not in cleaned
    assert "> You draw your sword" not in cleaned
    assert cleaned.endswith("ancient bronze shields.")


def test_storage_save_and_list(tmp_path: Path) -> None:
    turns = [
        StoryTurn(role="narrator", text="Mist covers the cobblestone bridge."),
        StoryTurn(role="player", text="You cross silently.", mode="do"),
        StoryTurn(role="narrator", text="A shadow detaches itself from the arch."),
    ]
    assert slugify_title("The Dragon's Oath!") == "the_dragon_s_oath"
    saved_path = save_story_to_file(
        title="The Dragon's Oath",
        genre_key="fantasy",
        model_name="gpt2",
        turns=turns,
        character_name="Rowan",
        output_dir=tmp_path,
    )
    assert saved_path.exists()
    content = saved_path.read_text(encoding="utf-8")
    assert "TITLE: The Dragon's Oath" in content
    assert "GENRE: High Fantasy (fantasy)" in content
    assert "PROTAGONIST: Rowan" in content
    assert "[Turn 2 - Player Action] > You cross silently." in content

    listed = list_saved_stories(tmp_path)
    assert len(listed) == 1
    assert listed[0]["name"] == saved_path.name

    formatted = format_story_as_text("Test", "mystery", "EleutherAI/gpt-neo-125M", turns)
    assert "GENRE: Noir Mystery (mystery)" in formatted


def test_numpy_sampling_and_gelu_helpers() -> None:
    gelu_out = _gelu_new(np.array([-2.0, 0.0, 2.0], dtype=np.float32))
    assert gelu_out[1] == 0.0
    assert gelu_out[2] > 1.9

    logits = np.array([[10.0, -10.0, -10.0, -10.0], [-10.0, 10.0, -10.0, -10.0]])
    tokens = _sample_next_tokens(
        logits=logits,
        generated_history=[[], []],
        temperature=0.8,
        top_k=2,
        top_p=0.95,
        repetition_penalty=1.1,
        eos_token_id=3,
        step_idx=0,
        min_new_tokens=5,
        rng=np.random.default_rng(42),
    )
    assert tokens.tolist() == [0, 1]


def test_story_engine_with_mocked_numpy_runner() -> None:
    assert "gpt2" in SUPPORTED_MODELS
    assert "EleutherAI/gpt-neo-125M" in SUPPORTED_MODELS

    engine = StoryEngine.__new__(StoryEngine)
    engine.model_id = "gpt2"
    engine.device = "cpu"
    engine.backend = "numpy-safetensors"
    engine.max_context_tokens = 1024
    engine._torch = None
    engine.tokenizer = None
    engine.model = None

    mock_runner = MagicMock()
    mock_runner.encode.return_value = [10, 20, 30]
    mock_runner.generate.return_value = [[41, 42], [51, 52]]
    mock_runner.decode.side_effect = [
        " The gate swings inward, revealing glowing stairs.",
        " Footsteps echo from the shadows behind you.",
    ]
    engine._numpy_runner = mock_runner

    result = engine.generate_continuations(
        prompt="You reach the gate.",
        config=GenerationConfig(num_continuations=2, max_new_tokens=40, seed=7),
    )
    assert result.model_id == "gpt2"
    assert result.backend == "numpy-safetensors"
    assert result.prompt_tokens == 3
    assert len(result.continuations) == 2
    assert result.continuations[0].text == "The gate swings inward, revealing glowing stairs."
    assert result.continuations[1].text == "Footsteps echo from the shadows behind you."
