"""Prompt construction and text post-processing utilities for GPT-2 / GPT-Neo."""

import re
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

from genres import GenreConfig, get_genre

InputMode = Literal["do", "say", "story"]


@dataclass
class StoryTurn:
    """Represents a single turn in the interactive story."""

    role: Literal["narrator", "player"]
    text: str
    mode: Optional[InputMode] = None


def format_player_input(raw_text: str, mode: InputMode = "do") -> str:
    """Format a player's raw input according to the selected interactive mode."""
    cleaned = raw_text.strip()
    if not cleaned:
        return ""

    if mode == "do":
        if cleaned.lower().startswith("you "):
            return cleaned[0].upper() + cleaned[1:]
        return f"You {cleaned[0].lower()}{cleaned[1:]}" if len(cleaned) > 1 else f"You {cleaned.lower()}"

    if mode == "say":
        stripped = cleaned.strip('"').strip("'")
        return f'You say, "{stripped}"'

    # "story" / direct narrative beat
    return cleaned


def build_generation_prompt(
    genre_key: str,
    turns: Sequence[StoryTurn],
    player_input: str = "",
    mode: InputMode = "do",
    character_name: str = "",
    world_note: str = "",
    max_history_chars: int = 2400,
) -> tuple[str, Optional[str]]:
    """
    Build the prompt string fed to GPT-2 / GPT-Neo and return (prompt_text, formatted_action).

    Base causal LMs like GPT-2 and GPT-Neo continue natural narrative best when given
    concise genre/tone framing followed by clean story prose rather than chat markup.
    """
    genre: GenreConfig = get_genre(genre_key)

    header_parts = [f"Story Genre: {genre.label}. {genre.tone_cue}"]
    if character_name.strip():
        header_parts.append(f"Main Character: {character_name.strip()}.")
    if world_note.strip():
        header_parts.append(f"World Setting: {world_note.strip()}")
    header = "\n".join(header_parts)

    story_blocks = []
    for turn in turns:
        text = turn.text.strip()
        if not text:
            continue
        if turn.role == "player" and text[-1] not in ".!?\"'":
            text = f"{text}."
        story_blocks.append(text)

    formatted_action: Optional[str] = None
    if player_input.strip():
        formatted_action = format_player_input(player_input, mode=mode)
        action_for_prompt = formatted_action
        if action_for_prompt[-1] not in ".!?\"'":
            action_for_prompt = f"{action_for_prompt}."
        story_blocks.append(action_for_prompt)

    # Trim oldest turns if total narrative exceeds character budget so we stay
    # comfortably inside GPT-2's 1024-token context window.
    joined_blocks = "\n\n".join(story_blocks)
    if len(joined_blocks) > max_history_chars and len(story_blocks) > 1:
        trimmed: list[str] = []
        running_len = 0
        # Always preserve the opening block if possible, plus the most recent turns.
        opening = story_blocks[0]
        recent_reversed: list[str] = []
        budget = max_history_chars - len(opening) - 10
        for block in reversed(story_blocks[1:]):
            if running_len + len(block) + 2 <= budget or not recent_reversed:
                recent_reversed.append(block)
                running_len += len(block) + 2
            else:
                break
        trimmed = [opening] + list(reversed(recent_reversed))
        joined_blocks = "\n\n".join(trimmed)

    if joined_blocks:
        prompt = f"{header}\n\n{joined_blocks}\n\n"
    else:
        prompt = f"{header}\n\n"

    return prompt, formatted_action


def clean_continuation(text: str) -> str:
    """
    Clean raw model continuation text:
    - Remove stray prompt markers or echoed '>' player cues if generated immediately.
    - Trim incomplete trailing sentence fragment when a complete sentence precedes it.
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    # Strip bracketed meta tags or leading '>' prompt echoes if generated
    cleaned = re.sub(r"^\s*\[[^\]]+\]\s*", "", cleaned).strip()
    cleaned = re.sub(r"^(?:>\s*)+", "", cleaned).strip()

    # Stop before a hallucinated player prompt line if one appears mid-generation
    lines = cleaned.splitlines()
    kept_lines = []
    for idx, line in enumerate(lines):
        if idx > 0 and line.lstrip().startswith(">"):
            break
        kept_lines.append(line.lstrip("> ").strip() if idx == 0 and line.lstrip().startswith(">") else line)
    cleaned = "\n".join(kept_lines).strip()

    # Collapse excessive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # Trim trailing incomplete sentence if there is at least one sentence terminator
    if cleaned and cleaned[-1] not in ".!?\"'":
        match = re.search(r"^(.*[.!?][\"']?)\s+[^.!?]*$", cleaned, flags=re.DOTALL)
        if match and len(match.group(1).strip()) >= 25:
            cleaned = match.group(1).strip()

    return cleaned
