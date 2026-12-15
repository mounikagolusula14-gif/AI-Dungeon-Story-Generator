"""Story export and disk persistence utilities (.txt files)."""

import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

from genres import get_genre
from prompts import StoryTurn

DEFAULT_SAVED_DIR = Path(__file__).resolve().parent / "saved_stories"


def slugify_title(title: str) -> str:
    """Convert a story title into a filesystem-safe slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title.strip().lower()).strip("_")
    return slug or "untitled_adventure"


def format_story_as_text(
    title: str,
    genre_key: str,
    model_name: str,
    turns: Sequence[StoryTurn],
    character_name: str = "",
    created_at: str = "",
) -> str:
    """Render an interactive story session into a clean, readable .txt document."""
    genre = get_genre(genre_key)
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: List[str] = [
        "=" * 70,
        f"TITLE: {title.strip() or 'Untitled Adventure'}",
        f"GENRE: {genre.label} ({genre.key})",
        f"MODEL: {model_name}",
    ]
    if character_name.strip():
        lines.append(f"PROTAGONIST: {character_name.strip()}")
    lines.extend(
        [
            f"SAVED AT: {timestamp}",
            "=" * 70,
            "",
        ]
    )

    for idx, turn in enumerate(turns, start=1):
        content = turn.text.strip()
        if not content:
            continue
        if turn.role == "player":
            lines.append(f"[Turn {idx} - Player Action] > {content}")
        else:
            lines.append(content)
        lines.append("")

    lines.extend(
        [
            "-" * 70,
            f"Total turns: {len(turns)}",
            "Generated with AI Dungeon Story Generator (GPT-2 / GPT-Neo + Streamlit)",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def save_story_to_file(
    title: str,
    genre_key: str,
    model_name: str,
    turns: Sequence[StoryTurn],
    character_name: str = "",
    output_dir: Path = DEFAULT_SAVED_DIR,
) -> Path:
    """Save a formatted story to a timestamped .txt file and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{slugify_title(title)}_{stamp}.txt"
    target = output_dir / filename
    content = format_story_as_text(
        title=title,
        genre_key=genre_key,
        model_name=model_name,
        turns=turns,
        character_name=character_name,
    )
    target.write_text(content, encoding="utf-8")
    return target


def list_saved_stories(output_dir: Path = DEFAULT_SAVED_DIR) -> List[Dict[str, str]]:
    """List saved .txt story files sorted newest-first."""
    if not output_dir.exists():
        return []
    files = sorted(output_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    results: List[Dict[str, str]] = []
    for path in files:
        results.append(
            {
                "name": path.name,
                "path": str(path),
                "size_kb": f"{path.stat().st_size / 1024:.1f} KB",
            }
        )
    return results
