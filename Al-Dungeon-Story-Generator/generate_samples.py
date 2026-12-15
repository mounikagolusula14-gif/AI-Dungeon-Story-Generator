"""Generate real interactive story samples using pretrained Hugging Face GPT-2."""

from pathlib import Path
from typing import List

from genres import get_genre
from prompts import InputMode, StoryTurn, build_generation_prompt
from storage import format_story_as_text
from story_engine import GenerationConfig, StoryEngine

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def build_interactive_sample(
    engine: StoryEngine,
    genre_key: str,
    starter_index: int,
    character_name: str,
    world_note: str,
    player_steps: List[tuple[InputMode, str]],
    seed_base: int,
) -> tuple[str, str]:
    """Run a multi-turn interactive session showing branched continuations and chosen path."""
    genre = get_genre(genre_key)
    starter = genre.starters[starter_index]
    turns: List[StoryTurn] = [StoryTurn(role="narrator", text=starter["text"])]
    branch_notes: List[str] = []

    for step_idx, (mode, raw_action) in enumerate(player_steps, start=1):
        prompt, formatted_action = build_generation_prompt(
            genre_key=genre_key,
            turns=turns,
            player_input=raw_action,
            mode=mode,
            character_name=character_name,
            world_note=world_note,
        )
        result = engine.generate_continuations(
            prompt=prompt,
            config=GenerationConfig(
                num_continuations=3,
                max_new_tokens=75,
                temperature=0.82,
                top_k=50,
                top_p=0.92,
                repetition_penalty=1.18,
                seed=seed_base + step_idx,
            ),
        )
        chosen = result.continuations[0]
        if formatted_action:
            turns.append(StoryTurn(role="player", text=formatted_action, mode=mode))
        turns.append(StoryTurn(role="narrator", text=chosen.text))

        branch_lines = [f"### Decision Point {step_idx}: > {formatted_action}"]
        for opt in result.continuations:
            marker = " [CHOSEN]" if opt.index == chosen.index else ""
            branch_lines.append(f"- Path {opt.index}{marker}: {opt.text}")
        branch_notes.append("\n".join(branch_lines))

    story_txt = format_story_as_text(
        title=starter["title"],
        genre_key=genre_key,
        model_name=engine.model_id,
        turns=turns,
        character_name=character_name,
    )
    full_sample = (
        story_txt
        + "\n"
        + "=" * 70
        + "\nINTERACTIVE BRANCH LOG (ALTERNATIVE CONTINUATIONS OFFERED)\n"
        + "=" * 70
        + "\n\n"
        + "\n\n".join(branch_notes)
        + "\n"
    )
    return starter["title"], full_sample


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    engine = StoryEngine(model_id="gpt2")

    scenarios = [
        (
            "sample_fantasy_obsidian_gate.txt",
            "fantasy",
            0,
            "Alden Thorne, Runeblade Explorer",
            "Ancient wards react to iron and spoken oaths.",
            [
                ("do", "raise the lantern and step carefully through the parted stone gate"),
                ("say", "By the old pact, I seek only what was lost."),
                ("do", "inspect the glowing runes along the archway"),
            ],
            100,
        ),
        (
            "sample_mystery_ravenscroft_manor.txt",
            "mystery",
            0,
            "Inspector Clara Mercer",
            "A stormy night with four suspects trapped inside the manor.",
            [
                ("do", "examine the half-burned cipher in Lord Ravenscroft's hand"),
                ("say", "Nobody leaves this study until I inspect every pocket and alibi."),
            ],
            200,
        ),
        (
            "sample_scifi_station_kestrel.txt",
            "scifi",
            0,
            "Commander Vance",
            "Deep-space research vessel orbiting a dying pulsar.",
            [
                ("do", "seal your suit helmet and pull the security logs from the wall terminal"),
                ("do", "head cautiously toward the airlock in Sector 4"),
            ],
            300,
        ),
    ]

    for filename, genre_key, starter_idx, char_name, world_note, steps, seed in scenarios:
        _, content = build_interactive_sample(
            engine=engine,
            genre_key=genre_key,
            starter_index=starter_idx,
            character_name=char_name,
            world_note=world_note,
            player_steps=steps,
            seed_base=seed,
        )
        out_path = SAMPLES_DIR / filename
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote sample: {out_path}")


if __name__ == "__main__":
    main()
