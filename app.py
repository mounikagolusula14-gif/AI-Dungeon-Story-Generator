"""AI Dungeon Story Generator — Interactive Streamlit App powered by GPT-2 / GPT-Neo."""

from pathlib import Path
from typing import List, Optional

import streamlit as st

from genres import GENRES, get_genre, list_genres
from prompts import InputMode, StoryTurn, build_generation_prompt
from storage import (
    DEFAULT_SAVED_DIR,
    format_story_as_text,
    list_saved_stories,
    save_story_to_file,
)
from story_engine import (
    ContinuationOption,
    GenerationConfig,
    GenerationResult,
    SUPPORTED_MODELS,
    StoryEngine,
)

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

st.set_page_config(
    page_title="AI Dungeon Story Generator",
    page_icon="🐉",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.story-header {
    padding: 1.1rem 1.4rem;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(212, 163, 89, 0.14), rgba(88, 101, 242, 0.10));
    border: 1px solid rgba(212, 163, 89, 0.28);
    margin-bottom: 1rem;
}
.story-title {
    font-size: 1.85rem;
    font-weight: 700;
    margin: 0;
    color: #F4E6C8;
}
.story-subtitle {
    margin: 0.25rem 0 0 0;
    color: #B8B2A6;
    font-size: 0.95rem;
}
.turn-narrator {
    background: rgba(255, 255, 255, 0.03);
    border-left: 3px solid #D4A359;
    padding: 0.85rem 1.05rem;
    border-radius: 0 10px 10px 0;
    margin-bottom: 0.7rem;
    line-height: 1.65;
    font-size: 1.02rem;
}
.turn-player {
    background: rgba(94, 129, 172, 0.16);
    border-left: 3px solid #7AA2F7;
    padding: 0.65rem 1.05rem;
    border-radius: 0 10px 10px 0;
    margin-bottom: 0.7rem;
    font-style: italic;
    color: #D8E6FF;
}
.path-card {
    background: #171C26;
    border: 1px solid rgba(212, 163, 89, 0.26);
    border-radius: 10px;
    padding: 0.95rem 1rem;
    min-height: 170px;
    line-height: 1.55;
    margin-bottom: 0.55rem;
}
.path-badge {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #D4A359;
    margin-bottom: 0.45rem;
}
</style>
"""


@st.cache_resource(show_spinner="Loading Hugging Face model into memory...")
def load_story_engine(model_id: str) -> StoryEngine:
    """Load and cache the Hugging Face GPT-2 / GPT-Neo StoryEngine."""
    return StoryEngine(model_id=model_id)


def init_session_state() -> None:
    """Initialize Streamlit session state variables on first load."""
    default_genre = get_genre("fantasy")
    default_starter = default_genre.starters[0]

    defaults = {
        "genre_key": default_genre.key,
        "model_id": "gpt2",
        "story_title": default_starter["title"],
        "character_name": "",
        "world_note": "",
        "turns": [StoryTurn(role="narrator", text=default_starter["text"])],
        "pending_continuations": [],
        "pending_action": None,
        "last_meta": None,
        "last_prompt": "",
        "player_action_draft": "",
        "saved_file_notice": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def start_new_story(title: str, opening_text: str, genre_key: str) -> None:
    """Reset the active adventure with a new opening premise."""
    st.session_state.genre_key = genre_key
    st.session_state.story_title = title.strip() or "Untitled Adventure"
    st.session_state.turns = (
        [StoryTurn(role="narrator", text=opening_text.strip())]
        if opening_text.strip()
        else []
    )
    st.session_state.pending_continuations = []
    st.session_state.pending_action = None
    st.session_state.last_meta = None
    st.session_state.last_prompt = ""
    st.session_state.saved_file_notice = ""


def commit_continuation(option_text: str) -> None:
    """Append the pending player action (if any) and chosen continuation to the story."""
    pending_action = st.session_state.pending_action
    if pending_action:
        st.session_state.turns.append(
            StoryTurn(
                role="player",
                text=pending_action["text"],
                mode=pending_action["mode"],
            )
        )
    st.session_state.turns.append(StoryTurn(role="narrator", text=option_text.strip()))
    st.session_state.pending_continuations = []
    st.session_state.pending_action = None
    st.session_state.player_action_draft = ""
    st.session_state.saved_file_notice = ""


def run_generation(
    engine: StoryEngine,
    player_input: str,
    mode: InputMode,
    gen_config: GenerationConfig,
) -> None:
    """Build prompt from story history + player input and generate multiple continuations."""
    prompt, formatted_action = build_generation_prompt(
        genre_key=st.session_state.genre_key,
        turns=st.session_state.turns,
        player_input=player_input,
        mode=mode,
        character_name=st.session_state.character_name,
        world_note=st.session_state.world_note,
    )
    result: GenerationResult = engine.generate_continuations(prompt=prompt, config=gen_config)
    st.session_state.last_prompt = prompt
    st.session_state.pending_continuations = result.continuations
    st.session_state.pending_action = (
        {"text": formatted_action, "mode": mode} if formatted_action else None
    )
    st.session_state.last_meta = {
        "model_id": result.model_id,
        "device": result.device,
        "backend": result.backend,
        "prompt_tokens": result.prompt_tokens,
        "elapsed_seconds": result.elapsed_seconds,
    }


def render_sidebar() -> tuple[str, GenerationConfig]:
    """Render sidebar controls for model, genre, sampling, and saved files."""
    with st.sidebar:
        st.markdown("## ⚙️ Dungeon Controls")

        model_ids = list(SUPPORTED_MODELS.keys())
        selected_model = st.selectbox(
            "Hugging Face Model",
            options=model_ids,
            index=model_ids.index(st.session_state.model_id),
            format_func=lambda m: SUPPORTED_MODELS[m].display_name,
        )
        st.session_state.model_id = selected_model
        st.caption(SUPPORTED_MODELS[selected_model].description)

        st.divider()
        st.markdown("### 🎭 Genre")
        genre_keys = [g.key for g in list_genres()]
        selected_genre_key = st.selectbox(
            "Story Genre",
            options=genre_keys,
            index=genre_keys.index(st.session_state.genre_key),
            format_func=lambda k: f"{GENRES[k].emoji} {GENRES[k].label}",
        )
        if selected_genre_key != st.session_state.genre_key:
            st.session_state.genre_key = selected_genre_key
        st.caption(get_genre(selected_genre_key).tagline)

        st.divider()
        st.markdown("### 🎲 Generation Settings")
        num_continuations = st.slider(
            "Continuations to Show",
            min_value=1,
            max_value=4,
            value=3,
            help="How many branching story paths to generate per turn.",
        )
        max_new_tokens = st.slider(
            "Max New Tokens",
            min_value=40,
            max_value=180,
            value=85,
            step=5,
        )
        temperature = st.slider(
            "Creativity (Temperature)",
            min_value=0.40,
            max_value=1.30,
            value=0.85,
            step=0.05,
        )
        top_p = st.slider(
            "Nucleus Sampling (Top-p)",
            min_value=0.75,
            max_value=0.98,
            value=0.92,
            step=0.02,
        )
        top_k = st.slider(
            "Top-k",
            min_value=20,
            max_value=100,
            value=50,
            step=5,
        )
        repetition_penalty = st.slider(
            "Repetition Penalty",
            min_value=1.00,
            max_value=1.40,
            value=1.15,
            step=0.05,
        )
        use_seed = st.checkbox("Use Fixed Seed", value=False)
        seed_val: Optional[int] = None
        if use_seed:
            seed_val = int(
                st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)
            )

        st.divider()
        st.markdown("### 📜 Saved Stories")
        saved = list_saved_stories(DEFAULT_SAVED_DIR)
        if not saved:
            st.caption("No saved stories on disk yet.")
        else:
            for item in saved[:6]:
                with st.expander(f"{item['name']} ({item['size_kb']})"):
                    txt = Path(item["path"]).read_text(encoding="utf-8")
                    st.text(txt[:600] + ("..." if len(txt) > 600 else ""))
                    st.download_button(
                        label="Download .txt",
                        data=txt,
                        file_name=item["name"],
                        mime="text/plain",
                        key=f"dl_saved_{item['name']}",
                    )

    return selected_model, GenerationConfig(
        num_continuations=num_continuations,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed_val,
    )


def render_setup_panel() -> None:
    """Render starter scenario picker and custom premise builder."""
    genre = get_genre(st.session_state.genre_key)
    with st.expander("🗺️ Story Setup, Starters & Protagonist", expanded=False):
        col_meta1, col_meta2 = st.columns(2)
        with col_meta1:
            st.session_state.story_title = st.text_input(
                "Adventure Title",
                value=st.session_state.story_title,
            )
            st.session_state.character_name = st.text_input(
                "Protagonist Name / Archetype (optional)",
                value=st.session_state.character_name,
                placeholder="e.g., Lyra Vance, disgraced archmage",
            )
        with col_meta2:
            st.session_state.world_note = st.text_area(
                "World / Tone Note (optional)",
                value=st.session_state.world_note,
                height=105,
                placeholder="e.g., Magic is outlawed after the eclipse war.",
            )

        st.markdown(f"**Curated {genre.label} Starters**")
        starter_cols = st.columns(len(genre.starters))
        for idx, starter in enumerate(genre.starters):
            with starter_cols[idx]:
                st.markdown(f"**{starter['title']}**")
                st.caption(starter["text"][:140] + "...")
                if st.button(
                    "Load Starter",
                    key=f"starter_{genre.key}_{idx}",
                    use_container_width=True,
                ):
                    start_new_story(starter["title"], starter["text"], genre.key)
                    st.rerun()

        st.markdown("**Or Begin with a Custom Prompt**")
        custom_title = st.text_input(
            "Custom Title",
            value="",
            placeholder="The Clockwork Labyrinth",
            key="custom_starter_title",
        )
        custom_opening = st.text_area(
            "Custom Opening Scene",
            value="",
            height=90,
            placeholder="Write the opening paragraph of your own world...",
            key="custom_starter_text",
        )
        if st.button("Start Custom Adventure", key="start_custom_btn"):
            if custom_opening.strip():
                start_new_story(
                    custom_title or "Custom Adventure",
                    custom_opening,
                    genre.key,
                )
                st.rerun()
            else:
                st.warning("Please enter an opening scene before starting.")


def render_story_chronicle() -> None:
    """Display all committed turns of the active interactive story."""
    st.markdown("### 📖 Story Chronicle")
    if not st.session_state.turns:
        st.info("Your chronicle is empty. Load a starter or write an opening scene above.")
        return

    for turn in st.session_state.turns:
        if turn.role == "player":
            st.markdown(
                f'<div class="turn-player">&gt; {turn.text}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="turn-narrator">{turn.text}</div>',
                unsafe_allow_html=True,
            )


def render_continuations_picker(engine: StoryEngine, gen_config: GenerationConfig) -> None:
    """Display generated continuations side-by-side and allow selecting or editing one."""
    options: List[ContinuationOption] = st.session_state.pending_continuations
    if not options:
        return

    st.markdown("### 🔀 Choose a Story Continuation")
    if st.session_state.pending_action:
        st.info(f"Pending action: **> {st.session_state.pending_action['text']}**")

    if st.session_state.last_meta:
        meta = st.session_state.last_meta
        st.caption(
            f"Generated {len(options)} path(s) via `{meta['model_id']}` "
            f"({meta['backend']} on `{meta['device'].upper()}`) · "
            f"{meta['prompt_tokens']} prompt tokens in {meta['elapsed_seconds']:.2f}s."
        )

    cols = st.columns(len(options))
    for idx, opt in enumerate(options):
        with cols[idx]:
            st.markdown(
                f"""
                <div class="path-card">
                    <div class="path-badge">Path {opt.index} · {opt.word_count} words</div>
                    <div>{opt.text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"✅ Choose Path {opt.index}",
                key=f"choose_path_{opt.index}",
                use_container_width=True,
                type="primary" if idx == 0 else "secondary",
            ):
                commit_continuation(opt.text)
                st.rerun()

    with st.expander("✏️ Edit a path or write your own outcome instead"):
        selected_idx = st.selectbox(
            "Start editing from",
            options=list(range(len(options))),
            format_func=lambda i: f"Path {options[i].index}",
        )
        edited_text = st.text_area(
            "Edited continuation",
            value=options[selected_idx].text,
            height=120,
            key="edited_continuation_box",
        )
        if st.button("Commit Edited Continuation", key="commit_edited_btn"):
            if edited_text.strip():
                commit_continuation(edited_text)
                st.rerun()

    col_regen, col_discard = st.columns([1, 1])
    with col_regen:
        if st.button("🔄 Regenerate Paths", use_container_width=True):
            pending_action = st.session_state.pending_action
            action_text = pending_action["text"] if pending_action else ""
            action_mode: InputMode = pending_action["mode"] if pending_action else "do"
            with st.spinner("Weaving alternative fates..."):
                run_generation(engine, action_text, action_mode, gen_config)
            st.rerun()
    with col_discard:
        if st.button("✖️ Discard Paths", use_container_width=True):
            st.session_state.pending_continuations = []
            st.session_state.pending_action = None
            st.rerun()


def render_export_and_samples() -> None:
    """Render story export controls (.txt download & save to disk) and sample viewer."""
    st.divider()
    st.markdown("### 💾 Save & Export Story")

    formatted_txt = format_story_as_text(
        title=st.session_state.story_title,
        genre_key=st.session_state.genre_key,
        model_name=st.session_state.model_id,
        turns=st.session_state.turns,
        character_name=st.session_state.character_name,
    )

    col_dl, col_disk, col_info = st.columns([1, 1, 2])
    with col_dl:
        safe_name = (
            st.session_state.story_title.strip().lower().replace(" ", "_") or "story"
        )
        st.download_button(
            label="⬇️ Download Story (.txt)",
            data=formatted_txt,
            file_name=f"{safe_name}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with col_disk:
        if st.button("💾 Save to saved_stories/", use_container_width=True):
            saved_path = save_story_to_file(
                title=st.session_state.story_title,
                genre_key=st.session_state.genre_key,
                model_name=st.session_state.model_id,
                turns=st.session_state.turns,
                character_name=st.session_state.character_name,
            )
            st.session_state.saved_file_notice = f"Saved to `{saved_path}`"
            st.rerun()
    with col_info:
        if st.session_state.saved_file_notice:
            st.success(st.session_state.saved_file_notice)

    if SAMPLES_DIR.exists():
        sample_files = sorted(SAMPLES_DIR.glob("*.txt"))
        if sample_files:
            with st.expander("📚 Browse Pre-Generated Interactive Story Samples"):
                chosen_sample = st.selectbox(
                    "Select a sample",
                    options=sample_files,
                    format_func=lambda p: p.name,
                )
                st.code(chosen_sample.read_text(encoding="utf-8"), language="text")


def main() -> None:
    """Entry point for the Streamlit application."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    selected_model, gen_config = render_sidebar()
    genre = get_genre(st.session_state.genre_key)

    st.markdown(
        f"""
        <div class="story-header">
            <div class="story-title">{genre.emoji} AI Dungeon Story Generator — {st.session_state.story_title}</div>
            <p class="story-subtitle">
                Genre: <strong>{genre.label}</strong> &nbsp;|&nbsp;
                Model: <strong>{SUPPORTED_MODELS[selected_model].display_name}</strong> &nbsp;|&nbsp;
                Turns: <strong>{len(st.session_state.turns)}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        engine = load_story_engine(selected_model)
    except Exception as exc:
        st.error(
            f"Could not load Hugging Face model `{selected_model}`: {exc}. "
            "Check your internet connection or local Hugging Face cache."
        )
        return

    render_setup_panel()
    render_story_chronicle()
    render_continuations_picker(engine, gen_config)

    st.markdown("### ✍️ Your Next Move")
    st.caption("Quick ideas:")
    idea_cols = st.columns(len(genre.suggested_actions))
    for idx, idea in enumerate(genre.suggested_actions):
        with idea_cols[idx]:
            if st.button(idea, key=f"idea_{genre.key}_{idx}", use_container_width=True):
                st.session_state.player_action_draft = idea
                st.rerun()

    col_mode, col_input = st.columns([1, 3])
    with col_mode:
        mode_label = st.radio(
            "Input Mode",
            options=["do", "say", "story"],
            format_func=lambda m: {
                "do": "⚔️ Do (Action)",
                "say": "💬 Say (Dialogue)",
                "story": "🪶 Story (Narrate)",
            }[m],
        )
    with col_input:
        player_input = st.text_area(
            "What do you do or say next?",
            key="player_action_draft",
            height=96,
            placeholder="Describe your action, speak to a character, or leave blank to let the AI continue...",
        )

    btn_col1, btn_col2, btn_col3, btn_col4 = st.columns([2, 1.3, 1, 1])
    with btn_col1:
        if st.button("✨ Generate Continuations", type="primary", use_container_width=True):
            with st.spinner(
                f"Generating {gen_config.num_continuations} continuation(s) with {selected_model}..."
            ):
                run_generation(engine, player_input, mode_label, gen_config)
            st.rerun()
    with btn_col2:
        if st.button("📖 Continue Story", use_container_width=True):
            with st.spinner("Continuing narrative..."):
                run_generation(engine, "", "story", gen_config)
            st.rerun()
    with btn_col3:
        if st.button("↩️ Undo Turn", use_container_width=True):
            if len(st.session_state.turns) > 1:
                st.session_state.turns.pop()
                if (
                    st.session_state.turns
                    and st.session_state.turns[-1].role == "player"
                ):
                    st.session_state.turns.pop()
                st.session_state.pending_continuations = []
                st.session_state.pending_action = None
                st.rerun()
    with btn_col4:
        if st.button("🔄 Reset", use_container_width=True):
            starter = genre.starters[0]
            start_new_story(starter["title"], starter["text"], genre.key)
            st.rerun()

    if st.session_state.last_prompt:
        with st.expander("🔍 Inspect Last Model Prompt"):
            st.code(st.session_state.last_prompt, language="text")

    render_export_and_samples()


if __name__ == "__main__":
    main()
