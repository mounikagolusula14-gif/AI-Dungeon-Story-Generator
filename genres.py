"""Genre definitions and curated starter scenarios for the AI Dungeon Story Generator."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class GenreConfig:
    """Configuration for a story genre, including prompt framing and starter hooks."""

    key: str
    label: str
    emoji: str
    tagline: str
    tone_cue: str
    starters: List[Dict[str, str]]
    suggested_actions: List[str]


GENRES: Dict[str, GenreConfig] = {
    "fantasy": GenreConfig(
        key="fantasy",
        label="High Fantasy",
        emoji="🐉",
        tagline="Ancient magic, forgotten ruins, oaths, and perilous quests.",
        tone_cue=(
            "Genre: High Fantasy interactive fiction. "
            "Write vivid, atmospheric second-person fantasy prose with sensory details, "
            "magic, peril, and consequential choices."
        ),
        starters=[
            {
                "title": "The Obsidian Gate of Eldermere",
                "text": (
                    "Rain lashes the moss-covered steps of the Obsidian Gate as your lantern "
                    "flickers against the encroaching mist. Rumors in the tavern spoke of an "
                    "unsealed vault beneath the mountain, guarded by clockwork sentinels and "
                    "a sleeping dragon's ward. As you reach the threshold, the rune-carved "
                    "stone hums softly and parts just wide enough for one person to slip inside."
                ),
            },
            {
                "title": "The Shattered Crown of Caelum",
                "text": (
                    "You stand at the edge of the Whispering Citadel with the last shard of "
                    "the Sunstone tucked inside your cloak. Below in the torchlit courtyard, "
                    "shadow-cloaked riders scour the cobblestones for the thief who slipped "
                    "past their wards. A bell tolls from the high spire—someone has noticed "
                    "the vault is empty."
                ),
            },
            {
                "title": "The Silverfen Witch's Bargain",
                "text": (
                    "Fog curls across the black water of Silverfen Marsh as a crooked "
                    "timber hut rises from the reeds, lit by floating jars of pale blue fire. "
                    "Your brother's name was spoken in a curse three nights ago, and only the "
                    "marsh witch knows how to unweave it. The door creaks open before you can knock."
                ),
            },
        ],
        suggested_actions=[
            "Examine the glowing runes etched into the archway.",
            "Draw your blade and step cautiously into the shadow.",
            "Call out to see if anyone—or anything—answers.",
        ],
    ),
    "mystery": GenreConfig(
        key="mystery",
        label="Noir Mystery",
        emoji="🕵️",
        tagline="Locked rooms, cryptic alibis, rain-slicked streets, and hidden motives.",
        tone_cue=(
            "Genre: Detective & Noir Mystery interactive fiction. "
            "Write tense, observant second-person mystery prose rich in clues, "
            "suspicious details, and sharp dialogue."
        ),
        starters=[
            {
                "title": "Midnight at Ravenscroft Manor",
                "text": (
                    "The grandfather clock strikes twelve just as the storm cuts the manor's "
                    "lights. When the emergency sconces flicker on, Lord Ravenscroft is slumped "
                    "over his mahogany desk, a half-burned cipher clutched in his hand and the "
                    "study window latched from the inside. Four guests stand in the doorway, "
                    "each insisting they never left the parlor."
                ),
            },
            {
                "title": "The Dockside Telegram",
                "text": (
                    "Neon bleeds across the wet pavement outside Pier 14 as you unfold the "
                    "unsigned telegram again: 'Come alone before the foghorn sounds twice.' "
                    "A crate stamped with the emblem of a ship that sank ten years ago sits "
                    "pried open under a rusted crane, and muddy footprints lead toward the warehouse."
                ),
            },
        ],
        suggested_actions=[
            "Inspect the desk and the half-burned cipher with your magnifying glass.",
            "Question the nearest witness about where they were when the lights died.",
            "Follow the muddy footprints before the rain washes them away.",
        ],
    ),
    "scifi": GenreConfig(
        key="scifi",
        label="Sci-Fi Odyssey",
        emoji="🚀",
        tagline="Derelict starships, rogue AIs, alien horizons, and survival in deep space.",
        tone_cue=(
            "Genre: Science Fiction interactive adventure. "
            "Write crisp, suspenseful second-person sci-fi prose blending futuristic "
            "technology, unknown worlds, and high-stakes decisions."
        ),
        starters=[
            {
                "title": "Echoes of Station Kestrel",
                "text": (
                    "Your cryo-pod hisses open three weeks ahead of schedule, spilling frost "
                    "across the dim deck of Research Station Kestrel. Red emergency beacons "
                    "pulse along the corridor, and the ship's AI speaks in broken static over "
                    "the intercom: 'Hull breach in Sector 4... unknown biological signal detected "
                    "near the airlock.'"
                ),
            },
            {
                "title": "The Glass Dunes of Kepler-9",
                "text": (
                    "Twin suns hang low over an ocean of fused violet glass as your rover's "
                    "scanner locks onto a rhythmic metallic pulse beneath the sand. Your oxygen "
                    "reserve reads four hours, and your shuttle won't lift off without a working "
                    "flux coil. Rising from the ridge ahead is a monolithic spire that appears on no star chart."
                ),
            },
        ],
        suggested_actions=[
            "Access the nearest terminal to pull the station's security logs.",
            "Seal your suit helmet and check the airlock diagnostics.",
            "Broadcast a short-range hail on the encrypted crew frequency.",
        ],
    ),
    "horror": GenreConfig(
        key="horror",
        label="Gothic Horror",
        emoji="🕯️",
        tagline="Creeping dread, cursed heirlooms, and secrets best left buried.",
        tone_cue=(
            "Genre: Gothic & Supernatural Horror interactive fiction. "
            "Write eerie, atmospheric second-person horror prose full of unsettling "
            "imagery, mounting tension, and strange phenomena."
        ),
        starters=[
            {
                "title": "The Bell Tower of St. Jude",
                "text": (
                    "No one in the village has climbed the abbey stairs since the winter the "
                    "choir vanished, yet at dusk the iron bell began to toll by itself. With "
                    "only a brass oil lamp in hand, you push open the oak door at the base of "
                    "the tower. Inside, fresh wax drips down stone steps that smell faintly of "
                    "sea salt and ash."
                ),
            },
            {
                "title": "Room 404 at the Winterhaven",
                "text": (
                    "The wallpaper in Room 404 peels away like dry bark, revealing tally marks "
                    "scratched deep into the plaster behind the mirror. Outside, snow buries the "
                    "mountain road, trapping every guest until morning. A slow knock sounds from "
                    "inside the locked wardrobe."
                ),
            },
        ],
        suggested_actions=[
            "Raise the oil lamp and examine the markings on the wall.",
            "Listen closely at the door without making a sound.",
            "Test whether the exit behind you is still unlocked.",
        ],
    ),
    "cyberpunk": GenreConfig(
        key="cyberpunk",
        label="Cyberpunk",
        emoji="🦾",
        tagline="Megacorps, neural decks, black-market data, and rain-drenched alleys.",
        tone_cue=(
            "Genre: Cyberpunk interactive thriller. "
            "Write gritty, kinetic second-person cyberpunk prose filled with neon "
            "skylines, cybernetics, corporate intrigue, and street-level tension."
        ),
        starters=[
            {
                "title": "The Ghost Packet",
                "text": (
                    "Holographic ads flicker off your chrome visor as you crouch on the wet "
                    "fire escape above Sector 9. Inside your neural drive sits an encrypted "
                    "datashard stolen from Arclight Systems—and every drone in the district just "
                    "switched to thermal sweep. Your fixer's voice crackles in your earpiece: "
                    "'Get to the subway junction before they trace the handshake.'"
                ),
            },
        ],
        suggested_actions=[
            "Jack into the alley relay to spoof your thermal signature.",
            "Drop to the street and blend into the night-market crowd.",
            "Run a quick sandbox scan on the encrypted datashard.",
        ],
    ),
    "adventure": GenreConfig(
        key="adventure",
        label="Mythic Adventure",
        emoji="🧭",
        tagline="Lost temples, uncharted seas, daring escapes, and ancient treasures.",
        tone_cue=(
            "Genre: Swashbuckling Adventure interactive fiction. "
            "Write energetic, immersive second-person adventure prose full of discovery, "
            "traps, narrow escapes, and legendary artifacts."
        ),
        starters=[
            {
                "title": "The Sunken Astrolabe",
                "text": (
                    "At low tide, the coral reef parts to reveal the bronze archway of a temple "
                    "not seen in three centuries. Your compass needle spins wildly as saltwater "
                    "cascades down carved steps into a sunlit cavern below. Somewhere inside rests "
                    "the Sunken Astrolabe—and the rival expedition's lantern light is already "
                    "moving across the far ledge."
                ),
            },
        ],
        suggested_actions=[
            "Descend the wet stone stairs and watch for pressure plates.",
            "Observe the rival expedition from behind the fallen pillar.",
            "Check your waterproof satchel for rope and flares.",
        ],
    ),
}


def get_genre(key: str) -> GenreConfig:
    """Return the GenreConfig for the given key, defaulting to 'fantasy'."""
    return GENRES.get(key, GENRES["fantasy"])


def list_genres() -> List[GenreConfig]:
    """Return all available genres in display order."""
    return list(GENRES.values())
