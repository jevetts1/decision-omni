"""Audio2Tool's clips and tool registry (milestone 4).

Audio2Tool (Pahwa et al., Interspeech 2026; CC BY-NC 4.0) has 30,733 clips of 16,843 spoken
requests to 152 tools in three domains: smart_car, smart_home and wearables. LLMs wrote the
requests and voice-cloning TTS spoke them, so every voice is synthetic. Each tier file holds one
row per clip: the request (`query`), its main tool (`tool_name`), any other calls, the speaker
and the wav file's path under public/. The multi-turn tier has no audio and isn't loaded.

Download with `hf download RVtech/Audio2Tool --repo-type dataset --local-dir data/audio2tool`.
"""

import csv
import json
from pathlib import Path

AUDIO2TOOL_DIR = Path("data/audio2tool")
TIERS = [
    "tier1_direct",
    "tier2_parametric",
    "tier3_multi_intent",
    "tier4_implicit",
    "tier5_needle",
    "tier6_correction",
    "tier8_intent_blending",
]  # tier7_multiturn has no audio


def load_registry(root: Path = AUDIO2TOOL_DIR) -> dict[str, dict]:
    """Every tool by name: its domain, category, signature and one-line description."""
    with open(root / "tools_registry.csv") as f:
        return {row["tool_name"]: row for row in csv.DictReader(f)}


def load_tier(tier: str, root: Path = AUDIO2TOOL_DIR) -> list[dict]:
    with open(root / "public" / f"{tier}_data" / f"{tier}.json") as f:
        return json.load(f)


def load_clips(root: Path = AUDIO2TOOL_DIR) -> list[dict]:
    return [row for tier in TIERS for row in load_tier(tier, root)]
