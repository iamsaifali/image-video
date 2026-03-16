from __future__ import annotations

from typing import Literal, cast


GenerationMode = Literal["cinematic_walkthrough", "exact_layout"]

DEFAULT_GENERATION_MODE: GenerationMode = "cinematic_walkthrough"
SUPPORTED_GENERATION_MODES = frozenset({"cinematic_walkthrough", "exact_layout"})


def parse_generation_mode(value: str) -> GenerationMode:
    normalized = value.strip()
    if normalized not in SUPPORTED_GENERATION_MODES:
        raise ValueError(
            "generation_mode must be one of: cinematic_walkthrough, exact_layout."
        )
    return cast(GenerationMode, normalized)
