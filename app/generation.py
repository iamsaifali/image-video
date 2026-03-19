from __future__ import annotations

from typing import Literal, cast


GenerationMode = Literal["cinematic_walkthrough"]
VideoModel = Literal["kling_o1", "veo_3_1"]

DEFAULT_GENERATION_MODE: GenerationMode = "cinematic_walkthrough"
DEFAULT_VIDEO_MODEL: VideoModel = "kling_o1"
SUPPORTED_GENERATION_MODES = frozenset({"cinematic_walkthrough"})
SUPPORTED_VIDEO_MODELS = frozenset({"kling_o1", "veo_3_1"})


def parse_generation_mode(value: str) -> GenerationMode:
    normalized = value.strip()
    if normalized not in SUPPORTED_GENERATION_MODES:
        raise ValueError(
            "generation_mode must be: cinematic_walkthrough."
        )
    return cast(GenerationMode, normalized)


def parse_video_model(value: str) -> VideoModel:
    normalized = value.strip()
    if normalized not in SUPPORTED_VIDEO_MODELS:
        raise ValueError("video_model must be one of: kling_o1, veo_3_1.")
    return cast(VideoModel, normalized)


def supported_durations_for_video_model(video_model: VideoModel) -> tuple[int, ...]:
    if video_model == "veo_3_1":
        return (4, 6, 8)
    return (5, 10)
