from __future__ import annotations

from functools import cached_property, lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.generation import (
    DEFAULT_GENERATION_MODE,
    DEFAULT_VIDEO_MODEL,
    GenerationMode,
    VideoModel,
    parse_generation_mode,
    parse_video_model,
)


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    fal_key: str = Field(alias="FAL_KEY", repr=False)
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY", repr=False)
    fal_model_id: str = "fal-ai/kling-video/o1/image-to-video"
    fal_veo_model_id: str = "fal-ai/veo3.1/first-last-frame-to-video"
    gemini_image_model_id: str = "gemini-3.1-flash-image-preview"
    fal_prompt_max_chars: int = 2500
    gemini_request_timeout_seconds: float = 120.0
    gemini_preprocess_enabled: bool = True
    default_generation_mode: GenerationMode = DEFAULT_GENERATION_MODE
    default_video_model: VideoModel = DEFAULT_VIDEO_MODEL
    cors_origins: list[str] = [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]
    system_prompt_path: Path = BASE_DIR / "system_prompt.txt"
    exact_system_prompt_path: Path = BASE_DIR / "system_prompt_exact.txt"
    veo_system_prompt_path: Path = BASE_DIR / "system_prompt_veo.txt"
    veo_exact_system_prompt_path: Path = BASE_DIR / "system_prompt_veo_exact.txt"
    requests_dir: Path = BASE_DIR / "data" / "requests"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    outputs_dir: Path = BASE_DIR / "generated_videos"
    max_upload_bytes: int = 20 * 1024 * 1024
    request_poll_interval_seconds: float = 2.0
    request_start_timeout_seconds: int = 300
    wait_timeout_seconds: int = 900
    download_timeout_seconds: float = 300.0
    cinematic_cfg_scale_default: float = 0.65
    exact_cfg_scale_default: float = 0.7
    cinematic_negative_prompt: str = (
        "changed room layout, changed architecture, moved furniture, added furniture, removed furniture, "
        "wrong window placement, wrong door placement, revealed nonexistent openings, hallucinated decor, "
        "missing objects, changed object color, changed object material, cleaned up clutter, object motion, "
        "furniture motion, vertical camera motion, crane up, crane down, camera bobbing, tilt up, tilt down, "
        "multi-shot edit, jump cut, time lapse, aggressive spin, warped geometry, "
        "inconsistent scale, flicker, morphing, frame drift, low quality, blur, artifacts"
    )
    exact_negative_prompt: str = (
        "changed viewpoint beyond camera-only motion, dramatic reinterpretation, added furniture, removed furniture, "
        "moved furniture, changed room layout, wrong window placement, wrong door placement, revealed nonexistent "
        "openings, unsupported unseen room areas, changed object count, changed object color, changed object material, "
        "cleaned up clutter, object motion, furniture motion, vertical camera motion, crane up, crane down, camera bobbing, "
        "tilt up, tilt down, multi-shot edit, jump cut, time lapse, aggressive spin, blur, low quality, artifacts, "
        "flicker, distortion, warped geometry"
    )

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    @field_validator("fal_key", mode="before")
    @classmethod
    def normalize_fal_key(cls, value: str) -> str:
        normalized = str(value).strip().strip("'").strip('"')
        if not normalized:
            raise ValueError("FAL_KEY is empty.")
        return normalized

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def normalize_gemini_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip().strip("'").strip('"')
        return normalized or None

    @field_validator(
        "system_prompt_path",
        "exact_system_prompt_path",
        "veo_system_prompt_path",
        "veo_exact_system_prompt_path",
        "requests_dir",
        "uploads_dir",
        "outputs_dir",
        mode="before",
    )
    @classmethod
    def normalize_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()

    @field_validator("default_generation_mode", mode="before")
    @classmethod
    def normalize_generation_mode(cls, value: str) -> GenerationMode:
        return parse_generation_mode(str(value))

    @field_validator("default_video_model", mode="before")
    @classmethod
    def normalize_video_model(cls, value: str) -> VideoModel:
        return parse_video_model(str(value))

    @field_validator("cors_origins", mode="before")
    @classmethod
    def normalize_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return [str(item).strip() for item in value if str(item).strip()]

    @cached_property
    def system_prompt(self) -> str:
        return self._read_prompt(self.system_prompt_path)

    @cached_property
    def exact_system_prompt(self) -> str:
        return self._read_prompt(self.exact_system_prompt_path)

    @cached_property
    def veo_system_prompt(self) -> str:
        return self._read_prompt(self.veo_system_prompt_path)

    @cached_property
    def veo_exact_system_prompt(self) -> str:
        return self._read_prompt(self.veo_exact_system_prompt_path)

    def _read_prompt(self, prompt_path: Path) -> str:
        prompt = prompt_path.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError(f"System prompt file is empty: {prompt_path}")
        if len(prompt) > self.fal_prompt_max_chars:
            raise ValueError(
                f"System prompt exceeds the {self.fal_prompt_max_chars} character limit: "
                f"{len(prompt)} characters in {prompt_path}"
            )
        return prompt

    def prompt_for_mode(
        self,
        generation_mode: GenerationMode,
        *,
        duration_seconds: int | None = None,
    ) -> str:
        return self.prompt_for_request(
            "kling_o1",
            generation_mode,
            duration_seconds=duration_seconds,
        )

    def prompt_for_request(
        self,
        video_model: VideoModel,
        generation_mode: GenerationMode,
        *,
        duration_seconds: int | None = None,
    ) -> str:
        _ = generation_mode
        if video_model == "veo_3_1":
            base_prompt = self.veo_system_prompt
        else:
            base_prompt = self.system_prompt
        if duration_seconds is None:
            return base_prompt
        if video_model == "kling_o1":
            prompt = self._compose_prompt(
                base_prompt,
                self._compact_duration_guidance_for_request(
                    video_model,
                    duration_seconds,
                ),
            )
            if len(prompt) <= self.fal_prompt_max_chars:
                return prompt
        else:
            prompt = self._compose_prompt(
                base_prompt,
                self._duration_guidance_for_request(
                    video_model,
                    duration_seconds,
                ),
            )
            if len(prompt) <= self.fal_prompt_max_chars:
                return prompt

        if len(base_prompt) <= self.fal_prompt_max_chars:
            return base_prompt

        raise ValueError(
            "Final assembled prompt exceeds the configured prompt length limit."
        )

    def negative_prompt_for_mode(self, generation_mode: GenerationMode) -> str:
        return self.negative_prompt_for_request("kling_o1", generation_mode)

    def negative_prompt_for_request(
        self,
        video_model: VideoModel,
        generation_mode: GenerationMode,
    ) -> str:
        _ = video_model
        _ = generation_mode
        return self.cinematic_negative_prompt

    def cfg_scale_default_for_mode(self, generation_mode: GenerationMode) -> float:
        return self.cfg_scale_default_for_request("kling_o1", generation_mode) or 0.0

    def cfg_scale_default_for_request(
        self,
        video_model: VideoModel,
        generation_mode: GenerationMode,
    ) -> float | None:
        if video_model == "veo_3_1":
            return None
        _ = generation_mode
        return self.cinematic_cfg_scale_default

    @staticmethod
    def _duration_guidance_for_request(
        video_model: VideoModel,
        duration_seconds: int,
    ) -> str:
        if video_model == "veo_3_1":
            if duration_seconds == 8:
                return (
                    "Duration guidance for an 8-second Veo 3.1 room-design showcase video:\n"
                    "- Use one slow, stable level floor-plane room-reveal move only.\n"
                    "- Keep motion readable and continuous between the anchored first and last frames.\n"
                    "- Keep standing eye height constant, horizon level, and camera pitch neutral from start to finish.\n"
                    "- No vertical rise, drop, bobbing, crane move, or tilt."
                )
            if duration_seconds == 6:
                return (
                    "Duration guidance for a 6-second Veo 3.1 room-design showcase video:\n"
                    "- Use one controlled level floor-plane reveal with a moderate pace.\n"
                    "- Keep the camera move simple and consistent from start to finish.\n"
                    "- Maintain constant eye height and avoid any up-and-down drift or tilt."
                )
            return (
                "Duration guidance for a 4-second Veo 3.1 room-design showcase video:\n"
                "- Keep to one concise level floor-plane camera action only.\n"
                "- Prioritize stability, object preservation, and a clear endpoint over coverage.\n"
                "- No vertical camera motion, crane move, bobbing, or tilt."
            )
        if duration_seconds == 10:
            return (
                "Duration guidance for a 10-second room-design showcase video:\n"
                "- Use the extra time for a slower, broader single camera pass.\n"
                "- Showcase more of the visible room, design finishes, and object groupings.\n"
                "- Keep it as one continuous move only, with no cuts, no second beat, and no unsupported off-camera reveal.\n"
                "- Favor a smooth level floor-plane room reveal at a stable eye height."
            )
        return (
            "Duration guidance for a 5-second room-design showcase video:\n"
            "- Use a concise single camera move that quickly but clearly presents the main visible design zone.\n"
            "- Reach the ending composition cleanly without rushing, without a second move, and without leaving the grounded visible room.\n"
            "- Favor a stable level floor-plane move instead of any vertical sweep."
        )

    @staticmethod
    def _compact_duration_guidance_for_request(
        video_model: VideoModel,
        duration_seconds: int,
    ) -> str:
        if video_model == "veo_3_1":
            return Settings._duration_guidance_for_request(
                video_model,
                duration_seconds,
            )
        if duration_seconds == 10:
            return (
                "10-second room showcase: one slower broad floor-plane pass; "
                "no cuts or vertical sweep."
            )
        return (
            "5-second room showcase: one concise floor-plane move; "
            "no vertical sweep."
        )

    @staticmethod
    def _compose_prompt(base_prompt: str, guidance: str) -> str:
        if not guidance:
            return base_prompt
        return f"{base_prompt}\n\n{guidance}"

    def model_id_for_video_model(self, video_model: VideoModel) -> str:
        if video_model == "veo_3_1":
            return self.fal_veo_model_id
        return self.fal_model_id

    def ensure_directories(self) -> None:
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    _ = settings.system_prompt
    _ = settings.exact_system_prompt
    _ = settings.veo_system_prompt
    _ = settings.veo_exact_system_prompt
    return settings
