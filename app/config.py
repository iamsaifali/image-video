from __future__ import annotations

from functools import cached_property, lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.generation import DEFAULT_GENERATION_MODE, GenerationMode, parse_generation_mode


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    fal_key: str = Field(alias="FAL_KEY", repr=False)
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY", repr=False)
    fal_model_id: str = "fal-ai/kling-video/o1/image-to-video"
    gemini_image_model_id: str = "gemini-3.1-flash-image-preview"
    fal_prompt_max_chars: int = 2500
    gemini_request_timeout_seconds: float = 120.0
    gemini_preprocess_enabled: bool = True
    default_generation_mode: GenerationMode = DEFAULT_GENERATION_MODE
    cors_origins: list[str] = [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]
    system_prompt_path: Path = BASE_DIR / "system_prompt.txt"
    exact_system_prompt_path: Path = BASE_DIR / "system_prompt_exact.txt"
    requests_dir: Path = BASE_DIR / "data" / "requests"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    outputs_dir: Path = BASE_DIR / "generated_videos"
    max_upload_bytes: int = 20 * 1024 * 1024
    request_poll_interval_seconds: float = 2.0
    request_start_timeout_seconds: int = 300
    wait_timeout_seconds: int = 900
    download_timeout_seconds: float = 300.0
    cinematic_cfg_scale_default: float = 0.65
    exact_cfg_scale_default: float = 0.5
    cinematic_negative_prompt: str = (
        "changed room layout, changed architecture, moved furniture, added furniture, removed furniture, "
        "wrong window placement, wrong door placement, hallucinated decor, object motion, furniture motion, "
        "warped geometry, inconsistent scale, flicker, morphing, frame drift, low quality, blur, artifacts"
    )
    exact_negative_prompt: str = (
        "changed viewpoint, dramatic reinterpretation, added furniture, removed furniture, moved furniture, "
        "changed room layout, wrong window placement, wrong door placement, object motion, furniture motion, "
        "blur, low quality, artifacts, flicker, distortion, warped geometry"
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

    def prompt_for_mode(self, generation_mode: GenerationMode) -> str:
        if generation_mode == "cinematic_walkthrough":
            return self.system_prompt
        return self.exact_system_prompt

    def negative_prompt_for_mode(self, generation_mode: GenerationMode) -> str:
        if generation_mode == "cinematic_walkthrough":
            return self.cinematic_negative_prompt
        return self.exact_negative_prompt

    def cfg_scale_default_for_mode(self, generation_mode: GenerationMode) -> float:
        if generation_mode == "cinematic_walkthrough":
            return self.cinematic_cfg_scale_default
        return self.exact_cfg_scale_default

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
    return settings
