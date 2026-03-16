from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.generation import DEFAULT_GENERATION_MODE, GenerationMode


VideoJobStatus = Literal[
    "submitted",
    "in_queue",
    "in_progress",
    "completed",
    "failed",
    "cancelled",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class VideoRequestRecord(BaseModel):
    request_id: str
    status: VideoJobStatus
    generation_mode: GenerationMode = DEFAULT_GENERATION_MODE
    model_id: str
    prompt: str
    negative_prompt: str
    duration: int
    cfg_scale: float
    source_image_path: str
    normalized_image_path: str
    preprocessed_image_path: str | None = None
    end_frame_image_path: str | None = None
    image_preprocessing_model: str | None = None
    image_preprocessing_prompt: str | None = None
    image_preprocessing_end_prompt: str | None = None
    image_width: int
    image_height: int
    queue_position: int | None = None
    logs: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    remote_image_url: str | None = None
    remote_end_image_url: str | None = None
    remote_video_url: str | None = None
    local_video_path: str | None = None
    result_payload: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def touch(self) -> None:
        self.updated_at = utc_now()

    @property
    def local_video_file(self) -> Path | None:
        if self.local_video_path is None:
            return None
        return Path(self.local_video_path)


class VideoJobResponse(BaseModel):
    request_id: str
    status: VideoJobStatus
    generation_mode: GenerationMode = DEFAULT_GENERATION_MODE
    model_id: str
    duration: int
    cfg_scale: float
    queue_position: int | None = None
    image_preprocessing_model: str | None = None
    source_image_url: str | None = None
    preprocessed_image_url: str | None = None
    end_frame_image_url: str | None = None
    remote_video_url: str | None = None
    local_video_path: str | None = None
    local_video_url: str | None = None
    logs: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(
        cls,
        record: VideoRequestRecord,
        *,
        local_video_url: str | None = None,
        source_image_url: str | None = None,
        preprocessed_image_url: str | None = None,
        end_frame_image_url: str | None = None,
    ) -> "VideoJobResponse":
        return cls(
            request_id=record.request_id,
            status=record.status,
            generation_mode=record.generation_mode,
            model_id=record.model_id,
            duration=record.duration,
            cfg_scale=record.cfg_scale,
            queue_position=record.queue_position,
            image_preprocessing_model=record.image_preprocessing_model,
            source_image_url=source_image_url,
            preprocessed_image_url=preprocessed_image_url,
            end_frame_image_url=end_frame_image_url,
            remote_video_url=record.remote_video_url,
            local_video_path=record.local_video_path,
            local_video_url=local_video_url,
            logs=record.logs,
            metrics=record.metrics,
            error=record.error,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )
