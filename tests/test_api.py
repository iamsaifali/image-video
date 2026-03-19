from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, cast

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.generation import DEFAULT_GENERATION_MODE, DEFAULT_VIDEO_MODEL
from app.main import create_app
from app.schemas import VideoRequestRecord
from app.services.gemini_image import GeneratedImage, GeneratedStoryboard
from app.storage import RequestStore


class FakeFalVideoService:
    def __init__(self, outputs_dir: Path) -> None:
        self._outputs_dir = outputs_dir
        self.last_prompt: str | None = None
        self.last_duration: int | None = None
        self.last_model_id: str | None = None
        self.last_video_model: str | None = None

    def submit_request(
        self,
        *,
        model_id: str,
        video_model: str,
        start_image_path: Path,
        end_image_path: Path | None,
        prompt: str,
        duration: int,
        cfg_scale: float | None,
        negative_prompt: str,
        image_width: int,
        image_height: int,
    ) -> tuple[str, str, str | None]:
        assert start_image_path.exists()
        assert end_image_path is None or end_image_path.exists()
        assert duration in {4, 5, 6, 8, 10}
        assert negative_prompt
        assert prompt
        assert image_width == 16
        assert image_height == 16
        if video_model == "veo_3_1":
            assert cfg_scale is None
            assert end_image_path is not None
        else:
            assert cfg_scale is not None
        self.last_prompt = prompt
        self.last_duration = duration
        self.last_model_id = model_id
        self.last_video_model = video_model
        return (
            "req_123",
            "https://example.com/start.png",
            "https://example.com/end.png" if end_image_path is not None else None,
        )

    def wait_for_completion(
        self,
        record: VideoRequestRecord,
        *,
        timeout_seconds: int,
        download_result: bool,
    ) -> VideoRequestRecord:
        _ = timeout_seconds
        return self.refresh_request(record, download_result=download_result)

    def refresh_request(
        self,
        record: VideoRequestRecord,
        *,
        download_result: bool,
    ) -> VideoRequestRecord:
        _ = download_result
        record.status = "completed"
        record.remote_video_url = "https://example.com/output.mp4"
        record.local_video_path = str(self._outputs_dir / f"{record.request_id}.mp4")
        Path(record.local_video_path).write_bytes(b"video")
        return record

    def cancel_request(self, request_id: str, model_id: str) -> None:
        assert request_id == "req_123"
        assert model_id is not None


class FakeGeminiImageService:
    model = "gemini-3.1-flash-image-preview"

    def __init__(self) -> None:
        self.last_video_model: str | None = None
        self.last_duration_seconds: int | None = None

    def generate_storyboard(
        self,
        *,
        source_image_path: Path,
        output_dir: Path,
        generation_mode: str,
        duration_seconds: int = 5,
        video_model: str = DEFAULT_VIDEO_MODEL,
    ) -> GeneratedStoryboard:
        _ = generation_mode
        self.last_duration_seconds = duration_seconds
        self.last_video_model = video_model
        start_path = output_dir / "gemini_start.png"
        end_path = output_dir / "gemini_end.png"
        image_bytes = source_image_path.read_bytes()
        start_path.write_bytes(image_bytes)
        end_path.write_bytes(image_bytes)
        return GeneratedStoryboard(
            start_frame=GeneratedImage(
                path=start_path,
                mime_type="image/png",
                prompt="gemini start prompt",
                model=self.model,
                role="start_frame",
            ),
            end_frame=GeneratedImage(
                path=end_path,
                mime_type="image/png",
                prompt="gemini end prompt",
                model=self.model,
                role="end_frame",
            ),
        )


def _build_image_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (16, 16), color=(0, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def _build_settings(tmp_path: Path, *, gemini_api_key: str | None = None) -> Settings:
    payload: dict[str, Any] = {
        "FAL_KEY": "key",
        "gemini_preprocess_enabled": gemini_api_key is not None,
        "system_prompt_path": tmp_path / "prompt.txt",
        "exact_system_prompt_path": tmp_path / "exact.txt",
        "requests_dir": tmp_path / "requests",
        "uploads_dir": tmp_path / "uploads",
        "outputs_dir": tmp_path / "outputs",
    }
    if gemini_api_key is not None:
        payload["GEMINI_API_KEY"] = gemini_api_key
    return Settings.model_validate(payload)


def test_generate_and_fetch_status(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = _build_settings(tmp_path)
    store = RequestStore(settings.requests_dir)
    app = create_app(
        settings=settings,
        fal_service=cast(Any, FakeFalVideoService(settings.outputs_dir)),
        store=store,
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={"wait_for_result": "false"},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["request_id"] == "req_123"
    assert payload["status"] == "submitted"
    assert payload["generation_mode"] == DEFAULT_GENERATION_MODE
    assert payload["video_model"] == DEFAULT_VIDEO_MODEL

    status_response = client.get("/api/v1/videos/req_123")
    assert status_response.status_code == 200
    status_payload = status_response.json()
    assert status_payload["status"] == "completed"
    assert status_payload["remote_video_url"] == "https://example.com/output.mp4"
    assert status_payload["local_video_url"].endswith(
        "/generated_videos/req_123.mp4"
    )
    assert status_payload["source_image_url"].endswith(
        "/request_assets/req_123/original.png"
    )


def test_generate_accepts_duration_from_multipart_form(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = _build_settings(tmp_path)
    store = RequestStore(settings.requests_dir)
    fake_service = FakeFalVideoService(settings.outputs_dir)
    app = create_app(
        settings=settings,
        fal_service=cast(Any, fake_service),
        store=store,
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={"duration": "5", "cfg_scale": "0.5", "wait_for_result": "false"},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["duration"] == 5
    assert fake_service.last_duration == 5
    assert fake_service.last_video_model == DEFAULT_VIDEO_MODEL
    assert fake_service.last_prompt is not None
    assert "5-second room showcase" in fake_service.last_prompt
    assert len(fake_service.last_prompt) <= 2500


def test_generate_rejects_removed_exact_layout_mode(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = _build_settings(tmp_path)
    fake_service = FakeFalVideoService(settings.outputs_dir)
    store = RequestStore(settings.requests_dir)
    app = create_app(
        settings=settings,
        fal_service=cast(Any, fake_service),
        store=store,
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={
            "generation_mode": "exact_layout",
            "duration": "5",
            "wait_for_result": "false",
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "generation_mode must be: cinematic_walkthrough."


def test_generate_includes_10_second_showcase_guidance(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = _build_settings(tmp_path)
    fake_service = FakeFalVideoService(settings.outputs_dir)
    store = RequestStore(settings.requests_dir)
    app = create_app(
        settings=settings,
        fal_service=cast(Any, fake_service),
        store=store,
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={"duration": "10", "wait_for_result": "false"},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["duration"] == 10
    assert fake_service.last_duration == 10
    assert fake_service.last_prompt is not None
    assert "10-second room showcase" in fake_service.last_prompt
    assert "slower broad floor-plane pass" in fake_service.last_prompt
    assert len(fake_service.last_prompt) <= 2500


def test_generate_uses_veo_model_specific_prompt_and_duration(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")
    veo_prompt_path = tmp_path / "veo_prompt.txt"
    veo_prompt_path.write_text("veo cinematic prompt", encoding="utf-8")
    veo_exact_prompt_path = tmp_path / "veo_exact.txt"
    veo_exact_prompt_path.write_text("veo exact prompt", encoding="utf-8")

    settings = Settings.model_validate(
        {
            "FAL_KEY": "key",
            "gemini_preprocess_enabled": False,
            "system_prompt_path": prompt_path,
            "exact_system_prompt_path": exact_prompt_path,
            "veo_system_prompt_path": veo_prompt_path,
            "veo_exact_system_prompt_path": veo_exact_prompt_path,
            "requests_dir": tmp_path / "requests",
            "uploads_dir": tmp_path / "uploads",
            "outputs_dir": tmp_path / "outputs",
        }
    )
    fake_service = FakeFalVideoService(settings.outputs_dir)
    store = RequestStore(settings.requests_dir)
    app = create_app(
        settings=settings,
        fal_service=cast(Any, fake_service),
        store=store,
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={
            "video_model": "veo_3_1",
            "duration": "8",
            "wait_for_result": "false",
        },
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["video_model"] == "veo_3_1"
    assert payload["duration"] == 8
    assert payload["cfg_scale"] is None
    assert fake_service.last_video_model == "veo_3_1"
    assert fake_service.last_model_id == "fal-ai/veo3.1/first-last-frame-to-video"
    assert fake_service.last_prompt is not None
    assert fake_service.last_prompt.startswith("veo cinematic prompt")
    assert "8-second Veo 3.1 room-design showcase video" in fake_service.last_prompt
    assert "level floor-plane room-reveal move" in fake_service.last_prompt
    assert "No vertical rise, drop, bobbing, crane move, or tilt." in fake_service.last_prompt


def test_generate_rejects_invalid_duration_for_veo(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = _build_settings(tmp_path)
    store = RequestStore(settings.requests_dir)
    app = create_app(
        settings=settings,
        fal_service=cast(Any, FakeFalVideoService(settings.outputs_dir)),
        store=store,
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={
            "video_model": "veo_3_1",
            "duration": "5",
            "wait_for_result": "false",
        },
    )

    assert response.status_code == 422
    assert (
        response.json()["detail"]
        == "duration must be one of: 4, 6, 8 seconds for the selected video model."
    )


def test_generate_rejects_cfg_scale_above_one(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = _build_settings(tmp_path)
    store = RequestStore(settings.requests_dir)
    app = create_app(
        settings=settings,
        fal_service=cast(Any, FakeFalVideoService(settings.outputs_dir)),
        store=store,
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={"cfg_scale": "1.1", "duration": "5", "wait_for_result": "false"},
    )

    assert response.status_code == 422
    assert (
        response.json()["detail"]
        == "cfg_scale must be less than or equal to 1."
    )


def test_generate_uses_gemini_preprocessed_image_when_configured(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")

    settings = _build_settings(tmp_path, gemini_api_key="gemini-key")
    store = RequestStore(settings.requests_dir)
    fake_gemini = FakeGeminiImageService()
    app = create_app(
        settings=settings,
        fal_service=cast(Any, FakeFalVideoService(settings.outputs_dir)),
        store=store,
        gemini_service=cast(Any, fake_gemini),
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={"wait_for_result": "false"},
    )

    assert response.status_code == 202
    record = store.load("req_123")
    assert record is not None
    assert record.preprocessed_image_path is not None
    assert record.preprocessed_image_path.endswith("gemini_start.png")
    assert record.end_frame_image_path is not None
    assert record.end_frame_image_path.endswith("gemini_end.png")
    assert (
        record.image_preprocessing_model
        == "gemini-3.1-flash-image-preview"
    )
    payload = response.json()
    assert payload["preprocessed_image_url"].endswith(
        "/request_assets/req_123/gemini_start.png"
    )
    assert payload["end_frame_image_url"].endswith(
        "/request_assets/req_123/gemini_end.png"
    )
    assert fake_gemini.last_video_model == DEFAULT_VIDEO_MODEL
    assert fake_gemini.last_duration_seconds == 5


def test_generate_passes_selected_veo_model_to_gemini_storyboard(
    tmp_path: Path,
) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("cinematic prompt", encoding="utf-8")
    exact_prompt_path = tmp_path / "exact.txt"
    exact_prompt_path.write_text("exact prompt", encoding="utf-8")
    veo_prompt_path = tmp_path / "veo_prompt.txt"
    veo_prompt_path.write_text("veo cinematic prompt", encoding="utf-8")
    veo_exact_prompt_path = tmp_path / "veo_exact.txt"
    veo_exact_prompt_path.write_text("veo exact prompt", encoding="utf-8")

    settings = Settings.model_validate(
        {
            "FAL_KEY": "key",
            "GEMINI_API_KEY": "gemini-key",
            "gemini_preprocess_enabled": True,
            "system_prompt_path": prompt_path,
            "exact_system_prompt_path": exact_prompt_path,
            "veo_system_prompt_path": veo_prompt_path,
            "veo_exact_system_prompt_path": veo_exact_prompt_path,
            "requests_dir": tmp_path / "requests",
            "uploads_dir": tmp_path / "uploads",
            "outputs_dir": tmp_path / "outputs",
        }
    )
    store = RequestStore(settings.requests_dir)
    fake_gemini = FakeGeminiImageService()
    app = create_app(
        settings=settings,
        fal_service=cast(Any, FakeFalVideoService(settings.outputs_dir)),
        store=store,
        gemini_service=cast(Any, fake_gemini),
    )
    client = TestClient(app)

    response = client.post(
        "/api/v1/videos/generate",
        files={"image": ("room.png", _build_image_bytes(), "image/png")},
        data={
            "video_model": "veo_3_1",
            "duration": "8",
            "wait_for_result": "false",
        },
    )

    assert response.status_code == 202
    assert fake_gemini.last_video_model == "veo_3_1"
    assert fake_gemini.last_duration_seconds == 8
