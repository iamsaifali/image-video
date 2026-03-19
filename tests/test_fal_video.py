from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from time import sleep
from types import SimpleNamespace

from app.config import Settings
from app.services.fal_video import FalVideoService


def _build_settings(tmp_path: Path, *, model_id: str | None = None) -> Settings:
    payload = {
        "FAL_KEY": "key",
        "system_prompt_path": tmp_path / "prompt.txt",
        "requests_dir": tmp_path / "requests",
        "uploads_dir": tmp_path / "uploads",
        "outputs_dir": tmp_path / "outputs",
    }
    if model_id is not None:
        payload["fal_model_id"] = model_id
    return Settings.model_validate(payload)


def test_download_result_is_safe_under_concurrent_polls(tmp_path: Path, monkeypatch) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")

    settings = _build_settings(tmp_path)
    service = FalVideoService(settings)
    barrier = threading.Barrier(2)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self):
            yield b"video"
            barrier.wait(timeout=2)

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def stream(self, method: str, url: str):
            assert method == "GET"
            assert url == "https://example.com/video.mp4"
            return FakeResponse()

    monkeypatch.setattr("app.services.fal_video.httpx.Client", FakeClient)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            service.download_result,
            "req_123",
            "https://example.com/video.mp4",
        )
        second = executor.submit(
            service.download_result,
            "req_123",
            "https://example.com/video.mp4",
        )

    destination = settings.outputs_dir / "req_123.mp4"
    assert first.result() == destination
    assert second.result() == destination
    assert destination.read_bytes() == b"video"


def test_submit_request_uses_start_end_frames_for_o1(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")
    settings = _build_settings(
        tmp_path,
        model_id="fal-ai/kling-video/o1/image-to-video",
    )
    service = FalVideoService(settings)
    captured: dict[str, object] = {}

    class FakeClient:
        def upload_file(self, path: Path) -> str:
            return f"https://example.com/{path.name}"

        def submit(
            self,
            model_id: str,
            *,
            arguments: dict[str, object],
            start_timeout: int,
        ) -> SimpleNamespace:
            captured["model_id"] = model_id
            captured["arguments"] = arguments
            captured["start_timeout"] = start_timeout
            return SimpleNamespace(request_id="req_o1")

    service._client = FakeClient()  # type: ignore[assignment]  # pylint: disable=protected-access
    start_image = tmp_path / "start.png"
    end_image = tmp_path / "end.png"
    start_image.write_bytes(b"start")
    end_image.write_bytes(b"end")

    request_id, start_url, end_url = service.submit_request(
        model_id="fal-ai/kling-video/o1/image-to-video",
        video_model="kling_o1",
        start_image_path=start_image,
        end_image_path=end_image,
        prompt="room prompt",
        duration=5,
        cfg_scale=0.6,
        negative_prompt="no drift",
        image_width=1024,
        image_height=1024,
    )

    assert request_id == "req_o1"
    assert start_url == "https://example.com/start.png"
    assert end_url == "https://example.com/end.png"
    assert captured["model_id"] == "fal-ai/kling-video/o1/image-to-video"
    assert captured["start_timeout"] == settings.request_start_timeout_seconds
    assert captured["arguments"] == {
        "prompt": "room prompt",
        "start_image_url": "https://example.com/start.png",
        "end_image_url": "https://example.com/end.png",
        "duration": "5",
        "aspect_ratio": "1:1",
        "negative_prompt": "no drift",
        "cfg_scale": 0.6,
    }


def test_submit_request_uses_veo_first_last_frame_arguments(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")
    settings = _build_settings(tmp_path)
    service = FalVideoService(settings)
    captured: dict[str, object] = {}

    class FakeClient:
        def upload_file(self, path: Path) -> str:
            return f"https://example.com/{path.name}"

        def submit(
            self,
            model_id: str,
            *,
            arguments: dict[str, object],
            start_timeout: int,
        ) -> SimpleNamespace:
            captured["model_id"] = model_id
            captured["arguments"] = arguments
            captured["start_timeout"] = start_timeout
            return SimpleNamespace(request_id="req_veo")

    service._client = FakeClient()  # type: ignore[assignment]  # pylint: disable=protected-access
    start_image = tmp_path / "start.png"
    end_image = tmp_path / "end.png"
    start_image.write_bytes(b"start")
    end_image.write_bytes(b"end")

    request_id, start_url, end_url = service.submit_request(
        model_id="fal-ai/veo3.1/first-last-frame-to-video",
        video_model="veo_3_1",
        start_image_path=start_image,
        end_image_path=end_image,
        prompt="camera-only room showcase",
        duration=8,
        cfg_scale=None,
        negative_prompt="no drift",
        image_width=1024,
        image_height=1024,
    )

    assert request_id == "req_veo"
    assert start_url == "https://example.com/start.png"
    assert end_url == "https://example.com/end.png"
    assert captured["model_id"] == "fal-ai/veo3.1/first-last-frame-to-video"
    assert captured["start_timeout"] == settings.request_start_timeout_seconds
    assert captured["arguments"] == {
        "prompt": "camera-only room showcase",
        "first_frame_url": "https://example.com/start.png",
        "last_frame_url": "https://example.com/end.png",
        "duration": "8s",
        "aspect_ratio": "auto",
        "negative_prompt": "no drift",
    }


def test_ensure_video_dimensions_resizes_when_needed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")
    settings = _build_settings(tmp_path)
    service = FalVideoService(settings)
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"original")
    commands: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs):
        commands.append(command)
        if command[0] == "ffprobe":
            return SimpleNamespace(
                stdout=json.dumps(
                    {"streams": [{"width": 1440, "height": 1440}]}
                ),
                stderr="",
            )
        if command[0] == "ffmpeg":
            Path(command[-1]).write_bytes(b"resized")
            return SimpleNamespace(stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {command}")

    monkeypatch.setattr("app.services.fal_video.subprocess.run", fake_run)

    service._ensure_video_dimensions(  # pylint: disable=protected-access
        video_path,
        target_width=1024,
        target_height=1024,
    )

    assert video_path.read_bytes() == b"resized"
    assert commands[0][0] == "ffprobe"
    assert commands[1][0] == "ffmpeg"
    assert "scale=1024:1024" in commands[1]


def test_ensure_video_dimensions_is_safe_under_concurrent_polls(
    tmp_path: Path,
    monkeypatch,
) -> None:
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text("room prompt", encoding="utf-8")
    settings = _build_settings(tmp_path)
    service = FalVideoService(settings)
    video_path = tmp_path / "video.mp4"
    video_path.write_bytes(b"original")
    state = {"width": 1440, "height": 1440, "ffmpeg_runs": 0}

    def fake_run(command: list[str], **_kwargs):
        if command[0] == "ffprobe":
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "streams": [
                            {
                                "width": state["width"],
                                "height": state["height"],
                            }
                        ]
                    }
                ),
                stderr="",
            )
        if command[0] == "ffmpeg":
            state["ffmpeg_runs"] += 1
            sleep(0.05)
            state["width"] = 1024
            state["height"] = 1024
            Path(command[-1]).write_bytes(b"resized")
            return SimpleNamespace(stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {command}")

    monkeypatch.setattr("app.services.fal_video.subprocess.run", fake_run)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            service._ensure_video_dimensions,  # pylint: disable=protected-access
            video_path,
            target_width=1024,
            target_height=1024,
        )
        second = executor.submit(
            service._ensure_video_dimensions,  # pylint: disable=protected-access
            video_path,
            target_width=1024,
            target_height=1024,
        )

    assert first.result() is None
    assert second.result() is None
    assert state["ffmpeg_runs"] == 1
    assert video_path.read_bytes() == b"resized"
