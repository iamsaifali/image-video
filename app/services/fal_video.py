from __future__ import annotations

import mimetypes
import json
from pathlib import Path
import subprocess
import threading
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urlparse

import httpx
from fal_client import Completed, InProgress, Queued, SyncClient
from fal_client.auth import MissingCredentialsError
from fal_client.client import (
    FalClientError,
    FalClientHTTPError,
    FalClientTimeoutError,
    Status,
)

from app.config import Settings
from app.generation import VideoModel
from app.schemas import VideoRequestRecord


class FalVideoService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = SyncClient(
            key=settings.fal_key,
            default_timeout=settings.download_timeout_seconds,
        )
        self._resize_locks: dict[Path, threading.Lock] = {}
        self._resize_locks_guard = threading.Lock()

    def submit_request(
        self,
        *,
        model_id: str,
        video_model: VideoModel,
        start_image_path: Path,
        end_image_path: Path | None,
        prompt: str,
        duration: int,
        cfg_scale: float | None,
        negative_prompt: str,
        image_width: int,
        image_height: int,
    ) -> tuple[str, str, str | None]:
        start_image_url = self._client.upload_file(start_image_path)
        end_image_url = (
            self._client.upload_file(end_image_path)
            if end_image_path is not None
            else None
        )
        arguments = self._build_submit_arguments(
            video_model=video_model,
            prompt=prompt,
            duration=duration,
            cfg_scale=cfg_scale,
            negative_prompt=negative_prompt,
            start_image_url=start_image_url,
            end_image_url=end_image_url,
            image_width=image_width,
            image_height=image_height,
        )
        handle = self._client.submit(
            model_id,
            arguments=arguments,
            start_timeout=self._settings.request_start_timeout_seconds,
        )
        return handle.request_id, start_image_url, end_image_url

    def refresh_request(
        self,
        record: VideoRequestRecord,
        *,
        download_result: bool,
    ) -> VideoRequestRecord:
        if record.status in {"failed", "cancelled"}:
            return record

        try:
            status = self._client.status(
                record.model_id,
                record.request_id,
                with_logs=True,
            )
            self._apply_status(record, status)

            if isinstance(status, Completed):
                result = self._client.result(
                    record.model_id,
                    record.request_id,
                )
                record.result_payload = result
                record.remote_video_url = self.extract_video_url(result)
                if record.remote_video_url is None:
                    raise RuntimeError(
                        "fal returned a completed job without a video URL."
                    )
                if download_result:
                    if (
                        record.local_video_path
                        and Path(record.local_video_path).exists()
                    ):
                        self._ensure_video_dimensions(
                            Path(record.local_video_path),
                            target_width=record.image_width,
                            target_height=record.image_height,
                        )
                        return record
                    try:
                        downloaded_path = self.download_result(
                            record.request_id,
                            record.remote_video_url,
                        )
                        self._ensure_video_dimensions(
                            downloaded_path,
                            target_width=record.image_width,
                            target_height=record.image_height,
                        )
                        record.local_video_path = str(downloaded_path)
                    except httpx.HTTPError as exc:
                        record.error = (
                            "Video generated but local download failed: "
                            f"{exc}"
                        )
                        record.touch()
                    except RuntimeError as exc:
                        record.error = (
                            "Video generated but post-processing failed: "
                            f"{exc}"
                        )
                        record.touch()
        except (
            FalClientHTTPError,
            FalClientTimeoutError,
            FalClientError,
            MissingCredentialsError,
            httpx.HTTPError,
            RuntimeError,
        ) as exc:
            record.status = "failed"
            record.error = str(exc)
            record.touch()

        return record

    def wait_for_completion(
        self,
        record: VideoRequestRecord,
        *,
        timeout_seconds: int,
        download_result: bool,
    ) -> VideoRequestRecord:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            record = self.refresh_request(
                record,
                download_result=download_result,
            )
            if record.status in {"completed", "failed", "cancelled"}:
                return record
            time.sleep(self._settings.request_poll_interval_seconds)
        record.error = (
            "Timed out waiting for completion after "
            f"{timeout_seconds} seconds."
        )
        record.touch()
        return record

    def cancel_request(self, request_id: str, model_id: str) -> None:
        self._client.cancel(model_id, request_id)

    def download_result(self, request_id: str, remote_video_url: str) -> Path:
        self._settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        extension = self._guess_video_extension(remote_video_url)
        destination = self._settings.outputs_dir / f"{request_id}{extension}"
        if destination.exists():
            return destination

        temp_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{request_id}.",
                suffix=f"{extension}.part",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                with httpx.Client(
                    timeout=self._settings.download_timeout_seconds,
                    follow_redirects=True,
                ) as client:
                    with client.stream("GET", remote_video_url) as response:
                        response.raise_for_status()
                        for chunk in response.iter_bytes():
                            if chunk:
                                handle.write(chunk)
            temp_path.replace(destination)
            return destination
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def extract_video_url(payload: dict) -> str | None:
        direct_candidates = [
            payload.get("video_url"),
            payload.get("url"),
        ]
        for candidate in direct_candidates:
            if isinstance(candidate, str) and candidate:
                return candidate

        nested_dict_candidates = [
            payload.get("video"),
            payload.get("output"),
        ]
        for candidate in nested_dict_candidates:
            if isinstance(candidate, dict):
                url = candidate.get("url")
                if isinstance(url, str) and url:
                    return url

        list_candidates = [
            payload.get("videos"),
            payload.get("outputs"),
        ]
        for candidate in list_candidates:
            if isinstance(candidate, list):
                for item in candidate:
                    if isinstance(item, dict):
                        url = item.get("url")
                        if isinstance(url, str) and url:
                            return url

        return None

    @staticmethod
    def _guess_video_extension(remote_video_url: str) -> str:
        parsed = urlparse(remote_video_url)
        suffix = Path(parsed.path).suffix
        if suffix:
            return suffix
        guessed, _ = mimetypes.guess_type(remote_video_url)
        if guessed:
            extension = mimetypes.guess_extension(guessed)
            if extension:
                return extension
        return ".mp4"

    def _build_submit_arguments(
        self,
        *,
        video_model: VideoModel,
        prompt: str,
        duration: int,
        cfg_scale: float | None,
        negative_prompt: str,
        start_image_url: str,
        end_image_url: str | None,
        image_width: int,
        image_height: int,
    ) -> dict[str, str | float]:
        if video_model == "veo_3_1":
            if end_image_url is None:
                raise RuntimeError(
                    "Veo 3.1 requires both first and last frame images."
                )
            return {
                "prompt": prompt,
                "first_frame_url": start_image_url,
                "last_frame_url": end_image_url,
                "duration": f"{duration}s",
                "aspect_ratio": "auto",
                "negative_prompt": negative_prompt,
            }

        if self._uses_o1_workflow:
            if cfg_scale is None:
                raise RuntimeError("Kling O1 requires cfg_scale.")
            arguments: dict[str, str | float] = {
                "prompt": prompt,
                "start_image_url": start_image_url,
                "duration": str(duration),
                "aspect_ratio": self._aspect_ratio_for_dimensions(
                    image_width,
                    image_height,
                ),
                "negative_prompt": negative_prompt,
                "cfg_scale": cfg_scale,
            }
            if end_image_url is not None:
                arguments["end_image_url"] = end_image_url
            return arguments

        if cfg_scale is None:
            raise RuntimeError("Selected fal workflow requires cfg_scale.")
        return {
            "prompt": prompt,
            "image_url": start_image_url,
            "duration": duration,
            "cfg_scale": cfg_scale,
            "negative_prompt": negative_prompt,
        }

    @property
    def _uses_o1_workflow(self) -> bool:
        return "kling-video/o1" in self._settings.fal_model_id

    @staticmethod
    def _aspect_ratio_for_dimensions(
        image_width: int,
        image_height: int,
    ) -> str:
        ratio = image_width / image_height
        candidates = {
            "1:1": 1.0,
            "16:9": 16 / 9,
            "9:16": 9 / 16,
        }
        return min(
            candidates,
            key=lambda aspect_ratio: abs(candidates[aspect_ratio] - ratio),
        )

    def _ensure_video_dimensions(
        self,
        video_path: Path,
        *,
        target_width: int,
        target_height: int,
    ) -> None:
        resize_lock = self._resize_lock_for(video_path)
        with resize_lock:
            current_width, current_height = self._probe_video_dimensions(
                video_path
            )
            if (
                current_width,
                current_height,
            ) == (target_width, target_height):
                return

            temp_output: Path | None = None
            try:
                with NamedTemporaryFile(
                    mode="wb",
                    dir=video_path.parent,
                    prefix=f".{video_path.stem}.resized.",
                    suffix=video_path.suffix,
                    delete=False,
                ) as handle:
                    temp_output = Path(handle.name)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(video_path),
                        "-vf",
                        f"scale={target_width}:{target_height}",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "medium",
                        "-crf",
                        "18",
                        "-c:a",
                        "copy",
                        str(temp_output),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                if not temp_output.exists():
                    raise RuntimeError(
                        "ffmpeg resize did not produce an output file."
                    )
                temp_output.replace(video_path)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(
                    exc.stderr.strip() or "ffmpeg resize failed."
                ) from exc
            finally:
                if temp_output is not None and temp_output.exists():
                    temp_output.unlink()

    def _resize_lock_for(self, video_path: Path) -> threading.Lock:
        normalized_path = video_path.resolve()
        with self._resize_locks_guard:
            lock = self._resize_locks.get(normalized_path)
            if lock is None:
                lock = threading.Lock()
                self._resize_locks[normalized_path] = lock
            return lock

    @staticmethod
    def _probe_video_dimensions(video_path: Path) -> tuple[int, int]:
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "json",
                    str(video_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                exc.stderr.strip() or "ffprobe failed."
            ) from exc

        payload = json.loads(result.stdout)
        streams = payload.get("streams")
        if not isinstance(streams, list) or not streams:
            raise RuntimeError("ffprobe did not return a video stream.")
        stream = streams[0]
        width = stream.get("width")
        height = stream.get("height")
        if not isinstance(width, int) or not isinstance(height, int):
            raise RuntimeError("ffprobe did not return valid dimensions.")
        return width, height

    @staticmethod
    def _apply_status(record: VideoRequestRecord, status: Status) -> None:
        record.error = None
        if isinstance(status, Queued):
            record.status = "in_queue"
            record.queue_position = status.position
            record.logs = []
        elif isinstance(status, InProgress):
            record.status = "in_progress"
            record.queue_position = None
            record.logs = status.logs or []
        elif isinstance(status, Completed):
            record.status = "completed"
            record.queue_position = None
            record.logs = status.logs or []
            record.metrics = status.metrics
        else:
            raise RuntimeError(f"Unhandled fal status type: {type(status)!r}")

        record.touch()
