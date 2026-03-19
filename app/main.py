from __future__ import annotations

from contextlib import asynccontextmanager
import shutil
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.generation import (
    DEFAULT_GENERATION_MODE,
    DEFAULT_VIDEO_MODEL,
    parse_generation_mode,
    parse_video_model,
    supported_durations_for_video_model,
)
from app.schemas import VideoJobResponse, VideoRequestRecord
from app.services.fal_video import FalVideoService
from app.services.gemini_image import (
    GeneratedImage,
    GeneratedStoryboard,
    GeminiImageService,
)
from app.services.image_processing import PreparedImage, prepare_uploaded_image
from app.storage import RequestStore


def _stage_to_request_directory(
    prepared_image: PreparedImage,
    uploads_dir: Path,
    request_id: str,
    generated_images: list[GeneratedImage] | None = None,
) -> tuple[PreparedImage, dict[str, Path]]:
    source_dir = prepared_image.source_path.parent
    destination_dir = uploads_dir / request_id
    source_dir.replace(destination_dir)
    staged_image = PreparedImage(
        source_path=destination_dir / prepared_image.source_path.name,
        normalized_path=destination_dir / prepared_image.normalized_path.name,
        width=prepared_image.width,
        height=prepared_image.height,
    )
    staged_generated_paths = {
        generated_image.role: destination_dir / generated_image.path.name
        for generated_image in (generated_images or [])
    }
    return staged_image, staged_generated_paths


def create_app(
    settings: Settings | None = None,
    fal_service: FalVideoService | None = None,
    store: RequestStore | None = None,
    gemini_service: GeminiImageService | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_settings.ensure_directories()
    request_store = store or RequestStore(app_settings.requests_dir)
    video_service = fal_service or FalVideoService(app_settings)
    image_service = gemini_service
    if (
        image_service is None
        and app_settings.gemini_preprocess_enabled
        and app_settings.gemini_api_key
    ):
        image_service = GeminiImageService(
            api_key=app_settings.gemini_api_key,
            model=app_settings.gemini_image_model_id,
            timeout_seconds=app_settings.gemini_request_timeout_seconds,
        )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        app_settings.ensure_directories()
        fastapi_app.state.settings = app_settings
        fastapi_app.state.request_store = request_store
        fastapi_app.state.video_service = video_service
        fastapi_app.state.gemini_service = image_service
        yield

    app = FastAPI(
        title="Image to Video API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )
    app.mount(
        "/generated_videos",
        StaticFiles(directory=app_settings.outputs_dir),
        name="generated_videos",
    )
    app.mount(
        "/request_assets",
        StaticFiles(directory=app_settings.uploads_dir),
        name="request_assets",
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {
            "status": "ok",
            "model": app_settings.model_id_for_video_model(
                app_settings.default_video_model
            ),
            "image_preprocessing_model": (
                image_service.model if image_service is not None else None
            ),
            "system_prompt_path": str(app_settings.system_prompt_path),
            "default_generation_mode": app_settings.default_generation_mode,
            "default_video_model": app_settings.default_video_model,
            "available_video_models": ["kling_o1", "veo_3_1"],
        }

    @app.post(
        "/api/v1/videos/generate",
        response_model=VideoJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def generate_video(
        request: Request,
        response: Response,
        image: Annotated[UploadFile, File(description="Single input room image")],
        video_model: Annotated[str, Form()] = DEFAULT_VIDEO_MODEL,
        generation_mode: Annotated[str, Form()] = DEFAULT_GENERATION_MODE,
        duration: Annotated[int, Form()] = 5,
        cfg_scale: Annotated[float | None, Form()] = None,
        wait_for_result: Annotated[bool, Form()] = False,
        wait_timeout_seconds: Annotated[int | None, Form(gt=0)] = None,
        download_result: Annotated[bool, Form()] = True,
        negative_prompt: Annotated[str | None, Form()] = None,
    ) -> VideoJobResponse:
        try:
            selected_generation_mode = parse_generation_mode(generation_mode)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        try:
            selected_video_model = parse_video_model(video_model)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        supported_durations = supported_durations_for_video_model(
            selected_video_model
        )
        if duration not in supported_durations:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "duration must be one of: "
                    + ", ".join(str(value) for value in supported_durations)
                    + " seconds for the selected video model."
                ),
            )
        if cfg_scale is not None and cfg_scale <= 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="cfg_scale must be greater than 0.",
            )
        if cfg_scale is not None and cfg_scale > 1:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="cfg_scale must be less than or equal to 1.",
            )

        staging_id = uuid4().hex
        prepared_image = await prepare_uploaded_image(
            image,
            uploads_dir=app_settings.uploads_dir,
            staging_id=staging_id,
            max_upload_bytes=app_settings.max_upload_bytes,
        )
        generated_storyboard: GeneratedStoryboard | None = None

        if image_service is not None:
            try:
                generated_storyboard = await run_in_threadpool(
                    image_service.generate_storyboard,
                    source_image_path=prepared_image.normalized_path,
                    output_dir=prepared_image.source_path.parent,
                    generation_mode=selected_generation_mode,
                    duration_seconds=duration,
                    video_model=selected_video_model,
                )
            except Exception as exc:
                shutil.rmtree(
                    app_settings.uploads_dir / staging_id,
                    ignore_errors=True,
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Failed to generate the Gemini storyboard: {exc}",
                ) from exc
        elif selected_video_model == "veo_3_1":
            try:
                generated_storyboard = await run_in_threadpool(
                    _build_camera_only_storyboard,
                    source_image_path=prepared_image.normalized_path,
                    output_dir=prepared_image.source_path.parent,
                    duration_seconds=duration,
                )
            except Exception as exc:
                shutil.rmtree(
                    app_settings.uploads_dir / staging_id,
                    ignore_errors=True,
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Failed to prepare the Veo storyboard: {exc}",
                ) from exc

        if selected_video_model == "veo_3_1":
            resolved_cfg_scale = None
        else:
            resolved_cfg_scale = (
                cfg_scale
                if cfg_scale is not None
                else app_settings.cfg_scale_default_for_request(
                    selected_video_model,
                    selected_generation_mode,
                )
            )
        prompt = app_settings.prompt_for_request(
            selected_video_model,
            selected_generation_mode,
            duration_seconds=duration,
        )
        negative = (
            negative_prompt.strip()
            if negative_prompt
            else app_settings.negative_prompt_for_request(
                selected_video_model,
                selected_generation_mode,
            )
        )
        selected_model_id = app_settings.model_id_for_video_model(
            selected_video_model
        )

        try:
            request_id, remote_image_url, remote_end_image_url = (
                await run_in_threadpool(
                video_service.submit_request,
                    model_id=selected_model_id,
                    video_model=selected_video_model,
                    start_image_path=(
                        generated_storyboard.start_frame.path
                        if generated_storyboard is not None
                        else prepared_image.normalized_path
                    ),
                    end_image_path=(
                        generated_storyboard.end_frame.path
                        if generated_storyboard is not None
                        else None
                    ),
                    prompt=prompt,
                    duration=duration,
                    cfg_scale=resolved_cfg_scale,
                    negative_prompt=negative,
                    image_width=prepared_image.width,
                    image_height=prepared_image.height,
                )
            )
        except Exception as exc:
            shutil.rmtree(
                app_settings.uploads_dir / staging_id,
                ignore_errors=True,
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to submit the fal generation request: {exc}",
            ) from exc

        staged_image, staged_generated_image_paths = _stage_to_request_directory(
            prepared_image,
            app_settings.uploads_dir,
            request_id,
            [
                generated_storyboard.start_frame,
                generated_storyboard.end_frame,
            ]
            if generated_storyboard is not None
            else None,
        )
        record = VideoRequestRecord(
            request_id=request_id,
            status="submitted",
            generation_mode=selected_generation_mode,
            video_model=selected_video_model,
            model_id=selected_model_id,
            prompt=prompt,
            negative_prompt=negative,
            duration=duration,
            cfg_scale=resolved_cfg_scale,
            source_image_path=str(staged_image.source_path),
            normalized_image_path=str(staged_image.normalized_path),
            preprocessed_image_path=(
                str(staged_generated_image_paths["start_frame"])
                if "start_frame" in staged_generated_image_paths
                else None
            ),
            end_frame_image_path=(
                str(staged_generated_image_paths["end_frame"])
                if "end_frame" in staged_generated_image_paths
                else None
            ),
            image_preprocessing_model=(
                image_service.model
                if generated_storyboard is not None and image_service is not None
                else None
            ),
            image_preprocessing_prompt=(
                generated_storyboard.start_frame.prompt
                if generated_storyboard is not None
                else None
            ),
            image_preprocessing_end_prompt=(
                generated_storyboard.end_frame.prompt
                if generated_storyboard is not None
                else None
            ),
            image_width=staged_image.width,
            image_height=staged_image.height,
            remote_image_url=remote_image_url,
            remote_end_image_url=remote_end_image_url,
        )
        request_store.save(record)

        if wait_for_result:
            record = await run_in_threadpool(
                video_service.wait_for_completion,
                record,
                timeout_seconds=wait_timeout_seconds or app_settings.wait_timeout_seconds,
                download_result=download_result,
            )
            request_store.save(record)
            if record.status == "completed":
                response.status_code = status.HTTP_200_OK
                return _video_job_response(request, record)

        return _video_job_response(request, record)

    @app.get("/api/v1/videos/{request_id}", response_model=VideoJobResponse)
    async def get_video_status(
        request: Request,
        request_id: str,
        download_result: bool = True,
    ) -> VideoJobResponse:
        record = request_store.load(request_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Request not found.",
            )

        record = await run_in_threadpool(
            video_service.refresh_request,
            record,
            download_result=download_result,
        )
        request_store.save(record)
        return _video_job_response(request, record)

    @app.get("/api/v1/videos/{request_id}/file")
    async def get_video_file(request_id: str) -> FileResponse:
        record = request_store.load(request_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Request not found.",
            )
        if record.local_video_path is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Video file is not available yet. Poll the status endpoint first.",
            )
        video_path = Path(record.local_video_path)
        if not video_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Downloaded video file is missing.",
            )
        return FileResponse(video_path, media_type="video/mp4", filename=video_path.name)

    @app.delete("/api/v1/videos/{request_id}", response_model=VideoJobResponse)
    async def cancel_video_request(
        request: Request,
        request_id: str,
    ) -> VideoJobResponse:
        record = request_store.load(request_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Request not found.",
            )
        if record.status in {"completed", "failed", "cancelled"}:
            return _video_job_response(request, record)

        try:
            await run_in_threadpool(
                video_service.cancel_request,
                request_id,
                record.model_id,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to cancel the fal request: {exc}",
            ) from exc

        record.status = "cancelled"
        request_store.save(record)
        return _video_job_response(request, record)

    return app


def _local_video_url(request: Request, record: VideoRequestRecord) -> str | None:
    if record.local_video_path is None:
        return None
    return str(
        request.url_for(
            "generated_videos",
            path=Path(record.local_video_path).name,
        )
    )


def _video_job_response(
    request: Request,
    record: VideoRequestRecord,
) -> VideoJobResponse:
    return VideoJobResponse.from_record(
        record,
        local_video_url=_local_video_url(request, record),
        source_image_url=_request_asset_url(request, record.source_image_path),
        preprocessed_image_url=_request_asset_url(
            request,
            record.preprocessed_image_path,
        ),
        end_frame_image_url=_request_asset_url(
            request,
            record.end_frame_image_path,
        ),
    )


def _request_asset_url(request: Request, asset_path: str | None) -> str | None:
    if asset_path is None:
        return None
    path = Path(asset_path)
    if not path.exists():
        return None
    asset_route = f"{path.parent.name}/{path.name}"
    return str(request.url_for("request_assets", path=asset_route))


def _build_camera_only_storyboard(
    *,
    source_image_path: Path,
    output_dir: Path,
    duration_seconds: int,
) -> GeneratedStoryboard:
    output_dir.mkdir(parents=True, exist_ok=True)
    end_frame_path = output_dir / "motion_end.png"
    GeminiImageService.create_deterministic_camera_end_frame(
        source_image_path,
        end_frame_path,
        duration_seconds=duration_seconds,
    )
    return GeneratedStoryboard(
        start_frame=GeneratedImage(
            path=source_image_path,
            mime_type="image/png",
            prompt=(
                "Original uploaded image used as the anchored first frame for "
                "a camera-only room-showcase video."
            ),
            model="uploaded-image-anchor",
            role="start_frame",
        ),
        end_frame=GeneratedImage(
            path=end_frame_path,
            mime_type="image/png",
            prompt=(
                "Deterministic camera-only last frame derived from the uploaded "
                "image to preserve the exact room and object layout."
            ),
            model="deterministic-camera-end-frame",
            role="end_frame",
        ),
    )


app = create_app()
