from __future__ import annotations

import base64
import math
import mimetypes
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image

from app.generation import GenerationMode


EXACT_START_FRAME_PROMPT = """Generate a highly realistic start frame
from the provided room reference image.

Goal:
- Preserve the exact room layout, walls, windows, doors,
  furniture identity, furniture count, and furniture positions.
- Keep all objects in the same locations and with the same orientation.
- Preserve materials, colors, lighting logic, and spatial proportions.
- Output must be photorealistic and stable enough to serve
  as the first frame of a short video.

If the reference is top-down or plan-like:
- Translate it into a believable interior camera view
  without changing the room layout.
- Do not redesign the room.
- Do not invent new architecture or furniture.

If the reference is already a perspective room image:
- Preserve the same viewpoint family and scene composition.

The result should feel like the exact same room, not a reinterpretation.
"""

EXACT_END_FRAME_PROMPT = """Generate a highly realistic end frame
for a short room video.

Reference order:
- [Image #1] is the original room reference and is the ground truth.
- [Image #2] is the already generated start frame.

Requirements:
- Keep the exact same room layout, windows, doors,
  furniture identity, furniture count, and furniture positions.
- Do not move, add, remove, rotate, resize,
  or replace any furniture or architecture.
- Match the same room identity as both references.
- Create only a subtle, physically plausible camera change
  from [Image #2], suitable for a 5-10 second video.
- Preserve realism, materials, and lighting continuity.

The result should look like the same room a moment later,
with only a gentle camera move.
"""

CINEMATIC_START_FRAME_PROMPT = """Generate a highly realistic
cinematic start frame from the provided room reference image.

Goal:
- Preserve the exact room layout, windows, doors,
  furniture identity, furniture count, and furniture positions.
- Convert the room into a believable photorealistic interior shot
  suitable as the opening frame of a cinematic room video.
- Keep the room faithful to the reference image
  as ground truth for spatial arrangement.

If the reference is top-down or plan-like:
- Infer a realistic human camera angle from inside or just entering the room.
- Keep furniture and architecture in the same relative positions.
- Do not redesign the room or introduce different objects.

Style:
- Photorealistic, premium interior photography.
- Stable composition, realistic optics, natural depth, and believable lighting.
"""

CINEMATIC_END_FRAME_PROMPT = """Generate a highly realistic
cinematic end frame for the same room.

Reference order:
- [Image #1] is the original room reference and is the ground truth for layout.
- [Image #2] is the generated cinematic start frame.

Requirements:
- Keep the exact same room identity, architecture, windows, doors,
  furniture count, furniture placement, and object scale.
- Do not move furniture or change room geometry.
- Preserve material, styling, decor, and lighting continuity.
- Create a subtle but meaningful continuation
  of the camera move from [Image #2].
- The shift should feel like a gentle dolly, pan, or arc
  inside the same room.

The result must be a believable later frame from the same continuous shot.
"""


class GeminiImageServiceError(RuntimeError):
    """Raised when Gemini image generation fails."""


@dataclass(frozen=True)
class GeneratedImage:
    path: Path
    mime_type: str
    prompt: str
    model: str
    role: str


@dataclass(frozen=True)
class GeneratedStoryboard:
    start_frame: GeneratedImage
    end_frame: GeneratedImage


class GeminiImageService:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float = 120.0,
        temperature: float = 0.4,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature

    @property
    def model(self) -> str:
        return self._model

    def generate_storyboard(
        self,
        *,
        source_image_path: Path,
        output_dir: Path,
        generation_mode: GenerationMode,
    ) -> GeneratedStoryboard:
        if not source_image_path.exists():
            raise GeminiImageServiceError(
                f"Source image does not exist: {source_image_path}"
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        start_prompt, _ = self._prompts_for_mode(generation_mode)
        start_frame = self._generate_image(
            prompt=start_prompt,
            reference_image_paths=[source_image_path],
            output_path=output_dir / "gemini_start.png",
            role="start_frame",
        )
        end_frame = self._generate_end_frame(
            start_frame=start_frame,
            output_dir=output_dir,
            generation_mode=generation_mode,
        )
        return GeneratedStoryboard(
            start_frame=start_frame,
            end_frame=end_frame,
        )

    def _generate_end_frame(
        self,
        *,
        start_frame: GeneratedImage,
        output_dir: Path,
        generation_mode: GenerationMode,
    ) -> GeneratedImage:
        (
            zoom_ratio,
            x_shift_ratio,
            y_shift_ratio,
            orbit_ratio,
            tilt_ratio,
        ) = self._motion_config_for_mode(generation_mode)
        output_path = output_dir / "motion_end.png"
        prompt = (
            "Deterministic end frame derived from the Gemini start frame using "
            "a camera-only crop and push-in transform."
        )
        self._create_motion_end_frame(
            start_frame.path,
            output_path,
            zoom_ratio=zoom_ratio,
            x_shift_ratio=x_shift_ratio,
            y_shift_ratio=y_shift_ratio,
            orbit_ratio=orbit_ratio,
            tilt_ratio=tilt_ratio,
        )
        return GeneratedImage(
            path=output_path,
            mime_type="image/png",
            prompt=prompt,
            model=f"{self._model}+deterministic-motion-frame",
            role="end_frame",
        )

    def _generate_image(
        self,
        *,
        prompt: str,
        reference_image_paths: list[Path],
        output_path: Path,
        role: str,
    ) -> GeneratedImage:
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": self._build_parts(prompt, reference_image_paths),
                }
            ],
            "generationConfig": {
                "temperature": self._temperature,
            },
        }
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent?key={self._api_key}"
        )

        try:
            with httpx.Client(timeout=self._timeout_seconds) as client:
                response = client.post(endpoint, json=payload)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise GeminiImageServiceError(
                f"Gemini request failed: {exc}"
            ) from exc

        try:
            response_payload = response.json()
        except ValueError as exc:
            raise GeminiImageServiceError(
                "Gemini returned a non-JSON response."
            ) from exc

        generated_data, generated_mime = self._extract_inline_image(
            response_payload
        )
        output_extension = mimetypes.guess_extension(generated_mime) or ".png"
        final_output_path = output_path.with_suffix(output_extension)
        final_output_path.write_bytes(generated_data)

        return GeneratedImage(
            path=final_output_path,
            mime_type=generated_mime,
            prompt=prompt,
            model=self._model,
            role=role,
        )

    @staticmethod
    def _prompts_for_mode(generation_mode: GenerationMode) -> tuple[str, str]:
        if generation_mode == "cinematic_walkthrough":
            return (
                CINEMATIC_START_FRAME_PROMPT,
                CINEMATIC_END_FRAME_PROMPT,
            )
        return (
            EXACT_START_FRAME_PROMPT,
            EXACT_END_FRAME_PROMPT,
        )

    @staticmethod
    def _build_parts(
        prompt: str,
        reference_image_paths: list[Path],
    ) -> list[dict[str, object]]:
        parts: list[dict[str, object]] = [{"text": prompt}]
        for image_path in reference_image_paths:
            mime_type = (
                mimetypes.guess_type(image_path.name)[0] or "image/png"
            )
            parts.append(
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(image_path.read_bytes()).decode(
                            "utf-8"
                        ),
                    }
                }
            )
        return parts

    @staticmethod
    def _extract_inline_image(payload: dict) -> tuple[bytes, str]:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise GeminiImageServiceError(
                "Gemini response did not include any candidates."
            )

        for candidate in candidates:
            content = candidate.get("content")
            if not isinstance(content, dict):
                continue
            parts = content.get("parts")
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict):
                    continue
                inline_data = (
                    part.get("inlineData") or part.get("inline_data")
                )
                if not isinstance(inline_data, dict):
                    continue
                data = inline_data.get("data")
                mime_type = (
                    inline_data.get("mimeType")
                    or inline_data.get("mime_type")
                )
                if (
                    isinstance(data, str)
                    and isinstance(mime_type, str)
                    and mime_type.startswith("image/")
                ):
                    try:
                        return base64.b64decode(data), mime_type
                    except ValueError as exc:
                        raise GeminiImageServiceError(
                            "Gemini returned invalid base64 image data."
                        ) from exc

        raise GeminiImageServiceError("Gemini did not return an image.")

    @staticmethod
    def _motion_config_for_mode(
        generation_mode: GenerationMode,
    ) -> tuple[float, float, float, float, float]:
        if generation_mode == "cinematic_walkthrough":
            return (1.18, 0.05, 0.02, 0.08, 0.03)
        return (1.1, 0.03, 0.012, 0.04, 0.015)

    @staticmethod
    def _create_motion_end_frame(
        source_image_path: Path,
        output_path: Path,
        *,
        zoom_ratio: float,
        x_shift_ratio: float,
        y_shift_ratio: float,
        orbit_ratio: float,
        tilt_ratio: float,
    ) -> None:
        with Image.open(source_image_path).convert("RGB") as source_image:
            width, height = source_image.size
            scaled_width = math.ceil(width * zoom_ratio)
            scaled_height = math.ceil(height * zoom_ratio)
            scaled_image = source_image.resize(
                (scaled_width, scaled_height),
                Image.Resampling.LANCZOS,
            )
            max_x = max(scaled_width - width, 0)
            max_y = max(scaled_height - height, 0)
            crop_x = min(int(max_x * x_shift_ratio), max_x)
            crop_y = min(int(max_y * y_shift_ratio), max_y)
            orbit_px = width * orbit_ratio
            tilt_px = height * tilt_ratio
            quad = (
                crop_x + orbit_px,
                crop_y + tilt_px,
                crop_x,
                crop_y + height - tilt_px * 0.45,
                crop_x + width - orbit_px * 0.25,
                crop_y + height,
                crop_x + width - orbit_px * 1.25,
                crop_y,
            )
            transformed = scaled_image.transform(
                (width, height),
                Image.Transform.QUAD,
                quad,
                resample=Image.Resampling.BICUBIC,
            )
            transformed.save(output_path, format="PNG", optimize=True)
