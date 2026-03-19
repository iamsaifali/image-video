from __future__ import annotations

import base64
import math
import mimetypes
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image

from app.generation import GenerationMode, VideoModel


EXACT_START_FRAME_PROMPT = """Generate a photorealistic start frame that is a
literal visual match to the provided reference image and can serve as the
opening frame of a room-design showcase video.

Ground truth rules:
- Treat the reference as a strict inventory and layout map.
- Reproduce every visible object or product exactly as shown:
  same count, identity, color, material, texture, finish,
  silhouette, proportions, orientation, and surface detail.
- Preserve the exact position, spacing, overlap, depth order,
  and scale of each visible object relative to the room
  and to the other objects.
- Preserve all architecture exactly: walls, flooring, ceiling,
  trims, built-ins, openings, windows, doors, frames,
  handles, glass, curtains, blinds, and reflections.
- Keep visible text, labels, logos, graphics, and patterns
  consistent with the reference whenever they exist.
- If a window, door, opening, or object is present in the reference,
  keep it present in the same place.
- If a window, door, opening, or object is absent in the reference,
  do not invent, reveal, clear, remove, or add it.
- Do not clean up clutter, simplify the scene, or hide objects.
- Do not change materials, colors, textures, patterns,
  styling, or scene composition.

View handling:
- If the reference is top-down or plan-like, translate it into
  a believable human-eye interior camera view while preserving the exact
  same object inventory and spatial arrangement.
- For top-down references, do not output another top-down, bird's-eye,
  orthographic, dollhouse, ceiling, or plan view.
- For top-down references, the output must be an interior perspective
  from inside the room, as if a person is standing in or just at the room
  and looking across it.
- For top-down references, choose a plausible standing eye-level
  viewpoint near one room edge or corner, keep the horizon level,
  and avoid any elevated, floating, surveillance, or ceiling-heavy angle.
- For top-down references, translate the plan into a step-by-step
  reverse-angle walkthrough:
  1. Identify the object or object cluster closest to the bottom edge
     of the layout.
  2. Make the start frame from a near corner behind or beside that
     bottom-edge object cluster so it becomes the near foreground anchor.
  3. Keep the far-wall objects and far corners visible across the room.
  4. Use a diagonal corner-to-corner interior view, not a centered straight-on shot.
- For top-down references, the start frame should feel like entering
  the room from the lower edge of the plan and looking diagonally
  toward the opposite wall.
- Keep every object attached to the same wall zone and floor position
  implied by the layout reference.
- If the reference is already perspective, use it as the destination
  or final-view anchor for the walkthrough, not as the start composition.
- For perspective references, make this start frame from the opposite side
  of the same room at the same standing eye height, looking back toward
  the hero wall or main furniture grouping shown in the reference.
- Preserve the same room proportions and object layout from this reverse angle.
- For reverse-angle surfaces that are not visible in the reference,
  infer them conservatively as plain continuations of the same room finishes.
  Do not add unsupported furniture, windows, doors, or decor.

Output:
- Photorealistic, stable, same room, same objects, same scene.
- The result must look like the reference image brought to life,
  not redesigned, cleaned up, or re-staged.
- Compose it as a clear opening frame that showcases the room design
  and principal visible objects without changing anything.
"""

EXACT_END_FRAME_PROMPT = """Generate a photorealistic end frame for the exact
same room and the exact same object set.

Reference order:
- [Image #1] is the original input image and is the absolute ground truth.
- [Image #2] is the Gemini-generated start frame of the same scene.

Ground truth rules:
- Keep every visible object or product from [Image #1]
  exactly the same in the new end frame:
  same identity, count, position, spacing, orientation,
  scale, color, material, texture, finish, silhouette,
  and surface detail.
- Preserve visible text, labels, logos, graphics,
  patterns, and small decor details whenever they exist.
- Preserve walls, flooring, ceiling, windows, doors,
  openings, frames, built-ins, and all architecture exactly.
- Do not move, add, remove, replace, rotate, resize,
  duplicate, hide, or reinterpret any object
  or architectural element.
- If a window, door, opening, or object is absent in [Image #1],
  keep it absent. Do not reveal or create one.
- Do not clear clutter, remove occlusions,
  or expose unseen architecture or products.

Camera motion only:
- Create only a very subtle, physically plausible continuation
  from [Image #2].
- The change should read as a tiny camera move, not a scene change.
- Keep composition very close to [Image #1] and [Image #2].
- No aggressive zoom, pan, orbit, parallax, reframing,
  or redesigned perspective.
- If [Image #1] came from a top-down layout, keep this as a realistic
  interior perspective continuation. Do not snap back to an overhead view.
- If [Image #1] came from a top-down layout, make this the second anchor
  on the same horizontal room-showcase path:
  a slight sideways step, pan, or arc at the same eye height.
- For top-down references, make the end frame the matching opposite-side
  anchor of the same room:
  move to the opposite corner or opposite side of the rug so the
  previously far-side object cluster becomes the nearer foreground anchor.
- For top-down references, the end frame should look back across the room
  from the opposite diagonal, with the original start-frame foreground
  object now receding into midground or background.
- If [Image #1] is already a perspective room photo, use [Image #1]
  as the destination composition for this end frame.
- For perspective references, make this frame arrive back at or very near
  the uploaded reference viewpoint, showing the same hero wall,
  furniture arrangement, framing logic, and lens feel as [Image #1].
- The move from [Image #2] to this frame should read as one continuous
  level floor-plane walkthrough from the opposite-side opening shot
  toward the reference-facing final shot.
- Keep the horizon level and the lens feel stable.
  No vertical rise, drop, bobbing, crane move, tilt up, or tilt down.

Output:
- Photorealistic, stable, temporally consistent.
- The end frame must look like the exact same scene a moment later,
  with only minimal camera motion.
- Use the camera change to showcase slightly more of the same grounded room
  and nearby objects, but never invent unsupported unseen areas.
"""

CINEMATIC_START_FRAME_PROMPT = """Generate a photorealistic cinematic start
frame from the provided room reference image without changing the scene.

Ground truth rules:
- Treat the input image as the absolute source of truth.
- Reproduce every visible object or product exactly as shown:
  same count, identity, placement, spacing, scale, orientation,
  color, material, texture, finish, shape, and surface detail.
- Preserve visible text, labels, logos, graphics,
  patterns, and decor details whenever they exist.
- Preserve the exact room layout and architecture:
  walls, flooring, ceiling, windows, doors, openings,
  built-ins, trims, frames, glass, curtains, blinds,
  fixtures, and reflections.
- If a window, door, opening, or object is present in the reference,
  keep it exactly where it is.
- If a window, door, opening, or object is absent in the reference,
  do not invent, reveal, clear, or add it.
- Do not clean up the room, remove clutter, simplify the scene,
  or replace products with generic alternatives.

View handling:
- If the reference is top-down or plan-like,
  treat it as a layout blueprint and convert it into a realistic
  interior perspective shot.
- For top-down references, do not output another top-down, bird's-eye,
  plan, orthographic, dollhouse, or ceiling view.
- The camera must feel like a person has entered the room
  and is viewing the designed space from inside.
- Preserve the same object-to-wall relationships and floor placement
  from the layout while converting to perspective.
- Favor a wide but natural interior lens and standing eye-level framing
  that showcases the whole designed room.
- Choose a plausible viewpoint near one room edge or corner,
  keep the horizon level, and keep camera pitch neutral.
- Do not use a floating, elevated, surveillance, or ceiling-looking angle.
- For top-down references, use this exact spatial translation pattern:
  1. Find the object or object cluster nearest the bottom edge
     of the plan view.
  2. Place the start camera near a lower corner, just behind or beside
     that bottom-edge object cluster, so it becomes the foreground anchor.
  3. Look diagonally across the rug toward the opposite wall and the
     far-side objects.
  4. Keep the far-side objects readable across the room, not hidden.
- The start frame should resemble a person entering from the lower edge
  of the plan and filming diagonally across the room.
- If the reference is already perspective, use it as the destination
  or final-view anchor for the walkthrough, not as the start composition.
- For perspective references, make this start frame from the opposite side
  of the same room at the same standing eye height, looking back toward
  the hero wall or primary furniture grouping shown in the reference.
- Preserve the same room proportions and object layout from this reverse angle.
- For reverse-angle surfaces that are not visible in the reference,
  infer them conservatively as plain continuations of the same room finishes.
  Do not add extra furniture, windows, doors, or decor that are not grounded.

Style:
- Photorealistic, premium interior photography.
- Cinematic realism without redesign, re-staging, or object drift.
- Stable composition, realistic optics, natural depth,
  and believable lighting continuity.
- Make it read as the opening frame of a premium room-design showcase.
"""

CINEMATIC_END_FRAME_PROMPT = """Generate a photorealistic cinematic end frame
for the exact same room and the exact same visible objects.

Reference order:
- [Image #1] is the original input image and is the absolute ground truth.
- [Image #2] is the Gemini-generated cinematic start frame.

Ground truth rules:
- Keep every visible object or product exactly the same:
  same identity, count, placement, spacing, orientation,
  scale, color, material, texture, finish, shape,
  and surface detail.
- Preserve visible text, labels, logos, graphics,
  patterns, and decor details whenever they exist.
- Keep the exact same architecture, windows, doors,
  openings, wall geometry, flooring, ceiling,
  trims, built-ins, fixtures, and reflections.
- Do not move, add, remove, replace, resize, rotate,
  duplicate, hide, clean up, or reinterpret anything.
- If an opening, window, door, or object is absent in [Image #1],
  keep it absent. Do not reveal or create one.

Camera motion only:
- Create only a subtle continuation from [Image #2]
  that still reads as the same shot.
- The motion should feel like a gentle camera move inside the same room,
  with composition kept very close to the references.
- No dramatic reframe, no aggressive parallax,
  no strong zoom, and no scene restaging.
- If the original input was top-down, keep this frame as the second
  realistic interior perspective anchor from the same room-showcase shot.
- If the original input was top-down, make this the later anchor of the
  same horizontal room-reveal move, as if the filmer stepped sideways
  or arced gently around the room while keeping the room unchanged.
- For top-down references, make this end frame from the opposite corner
  or opposite side of the room from the start frame.
- Let one of the previously far-side objects become the nearer foreground
  anchor in this end frame while the original start-frame foreground object
  recedes deeper into the room.
- Keep the rug and object spacing consistent so the room clearly reads
  as the same layout from the opposite diagonal.
- If the original input was already perspective, use [Image #1]
  as the destination composition for this end frame.
- For perspective references, make this frame arrive back at or very near
  the uploaded reference viewpoint, showing the same hero wall,
  furniture arrangement, framing logic, and lens feel as [Image #1].
- The move from [Image #2] to this frame should read as one continuous
  level floor-plane walkthrough from the opposite-side opening shot
  toward the reference-facing final shot.
- Keep eye height, horizon, and lens family stable.
- No vertical lift, dip, bob, crane move, tilt, or snap back to overhead.
- The end frame should feel like the camera moved slightly through
  the room, not like the room or objects changed.

Output:
- Photorealistic, cinematic, stable, and temporally consistent.
- The result must be a believable later frame
  from the same continuous shot of the unchanged room.
- Use the camera move to showcase more of the grounded room design
  and visible object groupings without inventing unsupported unseen areas.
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
        duration_seconds: int = 5,
        video_model: VideoModel = "kling_o1",
    ) -> GeneratedStoryboard:
        if not source_image_path.exists():
            raise GeminiImageServiceError(
                f"Source image does not exist: {source_image_path}"
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        start_prompt, end_prompt = self._prompts_for_mode(
            generation_mode,
            duration_seconds=duration_seconds,
            video_model=video_model,
        )
        start_frame = self._generate_image(
            prompt=start_prompt,
            reference_image_paths=[source_image_path],
            output_path=output_dir / "gemini_start.png",
            role="start_frame",
        )
        end_frame = self._generate_end_frame(
            source_image_path=source_image_path,
            start_frame=start_frame,
            end_prompt=end_prompt,
            output_dir=output_dir,
            generation_mode=generation_mode,
            duration_seconds=duration_seconds,
        )
        return GeneratedStoryboard(
            start_frame=start_frame,
            end_frame=end_frame,
        )

    def _generate_end_frame(
        self,
        *,
        source_image_path: Path,
        start_frame: GeneratedImage,
        end_prompt: str,
        output_dir: Path,
        generation_mode: GenerationMode,
        duration_seconds: int,
    ) -> GeneratedImage:
        _ = generation_mode
        _ = duration_seconds
        return self._generate_image(
            prompt=end_prompt,
            reference_image_paths=[source_image_path, start_frame.path],
            output_path=output_dir / "gemini_end.png",
            role="end_frame",
        )

    def _generate_deterministic_end_frame(
        self,
        *,
        start_frame: GeneratedImage,
        output_dir: Path,
        duration_seconds: int,
    ) -> GeneratedImage:
        output_path = output_dir / "motion_end.png"
        self.create_deterministic_camera_end_frame(
            start_frame.path,
            output_path,
            duration_seconds=duration_seconds,
        )
        prompt = (
            "Deterministic camera-only end frame derived from the Gemini start frame. "
            "Preserve the exact same visible room, objects, openings, colors, materials, "
            "and layout while creating only a subtle horizontal eye-level showcase "
            "camera move."
        )
        return GeneratedImage(
            path=output_path,
            mime_type="image/png",
            prompt=prompt,
            model=f"{self._model}+deterministic-camera-end-frame",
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
    def _prompts_for_mode(
        generation_mode: GenerationMode,
        *,
        duration_seconds: int = 5,
        video_model: VideoModel = "kling_o1",
    ) -> tuple[str, str]:
        _ = generation_mode
        start_prompt = CINEMATIC_START_FRAME_PROMPT
        end_prompt = CINEMATIC_END_FRAME_PROMPT
        return (
            f"{start_prompt}\n\n"
            f"{GeminiImageService._duration_storyboard_guidance(duration_seconds, role='start', video_model=video_model)}",
            f"{end_prompt}\n\n"
            f"{GeminiImageService._duration_storyboard_guidance(duration_seconds, role='end', video_model=video_model)}",
        )

    @staticmethod
    def _duration_storyboard_guidance(
        duration_seconds: int,
        *,
        role: str,
        video_model: VideoModel,
    ) -> str:
        if video_model == "veo_3_1":
            if duration_seconds == 8:
                if role == "start":
                    return (
                        "Storyboard target for an 8-second Veo 3.1 room-design showcase video:\n"
                        "- Make this a wide, stable eye-level interior opening frame from a plausible room-edge viewpoint.\n"
                        "- Keep standing eye height constant, the horizon level, and camera pitch neutral.\n"
                        "- Compose the room so the second anchor can be reached by one smooth level floor-plane pan, arc, sideways step, or slow dolly.\n"
                        "- If the source is top-down, start from the lower-edge corner behind the nearest bottom-edge object cluster and look diagonally across the room.\n"
                        "- Do not imply any crane move, vertical reveal, or overhead angle."
                    )
                return (
                    "Storyboard target for an 8-second Veo 3.1 room-design showcase video:\n"
                        "- Make this end frame the natural result of one smooth level floor-plane orbit, arc, pan, or dolly through the same room.\n"
                        "- Keep eye height, horizon, and lens feel constant. No vertical rise, drop, bobbing, crane move, zoom pulse, or tilt.\n"
                        "- If the source is top-down, land at the opposite diagonal so a previously far-side object cluster now anchors the nearer foreground.\n"
                        "- The motion path must stay on the floor plane and never become an up-and-down move."
                )
            if duration_seconds == 6:
                if role == "start":
                    return (
                        "Storyboard target for a 6-second Veo 3.1 room-design showcase video:\n"
                        "- Make this a stable eye-level interior opening frame from a plausible room-edge viewpoint.\n"
                        "- Keep camera height fixed, horizon level, and pitch neutral.\n"
                        "- If the source is top-down, start from the lower-edge corner behind the nearest bottom-edge object cluster.\n"
                        "- Set up a clean level floor-plane room-reveal move with no implied vertical drift."
                    )
                return (
                    "Storyboard target for a 6-second Veo 3.1 room-design showcase video:\n"
                        "- Make this end frame the result of a gentle level floor-plane pan, arc, side-step, or dolly through the same room.\n"
                        "- Keep eye height fixed. No vertical lift, dip, bobbing, crane move, zoom pulse, or tilt.\n"
                        "- If the source is top-down, land on the opposite diagonal with a former far-side object now nearest the camera.\n"
                        "- The move must feel like a person turning or stepping sideways while filming the room."
                )
            if role == "start":
                return (
                    "Storyboard target for a 4-second Veo 3.1 room-design showcase video:\n"
                        "- Make this a concise eye-level interior opening frame with a stable horizon and no elevated angle.\n"
                        "- If the source is top-down, begin from the lower-edge corner behind the nearest bottom-edge object cluster.\n"
                        "- Leave room for a short level floor-plane showcase move only."
                )
            return (
                "Storyboard target for a 4-second Veo 3.1 room-design showcase video:\n"
                        "- Make this end frame the result of a short level floor-plane camera move only.\n"
                        "- If the source is top-down, finish from the opposite diagonal corner of the room.\n"
                        "- No vertical movement, no bobbing, no crane move, and no tilt."
            )
        if duration_seconds == 10:
            if role == "start":
                return (
                    "Storyboard target for a 10-second room-design showcase video:\n"
                    "- Make this a wide, stable establishing frame that supports a slower reveal.\n"
                    "- Prioritize clarity of the visible room envelope, design finishes, and key object groupings.\n"
                    "- If the source is top-down, this must already be a believable interior perspective shot.\n"
                    "- If the source is top-down, begin from the lower-edge corner behind the nearest bottom-edge object cluster and look diagonally across the room.\n"
                    "- If the source is already perspective, this can be the reverse-angle opening shot before returning toward the uploaded view.\n"
                    "- Keep the frame stable at human eye height so a later level floor-plane room reveal is natural."
                )
            return (
                "Storyboard target for a 10-second room-design showcase video:\n"
                "- Make this end frame a broader but still accurate continuation that showcases more of the same visible room.\n"
                "- Aim for a panoramic room-showcase feel, but do not force a literal 360-degree reveal if unseen areas are not grounded in the references.\n"
                "- Do not invent unseen walls, windows, doors, openings, or products to simulate wider coverage.\n"
                "- If the source is top-down, finish from the opposite diagonal so the former far-side objects come forward while the original foreground anchor recedes.\n"
                "- Favor a level floor-plane pan, arc, side-step, or slow dolly at the same eye height, never a return to overhead or any up-and-down drift."
            )
        if role == "start":
            return (
                "Storyboard target for a 5-second room-design showcase video:\n"
                "- Make this a clear, stable opening frame that immediately presents the hero area and main visible objects.\n"
                "- If the source is top-down, convert it into a realistic room-interior perspective immediately.\n"
                "- If the source is top-down, start from the lower-edge corner behind the nearest bottom-edge object cluster and look diagonally across the room.\n"
                "- If the source is already perspective, make this the opposite-side opening shot before the camera returns toward the uploaded view.\n"
                "- Keep the composition at human eye height with a stable horizon so a level floor-plane continuation is possible."
            )
        return (
            "Storyboard target for a 5-second room-design showcase video:\n"
            "- Make this end frame a concise but readable continuation that reveals slightly more of the same grounded room.\n"
            "- Keep the move efficient and showroom-like, without jumping to unsupported unseen areas.\n"
            "- If the source is top-down, finish from the opposite diagonal with a former far-side object now closer to the camera.\n"
            "- Keep it as the second interior-camera anchor, reached through a subtle level floor-plane move at the same eye height, not an overhead reinterpretation."
        )

    @staticmethod
    def _motion_config_for_exact_duration(
        duration_seconds: int,
    ) -> tuple[float, float, float, float, float]:
        if duration_seconds == 10:
            return (1.1, 0.04, 0.0, 0.045, 0.0)
        if duration_seconds == 8:
            return (1.08, 0.03, 0.0, 0.036, 0.0)
        if duration_seconds == 6:
            return (1.06, 0.024, 0.0, 0.03, 0.0)
        return (1.045, 0.018, 0.0, 0.022, 0.0)

    @staticmethod
    def create_deterministic_camera_end_frame(
        source_image_path: Path,
        output_path: Path,
        *,
        duration_seconds: int,
    ) -> None:
        zoom_ratio, x_shift_ratio, y_shift_ratio, orbit_ratio, tilt_ratio = (
            GeminiImageService._motion_config_for_exact_duration(
                duration_seconds
            )
        )
        GeminiImageService._create_motion_end_frame(
            source_image_path,
            output_path,
            zoom_ratio=zoom_ratio,
            x_shift_ratio=x_shift_ratio,
            y_shift_ratio=y_shift_ratio,
            orbit_ratio=orbit_ratio,
            tilt_ratio=tilt_ratio,
        )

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
                crop_y + height - tilt_px * 0.35,
                crop_x + width - orbit_px * 0.18,
                crop_y + height,
                crop_x + width - orbit_px * 0.85,
                crop_y,
            )
            transformed = scaled_image.transform(
                (width, height),
                Image.Transform.QUAD,
                quad,
                resample=Image.Resampling.BICUBIC,
            )
            transformed.save(output_path, format="PNG", optimize=True)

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
