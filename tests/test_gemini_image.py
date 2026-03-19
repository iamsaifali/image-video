from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.services.gemini_image import (
    GeneratedImage,
    GeminiImageService,
)


def _write_gradient_image(path: Path, color: tuple[int, int, int]) -> Path:
    image = Image.new("RGB", (64, 64))
    red, green, blue = color
    for y_coord in range(64):
        for x_coord in range(64):
            image.putpixel(
                (x_coord, y_coord),
                (
                    min(red + x_coord, 255),
                    min(green + y_coord, 255),
                    min(blue + (x_coord // 2), 255),
                ),
            )
    image.save(path, format="PNG")
    return path


class StubGeminiImageService(GeminiImageService):
    def __init__(
        self,
        outputs: list[tuple[str, tuple[int, int, int]]],
    ) -> None:
        super().__init__(api_key="key", model="gemini-3.1-flash-image-preview")
        self._outputs = outputs
        self.prompts: list[str] = []
        self.reference_image_counts: list[int] = []

    def _generate_image(  # type: ignore[override]
        self,
        *,
        prompt: str,
        reference_image_paths: list[Path],
        output_path: Path,
        role: str,
    ) -> GeneratedImage:
        self.prompts.append(prompt)
        self.reference_image_counts.append(len(reference_image_paths))
        if not self._outputs:
            raise AssertionError("No more stub outputs configured.")
        suffix, color = self._outputs.pop(0)
        final_path = output_path.with_name(f"{output_path.stem}_{suffix}.png")
        _write_gradient_image(final_path, color)
        return GeneratedImage(
            path=final_path,
            mime_type="image/png",
            prompt=prompt,
            model=self.model,
            role=role,
        )


def test_generate_storyboard_generates_gemini_start_and_end_frames(
    tmp_path: Path,
) -> None:
    source_image = _write_gradient_image(tmp_path / "source.png", (20, 20, 20))
    service = StubGeminiImageService(
        outputs=[
            ("start", (30, 30, 30)),
            ("end", (40, 40, 40)),
        ]
    )

    storyboard = service.generate_storyboard(
        source_image_path=source_image,
        output_dir=tmp_path,
        generation_mode="cinematic_walkthrough",
    )

    assert storyboard.start_frame.path.name == "gemini_start_start.png"
    assert storyboard.end_frame.path.name == "gemini_end_end.png"
    assert (
        storyboard.start_frame.path.read_bytes()
        != storyboard.end_frame.path.read_bytes()
    )
    assert len(service.prompts) == 2
    assert "5-second room-design showcase video" in service.prompts[0]
    assert "5-second room-design showcase video" in service.prompts[1]
    assert service.prompts[0] != service.prompts[1]
    assert service.reference_image_counts == [1, 2]
    assert "opposite-side opening shot" in service.prompts[0]
    assert "destination composition for this end frame" in service.prompts[1]
    assert "lower-edge corner behind the nearest bottom-edge object cluster" in service.prompts[0]
    assert "opposite diagonal" in service.prompts[1]


def test_generate_storyboard_uses_10_second_showcase_guidance(
    tmp_path: Path,
) -> None:
    source_image = _write_gradient_image(tmp_path / "source.png", (20, 20, 20))
    service = StubGeminiImageService(
        outputs=[
            ("start", (30, 30, 30)),
            ("end", (40, 40, 40)),
        ]
    )

    storyboard = service.generate_storyboard(
        source_image_path=source_image,
        output_dir=tmp_path,
        generation_mode="cinematic_walkthrough",
        duration_seconds=10,
    )

    assert "10-second room-design showcase video" in service.prompts[0]
    assert "destination composition for this end frame" in service.prompts[1]
    assert "lower-edge corner behind the nearest bottom-edge object cluster" in service.prompts[0]
    assert "former far-side objects come forward" in service.prompts[1]
    assert len(service.prompts) == 2
    assert storyboard.end_frame.path.name == "gemini_end_end.png"
    assert storyboard.end_frame.model == service.model


def test_generate_storyboard_uses_reverse_angle_prompts(
    tmp_path: Path,
) -> None:
    source_image = _write_gradient_image(tmp_path / "source.png", (20, 20, 20))
    service = StubGeminiImageService(
        outputs=[
            ("start", (30, 30, 30)),
            ("end", (40, 40, 40)),
        ]
    )

    service.generate_storyboard(
        source_image_path=source_image,
        output_dir=tmp_path,
        generation_mode="cinematic_walkthrough",
        duration_seconds=5,
    )

    assert "opposite side\n  of the same room" in service.prompts[0]
    assert "destination composition for this end frame" in service.prompts[1]
    assert "lower-edge corner behind the nearest bottom-edge object cluster" in service.prompts[0]
    assert "former far-side object now closer to the camera" in service.prompts[1]
    assert service.reference_image_counts == [1, 2]


def test_generate_storyboard_uses_horizontal_veo_guidance(
    tmp_path: Path,
) -> None:
    source_image = _write_gradient_image(tmp_path / "source.png", (20, 20, 20))
    service = StubGeminiImageService(
        outputs=[
            ("start", (30, 30, 30)),
            ("end", (40, 40, 40)),
        ]
    )

    service.generate_storyboard(
        source_image_path=source_image,
        output_dir=tmp_path,
        generation_mode="cinematic_walkthrough",
        duration_seconds=6,
        video_model="veo_3_1",
    )

    assert "6-second Veo 3.1 room-design showcase video" in service.prompts[0]
    assert "level floor-plane room-reveal move" in service.prompts[0]
    assert "lower-edge corner behind the nearest bottom-edge object cluster" in service.prompts[0]
    assert "opposite diagonal" in service.prompts[1]
    assert "No vertical lift, dip, bobbing, crane move, zoom pulse, or tilt." in service.prompts[1]
