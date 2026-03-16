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

    def _generate_image(  # type: ignore[override]
        self,
        *,
        prompt: str,
        reference_image_paths: list[Path],
        output_path: Path,
        role: str,
    ) -> GeneratedImage:
        _ = reference_image_paths
        self.prompts.append(prompt)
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


def test_generate_storyboard_creates_different_motion_end_frame(
    tmp_path: Path,
) -> None:
    source_image = _write_gradient_image(tmp_path / "source.png", (20, 20, 20))
    service = StubGeminiImageService(
        outputs=[
            ("start", (30, 30, 30)),
        ]
    )

    storyboard = service.generate_storyboard(
        source_image_path=source_image,
        output_dir=tmp_path,
        generation_mode="cinematic_walkthrough",
    )

    assert storyboard.start_frame.path.name == "gemini_start_start.png"
    assert storyboard.end_frame.path.name == "motion_end.png"
    assert (
        storyboard.start_frame.path.read_bytes()
        != storyboard.end_frame.path.read_bytes()
    )
    assert len(service.prompts) == 1
