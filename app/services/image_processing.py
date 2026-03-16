from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError


ALLOWED_IMAGE_MEDIA_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
}


@dataclass(frozen=True)
class PreparedImage:
    source_path: Path
    normalized_path: Path
    width: int
    height: int

    def move_to(self, destination_dir: Path) -> "PreparedImage":
        destination_dir.mkdir(parents=True, exist_ok=True)
        moved_source = destination_dir / self.source_path.name
        moved_normalized = destination_dir / self.normalized_path.name
        self.source_path.replace(moved_source)
        if self.normalized_path != self.source_path:
            self.normalized_path.replace(moved_normalized)
        else:
            moved_normalized = moved_source
        return PreparedImage(
            source_path=moved_source,
            normalized_path=moved_normalized,
            width=self.width,
            height=self.height,
        )


async def prepare_uploaded_image(
    upload: UploadFile,
    *,
    uploads_dir: Path,
    staging_id: str,
    max_upload_bytes: int,
) -> PreparedImage:
    if not upload.filename:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Image filename is required.",
        )

    content = await upload.read()
    await upload.close()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded image is empty.",
        )

    if len(content) > max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds the {max_upload_bytes // (1024 * 1024)} MB limit.",
        )

    content_type = (upload.content_type or "").lower()
    if content_type and content_type not in ALLOWED_IMAGE_MEDIA_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image content type: {content_type}",
        )

    staging_dir = uploads_dir / staging_id
    staging_dir.mkdir(parents=True, exist_ok=True)
    source_suffix = Path(upload.filename).suffix.lower() or ".bin"
    source_path = staging_dir / f"original{source_suffix}"
    source_path.write_bytes(content)

    try:
        with Image.open(BytesIO(content)) as image:
            if getattr(image, "is_animated", False):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Animated images are not supported. Upload a single-frame image.",
                )
            transposed = ImageOps.exif_transpose(image)
            normalized = transposed.convert("RGBA") if "A" in transposed.getbands() else transposed.convert("RGB")
            width, height = normalized.size
            normalized_path = staging_dir / "normalized.png"
            normalized.save(normalized_path, format="PNG", optimize=True)
    except HTTPException:
        raise
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded file is not a valid image.",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The uploaded image could not be processed.",
        ) from exc

    return PreparedImage(
        source_path=source_path,
        normalized_path=normalized_path,
        width=width,
        height=height,
    )
