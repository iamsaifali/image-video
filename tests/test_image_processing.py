from io import BytesIO
from pathlib import Path

import pytest
from fastapi import UploadFile
from PIL import Image
from starlette.datastructures import Headers

from app.services.image_processing import prepare_uploaded_image


@pytest.mark.anyio
async def test_prepare_uploaded_image_creates_normalized_png(tmp_path: Path) -> None:
    buffer = BytesIO()
    Image.new("RGB", (32, 24), color=(255, 255, 255)).save(buffer, format="JPEG")
    buffer.seek(0)

    upload = UploadFile(
        filename="room.jpg",
        file=BytesIO(buffer.getvalue()),
        headers=Headers({"content-type": "image/jpeg"}),
    )

    prepared = await prepare_uploaded_image(
        upload,
        uploads_dir=tmp_path,
        staging_id="stage-1",
        max_upload_bytes=1024 * 1024,
    )

    assert prepared.width == 32
    assert prepared.height == 24
    assert prepared.source_path.exists()
    assert prepared.normalized_path.exists()
    assert prepared.normalized_path.suffix == ".png"
