from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.schemas import VideoRequestRecord


class RequestStore:
    def __init__(self, requests_dir: Path) -> None:
        self._requests_dir = requests_dir
        self._requests_dir.mkdir(parents=True, exist_ok=True)

    def _record_path(self, request_id: str) -> Path:
        return self._requests_dir / f"{request_id}.json"

    def save(self, record: VideoRequestRecord) -> None:
        record.touch()
        destination = self._record_path(record.request_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{record.request_id}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(record.model_dump(mode="json"), handle, indent=2)
            temp_path = Path(handle.name)
        temp_path.replace(destination)

    def load(self, request_id: str) -> VideoRequestRecord | None:
        path = self._record_path(request_id)
        if not path.exists():
            return None
        return VideoRequestRecord.model_validate_json(path.read_text(encoding="utf-8"))
