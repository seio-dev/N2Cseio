"""Colab-safe checkpointing: SHA-256 content hashing, atomic writes, and manifest tracking."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image


def compute_panel_hash(panel_payload: dict[str, Any], anchor_paths: list[Path]) -> str:
    """Compute a deterministic 16-char SHA-256 fingerprint for a panel render job.

    Any change to prompt, negative prompt, seed, dimensions, backend/model,
    or referenced character anchor image bytes will invalidate the hash.
    """
    digest = hashlib.sha256()
    canonical = json.dumps(panel_payload, sort_keys=True, ensure_ascii=False)
    digest.update(canonical.encode("utf-8"))

    for path in sorted(anchor_paths, key=lambda p: p.as_posix()):
        if not path.exists():
            raise FileNotFoundError(f"Reference image not found for hashing: {path}")
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())

    return digest.hexdigest()[:16]


def atomic_save_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def atomic_save_image(path: Path, image: Image.Image) -> None:
    """Write PNG image atomically with explicit fsync for Google Drive FUSE safety."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.png")
    with open(tmp_path, "wb") as handle:
        image.save(handle, format="PNG")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


class CheckpointManager:
    """Idempotent manifest manager supporting resume and single-panel error isolation."""

    def __init__(self, manifest_path: Path, project_id: str | None = None) -> None:
        self.manifest_path = manifest_path
        if manifest_path.exists():
            self.state: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.state.setdefault("version", 1)
            self.state.setdefault("panels", {})
        else:
            self.state = {
                "version": 1,
                "project_id": project_id,
                "panels": {},
            }
        if project_id and not self.state.get("project_id"):
            self.state["project_id"] = project_id

    def should_skip(self, panel_id: str, expected_hash: str, output_path: Path) -> bool:
        """Return True iff the panel finished with matching hash and a non-empty PNG exists."""
        record = self.state["panels"].get(panel_id)
        return (
            record is not None
            and record.get("status") == "done"
            and record.get("hash") == expected_hash
            and output_path.exists()
            and output_path.stat().st_size > 0
        )

    def mark_done(self, panel_id: str, content_hash: str, output_path: Path) -> None:
        self.state["panels"][panel_id] = {
            "status": "done",
            "hash": content_hash,
            "file": output_path.name,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_save_json(self.manifest_path, self.state)

    def mark_failed(self, panel_id: str, error_msg: str) -> None:
        prev = self.state["panels"].get(panel_id, {})
        self.state["panels"][panel_id] = {
            "status": "failed",
            "retries": int(prev.get("retries", 0)) + 1,
            "error": error_msg[:300],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_save_json(self.manifest_path, self.state)

    def failed_panel_ids(self) -> list[str]:
        return [
            pid
            for pid, rec in self.state["panels"].items()
            if rec.get("status") == "failed"
        ]

    def summary(self) -> dict[str, int]:
        done = sum(1 for rec in self.state["panels"].values() if rec.get("status") == "done")
        failed = sum(1 for rec in self.state["panels"].values() if rec.get("status") == "failed")
        return {"done": done, "failed": failed, "total_tracked": len(self.state["panels"])}
