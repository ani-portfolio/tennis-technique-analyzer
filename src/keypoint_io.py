"""Save and load per-clip keypoint data (JSON + Parquet)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src.pose_extraction import FramePose, Landmark

if TYPE_CHECKING:
    from src.clip_metadata import ClipMetadata

KEYPOINTS_DIR = Path("artifacts/keypoints")


def save_clip_keypoints(
    clip_name: str,
    fps: float,
    width: int,
    height: int,
    frames: list[FramePose],
    clip_meta: ClipMetadata | None = None,
    out_dir: Path = KEYPOINTS_DIR,
) -> Path:
    """Write per-frame keypoints for one clip to a JSON file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{clip_name}.json"

    payload: dict = {
        "clip": clip_name,
        "fps": fps,
        "width": width,
        "height": height,
    }

    if clip_meta is not None:
        payload["camera_side"] = clip_meta.camera_side
        payload["camera_confidence"] = clip_meta.camera_confidence
        median = clip_meta.camera_nose_shoulder_median
        payload["camera_nose_shoulder_median"] = None if math.isnan(median) else median
        payload["handedness"] = clip_meta.handedness
        payload["handedness_confidence"] = clip_meta.handedness_confidence
        payload["handedness_speed_ratio"] = (
            clip_meta.handedness_speed_ratio
            if clip_meta.handedness_speed_ratio != float("inf")
            else None
        )

    payload["frames"] = [
        {
            "frame_idx": f.frame_idx,
            "timestamp_ms": f.timestamp_ms,
            "landmarks": [
                {
                    "id": lm.id,
                    "name": lm.name,
                    "x": round(lm.x, 6),
                    "y": round(lm.y, 6),
                    "z": round(lm.z, 6),
                    "visibility": round(lm.visibility, 4),
                }
                for lm in f.landmarks
            ],
        }
        for f in frames
    ]

    out_path.write_text(json.dumps(payload, indent=None, separators=(",", ":")))
    return out_path


def load_clip_keypoints(path: Path) -> tuple[dict, list[FramePose]]:
    """Load a clip JSON and return (meta, frames).

    New metadata fields (camera_side, handedness, etc.) fall back to
    "unknown"/"low" for JSONs written before this change was introduced.
    """
    data = json.loads(path.read_text())
    meta = {k: data[k] for k in ("clip", "fps", "width", "height")}
    meta["camera_side"] = data.get("camera_side", "unknown")
    meta["camera_confidence"] = data.get("camera_confidence", "low")
    meta["camera_nose_shoulder_median"] = data.get("camera_nose_shoulder_median")
    meta["handedness"] = data.get("handedness", "unknown")
    meta["handedness_confidence"] = data.get("handedness_confidence", "low")
    meta["handedness_speed_ratio"] = data.get("handedness_speed_ratio")
    frames = [
        FramePose(
            frame_idx=f["frame_idx"],
            timestamp_ms=f["timestamp_ms"],
            landmarks=[
                Landmark(
                    id=lm["id"],
                    name=lm["name"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                )
                for lm in f["landmarks"]
            ],
        )
        for f in data["frames"]
    ]
    return meta, frames


def export_parquet(clip_jsons: list[Path], out_dir: Path = KEYPOINTS_DIR) -> Path:
    """Combine all clip JSONs into a single Parquet file (one row per frame-landmark)."""
    rows = []
    for path in clip_jsons:
        meta, frames = load_clip_keypoints(path)
        for frame in frames:
            for lm in frame.landmarks:
                rows.append({
                    "clip": meta["clip"],
                    "camera_side": meta["camera_side"],
                    "handedness": meta["handedness"],
                    "fps": meta["fps"],
                    "width": meta["width"],
                    "height": meta["height"],
                    "frame_idx": frame.frame_idx,
                    "timestamp_ms": frame.timestamp_ms,
                    "landmark_id": lm.id,
                    "landmark_name": lm.name,
                    "x": lm.x,
                    "y": lm.y,
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

    df = pd.DataFrame(rows)
    out_path = out_dir / "all_clips.parquet"
    df.to_parquet(out_path, index=False)
    return out_path
