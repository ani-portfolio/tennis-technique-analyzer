"""Run Phase 1 pose extraction on all clips in data/pro/.

Skips clips whose JSON already exists (cache). Prints detection rate per clip
and flags any clip below the warning threshold.

Use --enrich to add camera_side/handedness metadata to existing cached JSONs
without re-running pose extraction (fast — reads frames, runs detection only).
"""

import argparse
import json
import math
import sys
from pathlib import Path

# Allow running as `python scripts/run_phase1.py` from the repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.clip_metadata import detect_clip_metadata
from src.keypoint_io import KEYPOINTS_DIR, export_parquet, load_clip_keypoints, save_clip_keypoints
from src.pose_extraction import detection_rate, extract_poses

VIDEO_DIR = Path("data/pro")
DETECTION_WARN_THRESHOLD = 0.90


def _print_metadata(clip_name: str, clip_meta) -> None:
    cam_flag = " *** LOW CONFIDENCE" if clip_meta.camera_confidence == "low" else ""
    hand_flag = " *** LOW CONFIDENCE" if clip_meta.handedness_confidence == "low" else ""
    print(f"         camera_side={clip_meta.camera_side}{cam_flag}")
    print(f"         handedness={clip_meta.handedness}{hand_flag}")
    if not clip_meta.is_usable():
        print(f"         WARNING: camera_side=unknown — canonical normalization will not apply")


def process_clip(video_path: Path) -> Path | None:
    clip_name = video_path.stem
    out_path = KEYPOINTS_DIR / f"{clip_name}.json"

    if out_path.exists():
        print(f"  [skip] {clip_name} — already extracted")
        return out_path

    print(f"  [run]  {clip_name} ...")
    try:
        frames, meta = extract_poses(video_path)
    except Exception as exc:
        print(f"  [error] {clip_name} — pose extraction failed: {exc}", file=sys.stderr)
        return None

    rate = detection_rate(frames)
    flag = " *** LOW DETECTION" if rate < DETECTION_WARN_THRESHOLD else ""
    print(f"         {len(frames)} frames | detection rate {rate:.1%}{flag}")

    clip_meta = detect_clip_metadata(frames, fps=meta["fps"])
    _print_metadata(clip_name, clip_meta)

    save_clip_keypoints(
        clip_name=clip_name,
        fps=meta["fps"],
        width=meta["width"],
        height=meta["height"],
        frames=frames,
        clip_meta=clip_meta,
    )
    return out_path


def enrich_clip(json_path: Path) -> None:
    """Add camera_side/handedness to an existing keypoint JSON without re-running MediaPipe."""
    clip_name = json_path.stem
    print(f"  [enrich] {clip_name} ...")

    meta, frames = load_clip_keypoints(json_path)
    clip_meta = detect_clip_metadata(frames, fps=meta["fps"])
    _print_metadata(clip_name, clip_meta)

    # Patch the raw JSON in-place — preserves the frames array byte-for-byte
    raw = json.loads(json_path.read_text())
    raw["camera_side"] = clip_meta.camera_side
    raw["camera_confidence"] = clip_meta.camera_confidence
    median = clip_meta.camera_nose_shoulder_median
    raw["camera_nose_shoulder_median"] = None if math.isnan(median) else median
    raw["handedness"] = clip_meta.handedness
    raw["handedness_confidence"] = clip_meta.handedness_confidence
    raw["handedness_speed_ratio"] = (
        clip_meta.handedness_speed_ratio
        if clip_meta.handedness_speed_ratio != float("inf")
        else None
    )
    json_path.write_text(json.dumps(raw, indent=None, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: pose extraction")
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Add camera_side/handedness to existing cached JSONs without re-running MediaPipe",
    )
    args = parser.parse_args()

    if args.enrich:
        cached = sorted(KEYPOINTS_DIR.glob("*.json"))
        if not cached:
            print(f"No cached JSONs found in {KEYPOINTS_DIR}. Run without --enrich first.")
            return
        print(f"Enriching {len(cached)} cached clip(s) with camera/handedness metadata\n")
        for json_path in cached:
            enrich_clip(json_path)
        print(f"\nRebuilding combined Parquet from {len(cached)} clip(s)...")
        parquet_path = export_parquet(cached)
        print(f"Parquet written: {parquet_path}")
        print("\nEnrich complete.")
        return

    clips = sorted(VIDEO_DIR.glob("*.mp4"))
    if not clips:
        print(f"No .mp4 files found in {VIDEO_DIR}. Download some clips first:")
        print("  python -m src.download <url> --out data/pro/<name>.mp4")
        return

    print(f"Found {len(clips)} clip(s) in {VIDEO_DIR}\n")
    saved: list[Path] = []

    for clip in clips:
        result = process_clip(clip)
        if result:
            saved.append(result)

    if saved:
        print(f"\nBuilding combined Parquet from {len(saved)} clip(s)...")
        parquet_path = export_parquet(saved)
        print(f"Parquet written: {parquet_path}")

    print("\nPhase 1 complete.")


if __name__ == "__main__":
    main()
