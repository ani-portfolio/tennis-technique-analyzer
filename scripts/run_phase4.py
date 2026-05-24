"""Compute per-shot features for one clip or all clips and write features.parquet."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_engineering import COLUMN_ORDER, FEATURES_DIR, extract_clip_features
from src.keypoint_io import KEYPOINTS_DIR, load_clip_keypoints
from src.shot_segmentation import KEYFRAMES_DIR, load_shot_keyframes

OUT_PATH = FEATURES_DIR / "features.parquet"


def process_clip(clip_name: str) -> list[dict] | None:
    kp_path = KEYPOINTS_DIR / f"{clip_name}.json"
    kf_path = KEYFRAMES_DIR / f"{clip_name}_keyframes.json"

    if not kp_path.exists():
        print(f"  [skip] {clip_name} — no keypoint JSON", file=sys.stderr)
        return None
    if not kf_path.exists():
        print(f"  [skip] {clip_name} — no keyframe JSON (run Phase 3 first)", file=sys.stderr)
        return None

    meta, frames = load_clip_keypoints(kp_path)
    shots = load_shot_keyframes(kf_path)
    fps = meta["fps"]
    camera_side = meta["camera_side"]
    handedness = meta["handedness"]

    if camera_side == "unknown":
        print(
            f"  [warn] {clip_name} — camera_side=unknown: canonical orientation cannot be"
            f" determined (front/back view?). Features will be in raw frame orientation;"
            f" exclude this clip from pro distribution analysis.",
            file=sys.stderr,
        )

    rows = extract_clip_features(clip_name, shots, frames, fps, camera_side=camera_side, handedness=handedness)
    print(f"  {clip_name}: {len(rows)} shot(s)")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: feature engineering.")
    parser.add_argument("--clip", help="Single clip stem, e.g. forehand_01_clip_01")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if features.parquet already exists",
    )
    args = parser.parse_args()

    if args.clip:
        rows = process_clip(args.clip) or []
    else:
        if OUT_PATH.exists() and not args.force:
            print(f"Output already exists: {OUT_PATH}. Use --force to re-run.")
            return

        jsons = sorted(KEYPOINTS_DIR.glob("*.json"))
        if not jsons:
            print("No keypoint JSONs found. Run Phase 1 first.")
            return

        print(f"Found {len(jsons)} clip(s)\n")
        all_rows: list[dict] = []
        skipped = 0
        for j in jsons:
            result = process_clip(j.stem)
            if result is not None:
                all_rows.extend(result)
            else:
                skipped += 1
        if skipped:
            print(f"\n  {skipped}/{len(jsons)} clip(s) skipped — run Phase 3 first or check keypoint JSONs.")
        rows = all_rows

    if not rows:
        print("No features computed.")
        return

    df = pd.DataFrame(rows)[list(COLUMN_ORDER)]
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)

    print(f"\nWrote {len(df)} rows × {len(df.columns)} columns → {OUT_PATH}")

    # QC: flag features with > 10% NaN
    feature_cols = [c for c in COLUMN_ORDER if c not in (
        "clip", "camera_side", "handedness", "shot_idx", "contact_frame",
        "preparation_frame", "followthrough_frame", "near_boundary",
    )]
    nan_rates = df[feature_cols].isna().mean()
    high_nan = nan_rates[nan_rates > 0.10]
    if not high_nan.empty:
        print("\nFeatures with >10% NaN (expected — see feature_engineering.py docstring):")
        for col, rate in high_nan.items():
            print(f"  {col}: {rate:.1%}")

    print("\nPhase 4 complete.")


if __name__ == "__main__":
    main()
