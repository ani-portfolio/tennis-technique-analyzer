"""Render pose overlays for one clip or all clips."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualization import render_video

KEYPOINTS_DIR = Path("artifacts/keypoints")
VIDEO_DIR = Path("data/pro")
VIZ_DIR = Path("artifacts/viz")


def process(clip_name: str) -> None:
    json_path = KEYPOINTS_DIR / f"{clip_name}.json"
    video_path = VIDEO_DIR / f"{clip_name}.mp4"
    out_path = VIZ_DIR / f"{clip_name}_overlay.mp4"

    if not json_path.exists():
        print(f"  [skip] {clip_name} — no keypoint JSON found", file=sys.stderr)
        return
    if not video_path.exists():
        print(f"  [skip] {clip_name} — no source video found", file=sys.stderr)
        return
    if out_path.exists():
        print(f"  [skip] {clip_name} — overlay already exists")
        return

    print(f"  [run]  {clip_name} ...")
    render_video(video_path, json_path, out_path)
    size_mb = out_path.stat().st_size / 1_000_000
    print(f"         saved {out_path}  ({size_mb:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render pose overlays.")
    parser.add_argument("--clip", help="Single clip stem, e.g. forehand_01_clip_01")
    args = parser.parse_args()

    if args.clip:
        process(args.clip)
    else:
        jsons = sorted(KEYPOINTS_DIR.glob("*.json"))
        if not jsons:
            print("No keypoint JSONs found. Run Phase 1 first.")
            return
        print(f"Found {len(jsons)} clip(s)\n")
        for j in jsons:
            process(j.stem)

    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
