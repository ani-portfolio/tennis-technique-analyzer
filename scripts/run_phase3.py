"""Detect shots and key frames for one clip or all clips."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.keypoint_io import KEYPOINTS_DIR, load_clip_keypoints
from src.shot_segmentation import find_shots, save_shot_keyframes
from src.visualization import render_video

VIDEO_DIR = Path("data/pro")
VIZ_DIR = Path("artifacts/viz")


def process(clip_name: str, render: bool = False) -> int:
    json_path = KEYPOINTS_DIR / f"{clip_name}.json"
    if not json_path.exists():
        print(f"  [skip] {clip_name} — no keypoint JSON", file=sys.stderr)
        return 0

    meta, frames = load_clip_keypoints(json_path)
    fps = meta["fps"]
    handedness = meta["handedness"]

    shots = find_shots(frames, fps, handedness=handedness)
    out_path = save_shot_keyframes(clip_name, shots)

    boundary_count = sum(1 for s in shots if s.near_boundary)
    print(f"  {clip_name}: {len(shots)} shot(s) detected", end="")
    if boundary_count:
        print(f"  ({boundary_count} near boundary)", end="")
    print()

    for s in shots:
        print(
            f"    shot {s.shot_idx:2d}  prep={str(s.preparation_frame):>6s}"
            f"  contact={s.contact_frame:5d}"
            f"  followthrough={str(s.followthrough_frame):>6s}"
            f"  speed={s.contact_speed:.4f}"
        )

    if render:
        video_path = VIDEO_DIR / f"{clip_name}.mp4"
        if not video_path.exists():
            print(f"  [skip render] source video not found: {video_path}", file=sys.stderr)
        else:
            key_frames: dict[int, str] = {}
            for s in shots:
                if s.preparation_frame is not None:
                    key_frames[s.preparation_frame] = "preparation"
                key_frames[s.contact_frame] = "contact"
                if s.followthrough_frame is not None:
                    key_frames[s.followthrough_frame] = "follow-through"

            render_out = VIZ_DIR / f"{clip_name}_keyframes.mp4"
            print(f"  rendering annotated video → {render_out} ...")
            render_video(video_path, json_path, render_out, key_frames=key_frames)
            size_mb = render_out.stat().st_size / 1_000_000
            print(f"  saved {render_out}  ({size_mb:.1f} MB)")

    return len(shots)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: shot segmentation and key frames.")
    parser.add_argument("--clip", help="Single clip stem, e.g. forehand_01_clip_01")
    parser.add_argument("--render", action="store_true", help="Also render annotated overlay video")
    args = parser.parse_args()

    if args.clip:
        process(args.clip, render=args.render)
    else:
        jsons = sorted(KEYPOINTS_DIR.glob("*.json"))
        if not jsons:
            print("No keypoint JSONs found. Run Phase 1 first.")
            return
        print(f"Found {len(jsons)} clip(s)\n")
        total_shots = 0
        for j in jsons:
            total_shots += process(j.stem, render=args.render)
        print(f"\nTotal shots detected: {total_shots}")

    print("\nPhase 3 complete.")


if __name__ == "__main__":
    main()
