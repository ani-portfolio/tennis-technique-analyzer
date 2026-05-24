"""Tests for Phase 3 shot segmentation."""

import math
from pathlib import Path

import pytest

from src.pose_extraction import FramePose, Landmark
from src.shot_segmentation import Shot, find_shots, load_shot_keyframes, save_shot_keyframes

# Landmark IDs used by shot_segmentation
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24


def _lm(lm_id: int, x: float, y: float) -> Landmark:
    return Landmark(id=lm_id, name="", x=x, y=y, z=0.0, visibility=1.0)


def _make_frames(n: int, swing_frame: int, fps: float = 25.0) -> list[FramePose]:
    """Synthetic clip: right wrist follows a sigmoid centered at swing_frame.

    The sigmoid produces a single velocity peak at swing_frame. Hips are
    stationary, so body-relative wrist speed equals raw wrist speed.
    """
    frames = []
    for i in range(n):
        t = (i - swing_frame) / 5.0
        wrist_x = 0.3 + 0.5 / (1 + math.exp(-t))
        frames.append(
            FramePose(
                frame_idx=i,
                timestamp_ms=i * 1000 / fps,
                landmarks=[
                    _lm(RIGHT_WRIST, wrist_x, 0.5),
                    _lm(LEFT_HIP, 0.5, 0.7),
                    _lm(RIGHT_HIP, 0.5, 0.7),
                ],
            )
        )
    return frames


def test_find_shots_single_swing():
    """A single sigmoid wrist swing yields exactly one shot with correct ordering."""
    fps = 25.0
    n = 150
    swing_frame = 75
    shots = find_shots(_make_frames(n, swing_frame, fps), fps)

    assert len(shots) == 1
    shot = shots[0]
    assert abs(shot.contact_frame - swing_frame) <= 5, (
        f"Contact frame {shot.contact_frame} too far from expected {swing_frame}"
    )
    assert shot.preparation_frame is not None
    assert shot.followthrough_frame is not None
    assert shot.preparation_frame < shot.contact_frame
    assert shot.followthrough_frame > shot.contact_frame
    assert not shot.near_boundary


def test_find_shots_no_swing():
    """Stationary wrist produces no shots (speed everywhere is ~0)."""
    fps = 25.0
    frames = [
        FramePose(
            frame_idx=i,
            timestamp_ms=i * 40.0,
            landmarks=[
                _lm(RIGHT_WRIST, 0.5, 0.5),
                _lm(LEFT_HIP, 0.5, 0.7),
                _lm(RIGHT_HIP, 0.5, 0.7),
            ],
        )
        for i in range(100)
    ]
    shots = find_shots(frames, fps)
    assert shots == []


def test_find_shots_left_handed():
    """Left-handed swing on LEFT_WRIST is detected with handedness='left' but not 'right'."""
    fps = 25.0
    n = 150
    swing_frame = 75

    # Build frames where LEFT_WRIST (not right) follows the sigmoid
    frames = []
    for i in range(n):
        t = (i - swing_frame) / 5.0
        wrist_x = 0.3 + 0.5 / (1 + math.exp(-t))
        frames.append(
            FramePose(
                frame_idx=i,
                timestamp_ms=i * 1000 / fps,
                landmarks=[
                    _lm(LEFT_WRIST, wrist_x, 0.5),   # dominant wrist moves
                    _lm(RIGHT_WRIST, 0.5, 0.5),        # non-dominant wrist stationary
                    _lm(LEFT_HIP, 0.5, 0.7),
                    _lm(RIGHT_HIP, 0.5, 0.7),
                ],
            )
        )

    shots_left = find_shots(frames, fps, handedness="left")
    shots_right = find_shots(frames, fps, handedness="right")

    assert len(shots_left) == 1, "Left-handed detection should find the shot"
    assert len(shots_right) == 0, "Right-handed detection should miss the left-wrist swing"


def test_save_load_roundtrip(tmp_path: Path):
    """Shot data survives a JSON write→read cycle without loss."""
    original = [
        Shot(
            shot_idx=0,
            contact_frame=50,
            preparation_frame=30,
            followthrough_frame=65,
            contact_speed=1.5,
            near_boundary=False,
        )
    ]
    out = save_shot_keyframes("test_clip", original, out_dir=tmp_path)
    loaded = load_shot_keyframes(out)

    assert len(loaded) == 1
    s = loaded[0]
    assert s.shot_idx == 0
    assert s.contact_frame == 50
    assert s.preparation_frame == 30
    assert s.followthrough_frame == 65
    assert abs(s.contact_speed - 1.5) < 1e-9
    assert s.near_boundary is False
