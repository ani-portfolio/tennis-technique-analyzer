"""Tests for src/clip_metadata.py: camera side and handedness detection."""

import math
import numpy as np
import pytest

from src.clip_metadata import (
    ClipMetadata,
    detect_camera_side,
    detect_clip_metadata,
    detect_handedness,
    _CAMERA_SIDE_MIN_FRAMES,
    _LEFT_WRIST,
    _RIGHT_WRIST,
)
from src.pose_extraction import FramePose, Landmark


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lm(lm_id: int, x: float, y: float, visibility: float = 1.0) -> Landmark:
    return Landmark(id=lm_id, name=f"lm_{lm_id}", x=x, y=y, z=0.0, visibility=visibility)


def _frame(frame_idx: int, landmarks: list[Landmark]) -> FramePose:
    return FramePose(frame_idx=frame_idx, timestamp_ms=frame_idx * 33, landmarks=landmarks)


_NOSE = 0
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP = 23
_RIGHT_HIP = 24


def _make_camera_left_frames(n: int = 50) -> list[FramePose]:
    """Nose consistently to the right of shoulder midpoint (diff ≈ +0.05)."""
    frames = []
    for i in range(n):
        frames.append(_frame(i, [
            _lm(_NOSE, 0.55, 0.1),
            _lm(_LEFT_SHOULDER, 0.45, 0.3),
            _lm(_RIGHT_SHOULDER, 0.55, 0.3),
            _lm(_LEFT_HIP, 0.45, 0.6),
            _lm(_RIGHT_HIP, 0.55, 0.6),
        ]))
    return frames


def _make_camera_right_frames(n: int = 50) -> list[FramePose]:
    """Nose to the left of shoulder midpoint (diff ≈ -0.05)."""
    frames = []
    for i in range(n):
        frames.append(_frame(i, [
            _lm(_NOSE, 0.45, 0.1),
            _lm(_LEFT_SHOULDER, 0.45, 0.3),
            _lm(_RIGHT_SHOULDER, 0.55, 0.3),
            _lm(_LEFT_HIP, 0.45, 0.6),
            _lm(_RIGHT_HIP, 0.55, 0.6),
        ]))
    return frames


def _make_front_view_frames(n: int = 50) -> list[FramePose]:
    """Nose directly over shoulder midpoint (diff ≈ 0.001 — below threshold)."""
    frames = []
    for i in range(n):
        frames.append(_frame(i, [
            _lm(_NOSE, 0.5005, 0.1),
            _lm(_LEFT_SHOULDER, 0.45, 0.3),
            _lm(_RIGHT_SHOULDER, 0.55, 0.3),
            _lm(_LEFT_HIP, 0.45, 0.6),
            _lm(_RIGHT_HIP, 0.55, 0.6),
        ]))
    return frames


def _make_handedness_frames(
    n: int = 150,
    fps: float = 25.0,
    dominant: str = "right",
) -> list[FramePose]:
    """Sigmoid swing on the dominant wrist; stationary other wrist.

    Uses a large displacement (0.4 units) so the speed ratio between wrists
    is well above the 1.15 threshold after Gaussian smoothing.
    """
    frames = []
    # Sigmoid bump: dominant wrist moves 0.4 units, compressed to a fast swing
    t = np.linspace(-4, 4, n)
    dominant_x = 0.3 + 0.4 / (1 + np.exp(-t))  # sigmoid from 0.3 → 0.7
    other_x = np.full(n, 0.5)  # stationary

    for i in range(n):
        if dominant == "right":
            rw_x, lw_x = dominant_x[i], other_x[i]
        else:
            lw_x, rw_x = dominant_x[i], other_x[i]

        frames.append(_frame(i, [
            _lm(_LEFT_WRIST, lw_x, 0.5),
            _lm(_RIGHT_WRIST, rw_x, 0.5),
            _lm(_LEFT_HIP, 0.45, 0.7),
            _lm(_RIGHT_HIP, 0.55, 0.7),
        ]))
    return frames


# ---------------------------------------------------------------------------
# Camera side detection tests
# ---------------------------------------------------------------------------

def test_camera_side_left():
    frames = _make_camera_left_frames()
    side, conf, median = detect_camera_side(frames)
    assert side == "left"
    assert conf == "high"
    assert median > 0


def test_camera_side_right():
    frames = _make_camera_right_frames()
    side, conf, median = detect_camera_side(frames)
    assert side == "right"
    assert conf == "high"
    assert median < 0


def test_camera_side_front_view():
    frames = _make_front_view_frames()
    side, conf, median = detect_camera_side(frames)
    assert side == "unknown"
    assert conf == "low"


def test_camera_side_low_visibility():
    """All landmarks have low visibility — no qualifying frames."""
    frames = []
    for i in range(50):
        frames.append(_frame(i, [
            _lm(_NOSE, 0.55, 0.1, visibility=0.3),
            _lm(_LEFT_SHOULDER, 0.45, 0.3, visibility=0.3),
            _lm(_RIGHT_SHOULDER, 0.55, 0.3, visibility=0.3),
        ]))
    side, conf, _ = detect_camera_side(frames)
    assert side == "unknown"
    assert conf == "low"


def test_camera_side_insufficient_frames():
    """Fewer frames than the minimum — should return unknown."""
    frames = _make_camera_left_frames(n=_CAMERA_SIDE_MIN_FRAMES - 1)
    side, conf, _ = detect_camera_side(frames)
    assert side == "unknown"
    assert conf == "low"


def test_camera_side_mixed_iqr():
    """First half faces right, second half faces left — IQR crosses zero → low confidence."""
    left_frames = _make_camera_left_frames(n=25)
    right_frames = _make_camera_right_frames(n=25)
    # Reindex frames so frame_idx is contiguous
    mixed = left_frames + [
        _frame(25 + f.frame_idx, f.landmarks) for f in right_frames
    ]
    side, conf, _ = detect_camera_side(mixed)
    # The median could go either way; key constraint is low confidence
    assert conf == "low"


# ---------------------------------------------------------------------------
# Handedness detection tests
# ---------------------------------------------------------------------------

def test_detect_handedness_right():
    frames = _make_handedness_frames(dominant="right")
    hand, conf, ratio = detect_handedness(frames, fps=25.0)
    assert hand == "right"
    assert conf == "high"
    assert ratio >= 1.15


def test_detect_handedness_left():
    frames = _make_handedness_frames(dominant="left")
    hand, conf, ratio = detect_handedness(frames, fps=25.0)
    assert hand == "left"
    assert conf == "high"
    assert ratio <= 1 / 1.15


def test_detect_handedness_ambiguous():
    """Both wrists move identically — result should be low confidence."""
    frames = []
    n = 100
    t = np.linspace(-6, 6, n)
    x_traj = 0.5 + 0.15 / (1 + np.exp(-t))
    for i in range(n):
        frames.append(_frame(i, [
            _lm(_LEFT_WRIST, x_traj[i], 0.5),
            _lm(_RIGHT_WRIST, x_traj[i], 0.5),
            _lm(_LEFT_HIP, 0.45, 0.7),
            _lm(_RIGHT_HIP, 0.55, 0.7),
        ]))
    _, conf, _ = detect_handedness(frames, fps=25.0)
    assert conf == "low"


# ---------------------------------------------------------------------------
# ClipMetadata property tests
# ---------------------------------------------------------------------------

def test_clip_metadata_swing_wrist_id_right():
    meta = ClipMetadata(
        camera_side="left", camera_confidence="high", camera_nose_shoulder_median=0.05,
        handedness="right", handedness_confidence="high", handedness_speed_ratio=1.5,
    )
    assert meta.swing_wrist_id == _RIGHT_WRIST  # 16


def test_clip_metadata_swing_wrist_id_left():
    meta = ClipMetadata(
        camera_side="left", camera_confidence="high", camera_nose_shoulder_median=0.05,
        handedness="left", handedness_confidence="high", handedness_speed_ratio=0.5,
    )
    assert meta.swing_wrist_id == _LEFT_WRIST  # 15


def test_clip_metadata_swing_wrist_id_unknown():
    """Unknown handedness defaults to right wrist."""
    meta = ClipMetadata(
        camera_side="left", camera_confidence="low", camera_nose_shoulder_median=float("nan"),
        handedness="unknown", handedness_confidence="low", handedness_speed_ratio=1.0,
    )
    assert meta.swing_wrist_id == _RIGHT_WRIST


def test_clip_metadata_is_usable_known():
    meta = ClipMetadata(
        camera_side="left", camera_confidence="high", camera_nose_shoulder_median=0.05,
        handedness="right", handedness_confidence="high", handedness_speed_ratio=1.5,
    )
    assert meta.is_usable() is True


def test_clip_metadata_is_usable_unknown_camera():
    meta = ClipMetadata(
        camera_side="unknown", camera_confidence="low", camera_nose_shoulder_median=float("nan"),
        handedness="right", handedness_confidence="high", handedness_speed_ratio=1.5,
    )
    assert meta.is_usable() is False


# ---------------------------------------------------------------------------
# Integration: detect_clip_metadata
# ---------------------------------------------------------------------------

def test_detect_clip_metadata_integration():
    camera_frames = _make_camera_left_frames(n=50)
    hand_frames = _make_handedness_frames(n=50, dominant="right")

    # Build combined frames that have all needed landmarks
    combined = []
    for i in range(50):
        lms = camera_frames[i].landmarks + [
            lm for lm in hand_frames[i].landmarks
            if lm.id in (_LEFT_WRIST, _RIGHT_WRIST, _LEFT_HIP, _RIGHT_HIP)
            and lm.id not in {lm2.id for lm2 in camera_frames[i].landmarks}
        ]
        combined.append(_frame(i, lms))

    meta = detect_clip_metadata(combined, fps=25.0)
    assert meta.camera_side == "left"
    assert meta.handedness == "right"


# ---------------------------------------------------------------------------
# Integration with feature_engineering: canonical x-flip sign consistency
# ---------------------------------------------------------------------------

def test_wrist_lateral_sign_canonical():
    """Camera-right clip after x-flip produces same wrist_lateral sign as camera-left clip."""
    from src.feature_engineering import (
        _lm_map_canonical, _wrist_lateral, RIGHT_HANDED,
        LEFT_HIP, RIGHT_HIP, RIGHT_WRIST,
    )

    # Physical setup: wrist is in front of the body (positive x relative to hip center)
    # In a camera-left clip (player faces right), wrist_x > hip_center_x → positive lateral

    # Camera-left clip: wrist at 0.65, hips centered at 0.5
    frame_left = _frame(0, [
        _lm(LEFT_HIP, 0.45, 0.6),
        _lm(RIGHT_HIP, 0.55, 0.6),
        _lm(RIGHT_WRIST, 0.65, 0.5),  # wrist in front (right side)
    ])
    lm_left = _lm_map_canonical(frame_left, camera_side="left")
    lateral_left = _wrist_lateral(lm_left, RIGHT_HANDED, tlen=0.3)
    assert lateral_left > 0, "Camera-left: wrist in front should be positive lateral"

    # Camera-right clip: SAME physical situation, but mirrored in raw frame
    # Player faces left in raw frame → wrist appears at 0.35 (1 - 0.65), hip center at 0.5
    frame_right = _frame(0, [
        _lm(LEFT_HIP, 0.55, 0.6),   # mirrored from 0.45 → 0.55
        _lm(RIGHT_HIP, 0.45, 0.6),  # mirrored from 0.55 → 0.45
        _lm(RIGHT_WRIST, 0.35, 0.5),  # mirrored from 0.65 → 0.35
    ])
    lm_right = _lm_map_canonical(frame_right, camera_side="right")
    lateral_right = _wrist_lateral(lm_right, RIGHT_HANDED, tlen=0.3)
    # After x-flip, wrist should be at canonical 0.65 again → same sign
    assert lateral_right > 0, "Camera-right after x-flip: same physical position should give positive lateral"
    assert abs(lateral_left - lateral_right) < 1e-9, "Values should be equal after normalization"
