"""Tests for Phase 4 feature engineering."""

import math

import pytest

from src.feature_engineering import (
    ANCHOR_FEATURE_NAMES,
    COLUMN_ORDER,
    LEFT_HANDED,
    RIGHT_HANDED,
    SwingLandmarks,
    _angle_deg,
    _elbow_angle,
    _extract_shot_features,
    _lm_map,
    _lm_map_canonical,
    _torso_lean,
    _torso_len,
    _wrist_height,
)
from src.pose_extraction import FramePose, Landmark
from src.shot_segmentation import Shot


def _lm(lm_id: int, x: float, y: float, visibility: float = 1.0) -> Landmark:
    return Landmark(id=lm_id, name="", x=x, y=y, z=0.0, visibility=visibility)


def _frame(frame_idx: int, landmarks: list[Landmark]) -> FramePose:
    return FramePose(frame_idx=frame_idx, timestamp_ms=frame_idx * 40.0, landmarks=landmarks)


def _base_landmarks() -> list[Landmark]:
    """Symmetric, well-separated landmarks at known positions for easy assertions."""
    return [
        _lm(11, 0.48, 0.30),  # left_shoulder
        _lm(12, 0.52, 0.30),  # right_shoulder  → shoulder_center = (0.50, 0.30)
        _lm(13, 0.42, 0.45),  # left_elbow
        _lm(14, 0.58, 0.45),  # right_elbow
        _lm(15, 0.38, 0.55),  # left_wrist
        _lm(16, 0.62, 0.55),  # right_wrist
        _lm(23, 0.48, 0.60),  # left_hip
        _lm(24, 0.52, 0.60),  # right_hip       → hip_center    = (0.50, 0.60)
        _lm(25, 0.47, 0.78),  # left_knee
        _lm(26, 0.53, 0.78),  # right_knee
        _lm(27, 0.38, 0.95),  # left_ankle
        _lm(28, 0.62, 0.95),  # right_ankle
    ]


def _make_clip(n: int = 100) -> list[FramePose]:
    lms = _base_landmarks()
    return [_frame(i, lms) for i in range(n)]


def _make_shot(contact: int = 50, prep: int = 30, ft: int = 70) -> Shot:
    return Shot(
        shot_idx=0,
        contact_frame=contact,
        preparation_frame=prep,
        followthrough_frame=ft,
        contact_speed=0.4,
        near_boundary=False,
    )


# ---------------------------------------------------------------------------
# _angle_deg
# ---------------------------------------------------------------------------

def test_angle_deg_right_angle():
    result = _angle_deg((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
    assert abs(result - 90.0) < 1e-6


def test_angle_deg_straight():
    result = _angle_deg((0.0, 0.0), (1.0, 0.0), (2.0, 0.0))
    assert abs(result - 180.0) < 1e-6


def test_angle_deg_sixty():
    # Equilateral triangle: a=(2,0), b=(0,0), c=(1, sqrt(3)) → 60° at b
    result = _angle_deg((2.0, 0.0), (0.0, 0.0), (1.0, math.sqrt(3)))
    assert abs(result - 60.0) < 1e-4


def test_angle_deg_degenerate_returns_nan():
    result = _angle_deg((1.0, 0.0), (1.0, 0.0), (2.0, 0.0))  # a == b
    assert math.isnan(result)


# ---------------------------------------------------------------------------
# _torso_len and _wrist_height normalization
# ---------------------------------------------------------------------------

def test_torso_len_known_positions():
    # hip_center=(0.5, 0.6), shoulder_center=(0.5, 0.3) → torso_len=0.3
    lms = [
        _lm(11, 0.5, 0.3), _lm(12, 0.5, 0.3),  # shoulders
        _lm(23, 0.5, 0.6), _lm(24, 0.5, 0.6),  # hips
    ]
    lm = _lm_map(_frame(0, lms))
    tlen = _torso_len(lm)
    assert abs(tlen - 0.3) < 1e-9


def test_wrist_height_normalization():
    # torso_len=0.3, wrist_y=0.1, hip_cy=0.6 → wrist_height = (0.6-0.1)/0.3 = 5/3
    lms = [
        _lm(11, 0.5, 0.3), _lm(12, 0.5, 0.3),
        _lm(23, 0.5, 0.6), _lm(24, 0.5, 0.6),
        _lm(16, 0.5, 0.1),  # right_wrist above hip
    ]
    lm = _lm_map(_frame(0, lms))
    tlen = _torso_len(lm)
    wh = _wrist_height(lm, RIGHT_HANDED, tlen)
    assert abs(wh - (0.6 - 0.1) / 0.3) < 1e-9


# ---------------------------------------------------------------------------
# NaN on low visibility
# ---------------------------------------------------------------------------

def test_nan_on_low_visibility_elbow():
    lms_good = [
        _lm(12, 0.5, 0.3, visibility=1.0),
        _lm(14, 0.5, 0.5, visibility=1.0),
        _lm(16, 0.7, 0.5, visibility=1.0),
    ]
    lm = _lm_map(_frame(0, lms_good))
    assert not math.isnan(_elbow_angle(lm, RIGHT_HANDED))

    lms_bad_elbow = [
        _lm(12, 0.5, 0.3, visibility=1.0),
        _lm(14, 0.5, 0.5, visibility=0.4),  # below threshold
        _lm(16, 0.7, 0.5, visibility=1.0),
    ]
    lm = _lm_map(_frame(0, lms_bad_elbow))
    assert math.isnan(_elbow_angle(lm, RIGHT_HANDED))

    lms_bad_wrist = [
        _lm(12, 0.5, 0.3, visibility=1.0),
        _lm(14, 0.5, 0.5, visibility=1.0),
        _lm(16, 0.7, 0.5, visibility=0.3),  # below threshold
    ]
    lm = _lm_map(_frame(0, lms_bad_wrist))
    assert math.isnan(_elbow_angle(lm, RIGHT_HANDED))


# ---------------------------------------------------------------------------
# _extract_shot_features structure and values
# ---------------------------------------------------------------------------

def test_extract_shot_features_structure():
    frames = _make_clip()
    frames_by_idx = {f.frame_idx: f for f in frames}
    shot = _make_shot()

    result = _extract_shot_features(shot, frames_by_idx, fps=25.0, camera_side="left", handedness="right")

    expected_keys = {
        "torso_len", "contact_speed", "prep_to_contact_s", "contact_to_ft_s",
        *(f"prep_{f}" for f in ANCHOR_FEATURE_NAMES),
        *(f"contact_{f}" for f in ANCHOR_FEATURE_NAMES),
        *(f"ft_{f}" for f in ANCHOR_FEATURE_NAMES),
    }
    assert set(result.keys()) == expected_keys

    for k, v in result.items():
        assert isinstance(v, float), f"{k}={v!r} is not float"

    assert not math.isnan(result["torso_len"])
    assert not math.isnan(result["contact_elbow_angle"])
    assert abs(result["prep_to_contact_s"] - (50 - 30) / 25.0) < 1e-9
    assert abs(result["contact_to_ft_s"] - (70 - 50) / 25.0) < 1e-9


def test_extract_shot_features_none_prep():
    frames = _make_clip()
    frames_by_idx = {f.frame_idx: f for f in frames}
    shot = Shot(
        shot_idx=0,
        contact_frame=50,
        preparation_frame=None,
        followthrough_frame=70,
        contact_speed=0.4,
        near_boundary=True,
    )

    result = _extract_shot_features(shot, frames_by_idx, fps=25.0, camera_side="left", handedness="right")

    assert math.isnan(result["prep_to_contact_s"])
    for feat in ANCHOR_FEATURE_NAMES:
        assert math.isnan(result[f"prep_{feat}"]), f"prep_{feat} should be NaN"

    # ft and contact should still be valid
    assert not math.isnan(result["contact_elbow_angle"])
    assert not math.isnan(result["ft_elbow_angle"])


# ---------------------------------------------------------------------------
# Parquet round-trip
# ---------------------------------------------------------------------------

def test_save_load_parquet(tmp_path):
    import pandas as pd

    _STR_COLS = {"clip", "camera_side", "handedness"}
    _BOOL_COLS = {"near_boundary"}
    _INT_COLS = {"shot_idx", "contact_frame", "preparation_frame", "followthrough_frame"}

    rows = []
    for i in range(3):
        row: dict = {}
        for col in COLUMN_ORDER:
            if col in _STR_COLS:
                row[col] = "test_value"
            elif col in _BOOL_COLS:
                row[col] = False
            elif col in _INT_COLS:
                row[col] = i * 100
            else:
                row[col] = float(i)
        row["clip"] = "test_clip"
        row["camera_side"] = "left"
        row["handedness"] = "right"
        rows.append(row)

    df = pd.DataFrame(rows)[list(COLUMN_ORDER)]
    out = tmp_path / "features.parquet"
    df.to_parquet(out, index=False)

    loaded = pd.read_parquet(out)
    assert len(loaded) == 3
    assert set(loaded.columns) == set(COLUMN_ORDER)
    assert list(loaded["clip"]) == ["test_clip", "test_clip", "test_clip"]
    assert list(loaded["camera_side"]) == ["left", "left", "left"]
    assert list(loaded["handedness"]) == ["right", "right", "right"]


def test_column_order_includes_metadata():
    assert "camera_side" in COLUMN_ORDER
    assert "handedness" in COLUMN_ORDER
    # Should appear right after "clip"
    col_list = list(COLUMN_ORDER)
    assert col_list.index("camera_side") == col_list.index("clip") + 1
    assert col_list.index("handedness") == col_list.index("clip") + 2


# ---------------------------------------------------------------------------
# camera_side="right" x-flip sign tests  (#10)
# ---------------------------------------------------------------------------

def test_wrist_lateral_camera_right_flips_sign():
    """camera_side='right' x-flip reverses the sign of wrist_lateral."""
    # right_wrist (16) at x=0.62, hip_cx=0.50 → wrist_lateral > 0 for camera_left
    frames = _make_clip()
    frames_by_idx = {f.frame_idx: f for f in frames}
    shot = _make_shot()

    left = _extract_shot_features(shot, frames_by_idx, fps=25.0, camera_side="left", handedness="right")
    right = _extract_shot_features(shot, frames_by_idx, fps=25.0, camera_side="right", handedness="right")

    assert left["contact_wrist_lateral"] > 0
    assert right["contact_wrist_lateral"] < 0
    # Symmetric hip center stays at 0.50 after flip → magnitudes equal, signs opposite
    assert abs(left["contact_wrist_lateral"] + right["contact_wrist_lateral"]) < 1e-9


def test_torso_lean_camera_right_flips_sign():
    """camera_side='right' x-flip reverses the sign of torso_lean."""
    # Shoulders shifted rightward of hips: shoulder_cx=0.52, hip_cx=0.50 → dx=0.02 > 0
    lms = [
        _lm(11, 0.50, 0.30), _lm(12, 0.54, 0.30),  # shoulder_cx = 0.52
        _lm(23, 0.48, 0.60), _lm(24, 0.52, 0.60),  # hip_cx = 0.50
    ]
    frame = _frame(0, lms)

    lm_left = _lm_map_canonical(frame, "left")
    lm_right = _lm_map_canonical(frame, "right")

    lean_left = _torso_lean(lm_left)
    lean_right = _torso_lean(lm_right)

    assert lean_left > 0
    assert lean_right < 0
    assert abs(lean_left + lean_right) < 1e-9


# ---------------------------------------------------------------------------
# handedness="left" uses left-arm landmarks  (#11)
# ---------------------------------------------------------------------------

def test_extract_shot_features_left_handed():
    """handedness='left' uses left-arm landmarks; invisible right arm → right-handed gives NaN."""
    lms = [
        _lm(11, 0.48, 0.30),                       # left_shoulder
        _lm(12, 0.52, 0.30),                       # right_shoulder (visible for torso_len)
        _lm(13, 0.38, 0.45),                       # left_elbow
        _lm(14, 0.62, 0.45, visibility=0.0),       # right_elbow — invisible
        _lm(15, 0.30, 0.55),                       # left_wrist
        _lm(16, 0.70, 0.55, visibility=0.0),       # right_wrist — invisible
        _lm(23, 0.48, 0.60),                       # left_hip
        _lm(24, 0.52, 0.60),                       # right_hip
    ]
    frames = [_frame(i, lms) for i in range(100)]
    frames_by_idx = {f.frame_idx: f for f in frames}
    shot = _make_shot()

    left_handed = _extract_shot_features(shot, frames_by_idx, fps=25.0, camera_side="left", handedness="left")
    right_handed = _extract_shot_features(shot, frames_by_idx, fps=25.0, camera_side="left", handedness="right")

    # left-handed uses left_shoulder→left_elbow→left_wrist — all visible
    assert not math.isnan(left_handed["contact_elbow_angle"])
    # right-handed expects right_elbow and right_wrist — both invisible
    assert math.isnan(right_handed["contact_elbow_angle"])
