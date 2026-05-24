"""Detect per-clip metadata from pose streams: camera side and player handedness.

Camera side: which side of the player the camera is on (left or right).
Handedness: which hand the player holds the racquet with.

Both are detected heuristically from the pose data and stored in the keypoint
JSON header so all downstream phases (3, 4, 6, 9) work from a consistent
canonical orientation.

Canonical orientation: player faces RIGHT in the frame, dominant arm is the
swing arm. Features computed in this orientation are sign-consistent across
all clips regardless of which side the camera was on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.pose_extraction import FramePose

# Detection thresholds (validated on 16-clip dataset)
_CAMERA_SIDE_THRESHOLD = 0.03       # |median(nose_x - shoulder_mid_x)| must exceed this
_HANDEDNESS_SPEED_RATIO = 1.15      # 95th-pct speed ratio must exceed this for high confidence
_CAMERA_SIDE_MIN_FRAMES = 10        # minimum usable frames required for detection
_MIN_VISIBILITY = 0.5

# MediaPipe landmark IDs used here
_NOSE = 0
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_WRIST = 15
_RIGHT_WRIST = 16
_LEFT_HIP = 23
_RIGHT_HIP = 24


@dataclass
class ClipMetadata:
    camera_side: Literal["left", "right", "unknown"]
    camera_confidence: Literal["high", "low"]
    camera_nose_shoulder_median: float
    handedness: Literal["right", "left", "unknown"]
    handedness_confidence: Literal["high", "low"]
    handedness_speed_ratio: float

    @property
    def swing_wrist_id(self) -> int:
        return _LEFT_WRIST if self.handedness == "left" else _RIGHT_WRIST

    def is_usable(self) -> bool:
        """False when camera side is unknown — canonical orientation cannot be determined."""
        return self.camera_side != "unknown"


def detect_camera_side(
    frames: list[FramePose],
) -> tuple[Literal["left", "right", "unknown"], Literal["high", "low"], float]:
    """Detect which side of the player the camera is on.

    Returns (camera_side, confidence, nose_shoulder_median).

    Physical basis: in a side-view clip, the nose protrudes in the direction
    the player faces. A positive median(nose_x - shoulder_mid_x) means the
    nose is to the right of the shoulder midpoint → player faces right → camera
    is on the LEFT of the player. Negative → camera on the RIGHT.

    Confidence is "low" when the IQR straddles zero (temporally inconsistent
    facing direction, e.g. player turns around mid-clip).
    """
    diffs: list[float] = []

    for frame in frames:
        lm_by_id = {lm.id: lm for lm in frame.landmarks}
        nose = lm_by_id.get(_NOSE)
        ls = lm_by_id.get(_LEFT_SHOULDER)
        rs = lm_by_id.get(_RIGHT_SHOULDER)
        if nose is None or ls is None or rs is None:
            continue
        if nose.visibility < _MIN_VISIBILITY or ls.visibility < _MIN_VISIBILITY or rs.visibility < _MIN_VISIBILITY:
            continue
        shoulder_mid_x = (ls.x + rs.x) / 2
        diffs.append(nose.x - shoulder_mid_x)

    if len(diffs) < _CAMERA_SIDE_MIN_FRAMES:
        return "unknown", "low", float("nan")

    arr = np.array(diffs)
    median = float(np.median(arr))
    p25 = float(np.percentile(arr, 25))
    p75 = float(np.percentile(arr, 75))

    if abs(median) < _CAMERA_SIDE_THRESHOLD:
        return "unknown", "low", median

    camera_side: Literal["left", "right"] = "left" if median > 0 else "right"
    iqr_consistent = (p25 > 0 and p75 > 0) or (p25 < 0 and p75 < 0)
    confidence: Literal["high", "low"] = "high" if iqr_consistent else "low"

    return camera_side, confidence, median


def detect_handedness(
    frames: list[FramePose],
    fps: float,
) -> tuple[Literal["right", "left", "unknown"], Literal["high", "low"], float]:
    """Detect dominant (racquet) hand by comparing wrist activity.

    Returns (handedness, confidence, speed_ratio) where speed_ratio is
    right_p95 / left_p95. Ratio > 1.15 → right-handed; < 1/1.15 → left-handed.

    Uses the same body-relative wrist speed formula as shot_segmentation so
    footwork is suppressed. Duplicated here to avoid a Phase-3 → Phase-1
    import dependency.
    """
    right_speed = _wrist_relative_speed(frames, fps, _RIGHT_WRIST)
    left_speed = _wrist_relative_speed(frames, fps, _LEFT_WRIST)

    r95 = float(np.percentile(right_speed, 95))
    l95 = float(np.percentile(left_speed, 95))

    # One wrist essentially stationary while the other has real speed → high confidence
    if r95 < 1e-9 and l95 < 1e-9:
        return "right", "low", 1.0  # both near-zero, can't determine
    if l95 < 1e-9:
        return "right", "high", float("inf")
    if r95 < 1e-9:
        return "left", "high", 0.0

    ratio = r95 / l95

    if ratio >= _HANDEDNESS_SPEED_RATIO:
        return "right", "high", ratio
    if ratio <= 1.0 / _HANDEDNESS_SPEED_RATIO:
        return "left", "high", ratio

    # Ambiguous — pick the faster side but mark low confidence
    hand: Literal["right", "left"] = "right" if r95 >= l95 else "left"
    return hand, "low", ratio


def detect_clip_metadata(frames: list[FramePose], fps: float) -> ClipMetadata:
    """Run both detectors and return a ClipMetadata for the clip."""
    cam_side, cam_conf, cam_median = detect_camera_side(frames)
    hand, hand_conf, hand_ratio = detect_handedness(frames, fps)
    return ClipMetadata(
        camera_side=cam_side,
        camera_confidence=cam_conf,
        camera_nose_shoulder_median=cam_median,
        handedness=hand,
        handedness_confidence=hand_conf,
        handedness_speed_ratio=hand_ratio,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _wrist_relative_speed(
    frames: list[FramePose],
    fps: float,
    wrist_id: int,
) -> np.ndarray:
    """Body-relative wrist speed, smoothed. Same algorithm as shot_segmentation."""
    n = len(frames)
    wx = np.full(n, np.nan)
    wy = np.full(n, np.nan)
    lhx = np.full(n, np.nan)
    lhy = np.full(n, np.nan)
    rhx = np.full(n, np.nan)
    rhy = np.full(n, np.nan)

    for i, frame in enumerate(frames):
        lm_by_id = {lm.id: lm for lm in frame.landmarks}
        w = lm_by_id.get(wrist_id)
        lh = lm_by_id.get(_LEFT_HIP)
        rh = lm_by_id.get(_RIGHT_HIP)
        if w and w.visibility >= _MIN_VISIBILITY:
            wx[i] = w.x
            wy[i] = w.y
        if lh and lh.visibility >= _MIN_VISIBILITY:
            lhx[i] = lh.x
            lhy[i] = lh.y
        if rh and rh.visibility >= _MIN_VISIBILITY:
            rhx[i] = rh.x
            rhy[i] = rh.y

    for arr in (wx, wy, lhx, lhy, rhx, rhy):
        valid = np.where(~np.isnan(arr))[0]
        if len(valid) >= 2:
            arr[:] = np.interp(np.arange(n), valid, arr[valid])
        elif len(valid) == 1:
            arr[:] = arr[valid[0]]
        else:
            arr[:] = 0.0

    wx_s = gaussian_filter1d(wx, sigma=2)
    wy_s = gaussian_filter1d(wy, sigma=2)
    wvx = np.gradient(wx_s) * fps
    wvy = np.gradient(wy_s) * fps

    hcvx = (np.gradient(gaussian_filter1d(lhx, sigma=2)) + np.gradient(gaussian_filter1d(rhx, sigma=2))) / 2 * fps
    hcvy = (np.gradient(gaussian_filter1d(lhy, sigma=2)) + np.gradient(gaussian_filter1d(rhy, sigma=2))) / 2 * fps

    rel_speed_raw = np.sqrt((wvx - hcvx) ** 2 + (wvy - hcvy) ** 2)
    return gaussian_filter1d(rel_speed_raw, sigma=3)
