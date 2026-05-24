"""Compute per-shot features from anchor frames for Phase 4.

Features are computed in canonical orientation: the player always faces RIGHT
in the frame. For clips where the camera was on the right (player originally
faces left), x-coordinates are mirrored (x = 1 - x) before any feature is
computed. This makes the sign of lateral features (wrist_lateral, torso_lean)
consistent across all clips.

Swing-arm landmarks are selected based on detected handedness (right-handed
uses the right arm/leg, left-handed uses the left arm/leg). Defaults to
right-handed when handedness is unknown.

MediaPipe x/y coordinates are normalized [0, 1]; y increases downward.
"Up" in world space = decreasing y in image space.
Torso length (hip_center → shoulder_center) is computed at the contact frame
and used as the body-size reference for all length-normalized features in that shot.

NaN policy:
- Any landmark with visibility < VIS_THRESHOLD at the required frame → feature is NaN.
- If an anchor frame index is None → all 7 features for that anchor are NaN.
- If torso_len is NaN → wrist_height and wrist_lateral are NaN, but angle features
  are computed independently and may still be valid.

Expected NaN rates (based on landmark visibility in the dataset):
- prep_wrist_* and ft_wrist_*: ~13–16% (wrist occluded during backswing / follow-through)
- *_stride_width: ~15–20% (both ankles must be visible simultaneously)
- Torso/hip/shoulder features: near 0%
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

from src.pose_extraction import FramePose, Landmark
from src.shot_segmentation import Shot

# Landmark IDs (MediaPipe BlazePose 33-point model)
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

VIS_THRESHOLD = 0.5
FEATURES_DIR = Path("artifacts/features")

ANCHOR_FEATURE_NAMES: tuple[str, ...] = (
    "elbow_angle",
    "knee_angle",
    "torso_lean",
    "wrist_height",
    "wrist_lateral",
    "shoulder_angle",
    "stride_width",
)

COLUMN_ORDER: tuple[str, ...] = (
    "clip",
    "camera_side",
    "handedness",
    "shot_idx",
    "contact_frame",
    "preparation_frame",
    "followthrough_frame",
    "near_boundary",
    "torso_len",
    "contact_speed",
    "prep_to_contact_s",
    "contact_to_ft_s",
    *(f"prep_{f}" for f in ANCHOR_FEATURE_NAMES),
    *(f"contact_{f}" for f in ANCHOR_FEATURE_NAMES),
    *(f"ft_{f}" for f in ANCHOR_FEATURE_NAMES),
)

LmMap = dict[int, Landmark]

_NAN = float("nan")


@dataclass(frozen=True)
class SwingLandmarks:
    """Landmark IDs for the dominant (racquet) arm and leg."""
    shoulder: int
    elbow: int
    wrist: int
    hip: int
    knee: int
    ankle: int
    other_shoulder: int


RIGHT_HANDED = SwingLandmarks(
    shoulder=RIGHT_SHOULDER,
    elbow=RIGHT_ELBOW,
    wrist=RIGHT_WRIST,
    hip=RIGHT_HIP,
    knee=RIGHT_KNEE,
    ankle=RIGHT_ANKLE,
    other_shoulder=LEFT_SHOULDER,
)

LEFT_HANDED = SwingLandmarks(
    shoulder=LEFT_SHOULDER,
    elbow=LEFT_ELBOW,
    wrist=LEFT_WRIST,
    hip=LEFT_HIP,
    knee=LEFT_KNEE,
    ankle=LEFT_ANKLE,
    other_shoulder=RIGHT_SHOULDER,
)


def get_swing_landmarks(handedness: str) -> SwingLandmarks:
    """Return swing-arm landmark IDs. Defaults to right-handed when unknown."""
    return LEFT_HANDED if handedness == "left" else RIGHT_HANDED


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _lm_map(frame: FramePose) -> LmMap:
    return {lm.id: lm for lm in frame.landmarks}


def _lm_map_canonical(frame: FramePose, camera_side: str) -> LmMap:
    """Build a landmark map in canonical orientation (player faces right).

    When camera_side == "right", the player faces left in the raw frame.
    Flipping x = 1.0 - x mirrors the image so the player faces right,
    making torso_lean and wrist_lateral sign-consistent across all clips.
    z is not flipped — it is unused in current features.
    """
    base = _lm_map(frame)
    if camera_side != "right":
        return base
    return {
        lm_id: Landmark(
            id=lm.id,
            name=lm.name,
            x=1.0 - lm.x,
            y=lm.y,
            z=lm.z,
            visibility=lm.visibility,
        )
        for lm_id, lm in base.items()
    }


def _get_lm(lm_map: LmMap, lm_id: int, threshold: float = VIS_THRESHOLD) -> Landmark | None:
    lm = lm_map.get(lm_id)
    if lm is None or lm.visibility < threshold:
        return None
    return lm


def _angle_deg(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    """Interior angle at vertex b in the chain a→b→c, in degrees.

    Returns NaN for degenerate input (coincident points).
    """
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    mag_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
    mag_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)
    if mag_ba < 1e-9 or mag_bc < 1e-9:
        return _NAN
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    cos_val = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    return math.degrees(math.acos(cos_val))


def _signed_angle_from_vertical(dx: float, dy: float) -> float:
    """Signed angle between vector (dx, dy) and world-up in image coordinates.

    Image coords have y increasing downward, so world-up is (0, -1).
    Using atan2(dx, -dy): when dx=0 and dy<0 (pointing up), returns 0.
    Positive = tilting right (+x direction, i.e. forward for a right-facing player).
    Negative = tilting left.
    """
    return math.degrees(math.atan2(dx, -dy))


# ---------------------------------------------------------------------------
# Per-frame feature functions
# ---------------------------------------------------------------------------

def _torso_len(lm: LmMap) -> float:
    """Euclidean distance from hip_center to shoulder_center (normalized frame units)."""
    lh = _get_lm(lm, LEFT_HIP)
    rh = _get_lm(lm, RIGHT_HIP)
    ls = _get_lm(lm, LEFT_SHOULDER)
    rs = _get_lm(lm, RIGHT_SHOULDER)
    if lh is None or rh is None or ls is None or rs is None:
        return _NAN
    hip_cx = (lh.x + rh.x) / 2
    hip_cy = (lh.y + rh.y) / 2
    sh_cx = (ls.x + rs.x) / 2
    sh_cy = (ls.y + rs.y) / 2
    return math.sqrt((sh_cx - hip_cx) ** 2 + (sh_cy - hip_cy) ** 2)


def _elbow_angle(lm: LmMap, sl: SwingLandmarks) -> float:
    """Swing-arm elbow joint angle (shoulder→elbow→wrist), degrees.

    180 = straight arm, < 180 = bent.
    """
    s = _get_lm(lm, sl.shoulder)
    e = _get_lm(lm, sl.elbow)
    w = _get_lm(lm, sl.wrist)
    if s is None or e is None or w is None:
        return _NAN
    return _angle_deg((s.x, s.y), (e.x, e.y), (w.x, w.y))


def _knee_angle(lm: LmMap, sl: SwingLandmarks) -> float:
    """Swing-leg knee joint angle (hip→knee→ankle), degrees."""
    h = _get_lm(lm, sl.hip)
    k = _get_lm(lm, sl.knee)
    a = _get_lm(lm, sl.ankle)
    if h is None or k is None or a is None:
        return _NAN
    return _angle_deg((h.x, h.y), (k.x, k.y), (a.x, a.y))


def _torso_lean(lm: LmMap) -> float:
    """Signed angle of the torso from vertical, degrees.

    Computed as the angle between the hip_center→shoulder_center vector and
    world-up (0, -1 in image coords). 0 = perfectly upright.
    In canonical orientation (player faces right), positive = leaning forward
    (toward the ball). Negative = leaning backward.
    """
    lh = _get_lm(lm, LEFT_HIP)
    rh = _get_lm(lm, RIGHT_HIP)
    ls = _get_lm(lm, LEFT_SHOULDER)
    rs = _get_lm(lm, RIGHT_SHOULDER)
    if lh is None or rh is None or ls is None or rs is None:
        return _NAN
    hip_cx = (lh.x + rh.x) / 2
    hip_cy = (lh.y + rh.y) / 2
    sh_cx = (ls.x + rs.x) / 2
    sh_cy = (ls.y + rs.y) / 2
    dx = sh_cx - hip_cx
    dy = sh_cy - hip_cy
    return _signed_angle_from_vertical(dx, dy)


def _wrist_height(lm: LmMap, sl: SwingLandmarks, tlen: float) -> float:
    """Swing wrist height relative to hip center, normalized by torso length.

    (hip_center_y - wrist_y) / torso_len. Positive = wrist above hip center.
    """
    if math.isnan(tlen) or tlen <= 0:
        return _NAN
    lh = _get_lm(lm, LEFT_HIP)
    rh = _get_lm(lm, RIGHT_HIP)
    w = _get_lm(lm, sl.wrist)
    if lh is None or rh is None or w is None:
        return _NAN
    hip_cy = (lh.y + rh.y) / 2
    return (hip_cy - w.y) / tlen


def _wrist_lateral(lm: LmMap, sl: SwingLandmarks, tlen: float) -> float:
    """Swing wrist lateral position relative to hip center, normalized by torso length.

    (wrist_x - hip_center_x) / torso_len. In canonical orientation (player
    faces right), positive = wrist in front of the body (toward the ball).
    """
    if math.isnan(tlen) or tlen <= 0:
        return _NAN
    lh = _get_lm(lm, LEFT_HIP)
    rh = _get_lm(lm, RIGHT_HIP)
    w = _get_lm(lm, sl.wrist)
    if lh is None or rh is None or w is None:
        return _NAN
    hip_cx = (lh.x + rh.x) / 2
    return (w.x - hip_cx) / tlen


def _shoulder_angle(lm: LmMap, sl: SwingLandmarks) -> float:
    """Upper arm elevation from torso at the swing shoulder.

    Interior angle at swing shoulder in the chain other_shoulder→swing_shoulder→elbow.
    From a side-view camera this captures elevation in the sagittal plane but conflates
    forward flexion with abduction — treat as a holistic upper-arm position indicator,
    not a clinical shoulder abduction measurement.
    """
    os = _get_lm(lm, sl.other_shoulder)
    s = _get_lm(lm, sl.shoulder)
    e = _get_lm(lm, sl.elbow)
    if os is None or s is None or e is None:
        return _NAN
    return _angle_deg((os.x, os.y), (s.x, s.y), (e.x, e.y))


def _stride_width(lm: LmMap, tlen: float) -> float:
    """Horizontal distance between ankles, normalized by torso length.

    Measures stance width. Both ankles must be visible (expect ~15-20% NaN).
    """
    if math.isnan(tlen) or tlen <= 0:
        return _NAN
    la = _get_lm(lm, LEFT_ANKLE)
    ra = _get_lm(lm, RIGHT_ANKLE)
    if la is None or ra is None:
        return _NAN
    return abs(ra.x - la.x) / tlen


# ---------------------------------------------------------------------------
# Shot-level feature extraction
# ---------------------------------------------------------------------------

def _extract_shot_features(
    shot: Shot,
    frames_by_idx: dict[int, FramePose],
    fps: float,
    camera_side: str,
    handedness: str,
) -> dict[str, float]:
    """Compute all 25 feature values for a single shot. Returns a flat dict."""
    sl = get_swing_landmarks(handedness)

    anchors: dict[str, int | None] = {
        "prep": shot.preparation_frame,
        "contact": shot.contact_frame,
        "ft": shot.followthrough_frame,
    }

    # Torso length at contact frame in canonical coords (body-size reference)
    contact_frame = frames_by_idx.get(shot.contact_frame)
    if contact_frame is not None:
        tlen = _torso_len(_lm_map_canonical(contact_frame, camera_side))
    else:
        tlen = _NAN

    result: dict[str, float] = {
        "torso_len": tlen,
        "contact_speed": shot.contact_speed,
        "prep_to_contact_s": (
            (shot.contact_frame - shot.preparation_frame) / fps
            if shot.preparation_frame is not None
            else _NAN
        ),
        "contact_to_ft_s": (
            (shot.followthrough_frame - shot.contact_frame) / fps
            if shot.followthrough_frame is not None
            else _NAN
        ),
    }

    for anchor_name, frame_idx in anchors.items():
        if frame_idx is None:
            for feat in ANCHOR_FEATURE_NAMES:
                result[f"{anchor_name}_{feat}"] = _NAN
            continue

        frame = frames_by_idx.get(frame_idx)
        if frame is None:
            for feat in ANCHOR_FEATURE_NAMES:
                result[f"{anchor_name}_{feat}"] = _NAN
            continue

        lm = _lm_map_canonical(frame, camera_side)
        result[f"{anchor_name}_elbow_angle"] = _elbow_angle(lm, sl)
        result[f"{anchor_name}_knee_angle"] = _knee_angle(lm, sl)
        result[f"{anchor_name}_torso_lean"] = _torso_lean(lm)
        result[f"{anchor_name}_wrist_height"] = _wrist_height(lm, sl, tlen)
        result[f"{anchor_name}_wrist_lateral"] = _wrist_lateral(lm, sl, tlen)
        result[f"{anchor_name}_shoulder_angle"] = _shoulder_angle(lm, sl)
        result[f"{anchor_name}_stride_width"] = _stride_width(lm, tlen)

    return result


def extract_clip_features(
    clip_name: str,
    shots: list[Shot],
    frames: list[FramePose],
    fps: float,
    camera_side: str = "left",
    handedness: str = "right",
) -> list[dict]:
    """Compute features for all shots in a clip. Returns a list of row dicts."""
    frames_by_idx = {f.frame_idx: f for f in frames}
    rows = []
    for shot in shots:
        features = _extract_shot_features(shot, frames_by_idx, fps, camera_side, handedness)
        rows.append({
            "clip": clip_name,
            "camera_side": camera_side,
            "handedness": handedness,
            "shot_idx": shot.shot_idx,
            "contact_frame": shot.contact_frame,
            "preparation_frame": shot.preparation_frame,
            "followthrough_frame": shot.followthrough_frame,
            "near_boundary": shot.near_boundary,
            **features,
        })
    return rows
