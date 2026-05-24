"""Detect shots and key frames (preparation, contact, follow-through) from pose data."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from src.pose_extraction import FramePose

KEYFRAMES_DIR = Path("artifacts/keyframes")

# Landmark IDs
RIGHT_WRIST = 16
LEFT_WRIST = 15
LEFT_HIP = 23
RIGHT_HIP = 24


@dataclass
class Shot:
    shot_idx: int
    contact_frame: int
    preparation_frame: int | None
    followthrough_frame: int | None
    contact_speed: float   # wrist speed at contact (normalized units/sec), for QC
    near_boundary: bool    # True if contact < 15 frames from clip edge


def _get_landmark(frame: FramePose, lm_id: int, vis_threshold: float = 0.5):
    for lm in frame.landmarks:
        if lm.id == lm_id and lm.visibility >= vis_threshold:
            return lm
    return None


def _smooth_trajectory(frames: list[FramePose], lm_id: int, fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, y, vx, vy) for a landmark, smoothed and interpolated."""
    n = len(frames)
    x_raw = np.full(n, np.nan)
    y_raw = np.full(n, np.nan)

    for i, f in enumerate(frames):
        lm = _get_landmark(f, lm_id)
        if lm:
            x_raw[i] = lm.x
            y_raw[i] = lm.y

    for arr in (x_raw, y_raw):
        valid = np.where(~np.isnan(arr))[0]
        if len(valid) >= 2:
            arr[:] = np.interp(np.arange(n), valid, arr[valid])
        elif len(valid) == 1:
            arr[:] = arr[valid[0]]
        else:
            arr[:] = 0.0

    x = gaussian_filter1d(x_raw, sigma=2)
    y = gaussian_filter1d(y_raw, sigma=2)
    vx = np.gradient(x) * fps
    vy = np.gradient(y) * fps
    return x, y, vx, vy


def _extract_wrist_trajectory(
    frames: list[FramePose],
    fps: float,
    swing_wrist_id: int = RIGHT_WRIST,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, y, relative_speed) for the swing wrist.

    relative_speed = wrist speed minus hip-center speed, smoothed.
    This suppresses footwork false positives: walking moves wrist and body
    together (low relative speed), while a swing accelerates the wrist far
    beyond the body (high relative speed).
    """
    wx, wy, wvx, wvy = _smooth_trajectory(frames, swing_wrist_id, fps)

    # Hip center as body reference
    _, _, hlx, hly = _smooth_trajectory(frames, LEFT_HIP, fps)
    _, _, hrx, hry = _smooth_trajectory(frames, RIGHT_HIP, fps)
    hcvx = (hlx + hrx) / 2
    hcvy = (hly + hry) / 2

    rel_speed_raw = np.sqrt((wvx - hcvx)**2 + (wvy - hcvy)**2)
    rel_speed = gaussian_filter1d(rel_speed_raw, sigma=3)

    return wx, wy, rel_speed



def find_shots(frames: list[FramePose], fps: float, handedness: str = "right") -> list[Shot]:
    """Detect all shots in a clip and return key frames for each."""
    n = len(frames)
    if n < 10:
        return []

    swing_wrist_id = LEFT_WRIST if handedness == "left" else RIGHT_WRIST
    _, _, speed = _extract_wrist_trajectory(frames, fps, swing_wrist_id=swing_wrist_id)

    # Contact frames: local maxima of body-relative wrist speed above threshold.
    # Arm extension was removed — right shoulder (ID 12) has low visibility during
    # the swing from a side-view camera, causing it to incorrectly block valid shots.
    # The relative speed signal alone is sufficient to discriminate swings from footwork.
    speed_threshold = speed.mean() + 1.5 * speed.std()
    min_spacing = int(1.5 * fps)

    peaks, _ = find_peaks(speed, height=speed_threshold, distance=min_spacing)
    contacts = [int(p) for p in peaks]

    shots: list[Shot] = []
    for idx, contact in enumerate(contacts):
        window = int(fps)  # 1 second search window

        # Preparation: minimum speed in [contact - window, contact - 5]
        prep_start = max(0, contact - window)
        prep_end = max(0, contact - 5)
        prep_frame = None
        if prep_end > prep_start:
            rel = int(np.argmin(speed[prep_start:prep_end]))
            prep_frame = prep_start + rel

        # Follow-through: minimum speed in [contact + 5, contact + window]
        ft_start = min(n - 1, contact + 5)
        ft_end = min(n - 1, contact + window)
        ft_frame = None
        if ft_end > ft_start:
            rel = int(np.argmin(speed[ft_start:ft_end]))
            ft_frame = ft_start + rel

        near_boundary = contact < 15 or contact > (n - 15)

        shots.append(Shot(
            shot_idx=idx,
            contact_frame=contact,
            preparation_frame=prep_frame,
            followthrough_frame=ft_frame,
            contact_speed=float(speed[contact]),
            near_boundary=near_boundary,
        ))

    return shots


def save_shot_keyframes(
    clip_name: str,
    shots: list[Shot],
    out_dir: Path = KEYFRAMES_DIR,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{clip_name}_keyframes.json"
    payload = {"clip": clip_name, "shots": [asdict(s) for s in shots]}
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path


def load_shot_keyframes(path: Path) -> list[Shot]:
    data = json.loads(path.read_text())
    return [Shot(**s) for s in data["shots"]]
