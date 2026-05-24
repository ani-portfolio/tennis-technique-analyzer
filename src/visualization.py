"""Render pose overlays onto video frames."""

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.keypoint_io import load_clip_keypoints
from src.pose_extraction import FramePose, Landmark

# Body connections as (landmark_id_a, landmark_id_b) pairs
BODY_CONNECTIONS: list[tuple[int, int]] = [
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15),
    # Right arm
    (12, 14), (14, 16),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32),
]

COLOR_SKELETON = (0, 255, 0)       # green
COLOR_RIGHT_WRIST = (0, 100, 255)  # orange-red
COLOR_LEFT_WRIST = (255, 100, 0)   # blue


def _to_px(lm: Landmark, width: int, height: int) -> tuple[int, int]:
    return (int(lm.x * width), int(lm.y * height))


def draw_pose(
    bgr: np.ndarray,
    landmarks: list[Landmark],
    visibility_threshold: float = 0.5,
) -> np.ndarray:
    """Draw skeleton lines and joint circles onto a copy of bgr. Returns annotated frame."""
    if not landmarks:
        return bgr

    out = bgr.copy()
    h, w = out.shape[:2]
    lm_map = {lm.id: lm for lm in landmarks}

    for a_id, b_id in BODY_CONNECTIONS:
        a, b = lm_map.get(a_id), lm_map.get(b_id)
        if a and b and a.visibility >= visibility_threshold and b.visibility >= visibility_threshold:
            cv2.line(out, _to_px(a, w, h), _to_px(b, w, h), COLOR_SKELETON, 2, cv2.LINE_AA)

    for lm in landmarks:
        if lm.visibility >= visibility_threshold:
            cv2.circle(out, _to_px(lm, w, h), 4, COLOR_SKELETON, -1, cv2.LINE_AA)

    return out


def draw_trail(
    bgr: np.ndarray,
    positions: deque,
    color: tuple[int, int, int],
) -> np.ndarray:
    """Draw a fading trail of positions. Older entries are smaller and darker."""
    if not positions:
        return bgr

    out = bgr.copy()
    n = len(positions)
    pos_list = list(positions)

    for i, pt in enumerate(pos_list):
        alpha = (i + 1) / n                   # 0 = oldest, 1 = newest
        faded = tuple(int(c * alpha) for c in color)
        radius = max(1, int(5 * alpha))
        cv2.circle(out, pt, radius, faded, -1, cv2.LINE_AA)

    return out


def render_video(
    video_path: Path,
    keypoint_json: Path,
    out_path: Path,
    key_frames: dict[int, str] | None = None,
    trail_length: int = 30,
    visibility_threshold: float = 0.5,
    key_frame_linger: int = 60,
) -> None:
    """Render pose overlay onto source video and write to out_path."""
    meta, frames = load_clip_keypoints(keypoint_json)
    frames_by_idx = {f.frame_idx: f for f in frames}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"VideoWriter failed to open {out_path}. "
            "The 'avc1' codec may not be available on this system. "
            "Try installing ffmpeg or changing the codec."
        )

    right_trail: deque = deque(maxlen=trail_length)
    left_trail: deque = deque(maxlen=trail_length)

    # Expand key_frames so each label shows for key_frame_linger frames
    active_labels: dict[int, str] = {}
    if key_frames:
        for kf, label in key_frames.items():
            for offset in range(key_frame_linger):
                active_labels[kf + offset] = label

    frame_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break

        pose = frames_by_idx.get(frame_idx)
        landmarks = pose.landmarks if pose else []
        lm_map = {lm.id: lm for lm in landmarks}

        rw = lm_map.get(16)
        lw = lm_map.get(15)
        if rw and rw.visibility >= visibility_threshold:
            right_trail.append(_to_px(rw, w, h))
        if lw and lw.visibility >= visibility_threshold:
            left_trail.append(_to_px(lw, w, h))

        bgr = draw_trail(bgr, right_trail, COLOR_RIGHT_WRIST)
        bgr = draw_trail(bgr, left_trail, COLOR_LEFT_WRIST)
        bgr = draw_pose(bgr, landmarks, visibility_threshold)

        if active_labels and frame_idx in active_labels:
            label = active_labels[frame_idx]
            cv2.putText(bgr, label, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3, cv2.LINE_AA)
            cv2.rectangle(bgr, (0, 0), (w - 1, h - 1), (0, 255, 255), 6)

        writer.write(bgr)
        frame_idx += 1

    cap.release()
    writer.release()
