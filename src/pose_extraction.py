"""Extract per-frame pose landmarks from a video using MediaPipe Tasks PoseLandmarker."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DEFAULT_MODEL = Path("models/pose_landmarker_heavy.task")

# MediaPipe landmark names in index order (0–32)
LANDMARK_NAMES: list[str] = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]


@dataclass
class Landmark:
    id: int
    name: str
    x: float        # normalized [0, 1] relative to frame width
    y: float        # normalized [0, 1] relative to frame height
    z: float        # depth relative to hip midpoint (MediaPipe convention)
    visibility: float


@dataclass
class FramePose:
    frame_idx: int
    timestamp_ms: float
    landmarks: list[Landmark]


def extract_poses(
    video_path: Path,
    model_path: Path = DEFAULT_MODEL,
    min_pose_detection_confidence: float = 0.5,
    min_pose_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> tuple[list[FramePose], dict]:
    """Run PoseLandmarker on every frame of a video.

    Returns (frames, video_meta). Frames with no detected pose have empty landmarks.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    meta = {"fps": fps, "width": width, "height": height, "total_frames": total_frames}

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=min_pose_detection_confidence,
        min_pose_presence_confidence=min_pose_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    frames: list[FramePose] = []

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int(timestamp_ms))

            landmarks: list[Landmark] = []
            if result.pose_landmarks:
                for i, lm in enumerate(result.pose_landmarks[0]):
                    landmarks.append(Landmark(
                        id=i,
                        name=LANDMARK_NAMES[i],
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        visibility=lm.visibility,
                    ))

            frames.append(FramePose(
                frame_idx=frame_idx,
                timestamp_ms=timestamp_ms,
                landmarks=landmarks,
            ))
            frame_idx += 1

    cap.release()
    return frames, meta


def detection_rate(frames: list[FramePose]) -> float:
    """Fraction of frames where pose was detected."""
    if not frames:
        return 0.0
    detected = sum(1 for f in frames if f.landmarks)
    return detected / len(frames)
