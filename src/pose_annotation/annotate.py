"""Optional helpers to regenerate MediaPipe annotations from raw MPII images.

Ported from the original `getdata.ipynb`. Requires the optional dependencies in
`requirements-annotation.txt` (`mediapipe`, `opencv-python`). The processed tables
in `data/` were produced with this logic, so these helpers are only needed to
rebuild them from the raw MPII download.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .data import NUM_JOINTS

#: MediaPipe Pose landmark for each MPII joint, in MPII joint order.
#: Pelvis, thorax, upper neck and head top have no MediaPipe equivalent, so the
#: original study substituted left hip, right shoulder, nose and left ear.
KEYPOINT_LANDMARKS: tuple[str, ...] = (
    "RIGHT_ANKLE",
    "RIGHT_KNEE",
    "RIGHT_HIP",
    "LEFT_HIP",
    "LEFT_KNEE",
    "LEFT_ANKLE",
    "LEFT_HIP",
    "RIGHT_SHOULDER",
    "NOSE",
    "LEFT_EAR",
    "RIGHT_WRIST",
    "RIGHT_ELBOW",
    "RIGHT_SHOULDER",
    "LEFT_SHOULDER",
    "LEFT_ELBOW",
    "LEFT_WRIST",
)


def mpii_person_keypoints(annorect: dict[str, Any]) -> np.ndarray | None:
    """Convert one MPII `annorect` entry to a ``(16, 2)`` array (unannotated joints stay 0)."""
    try:
        points = annorect["annopoints"]["point"]
    except (KeyError, TypeError):
        return None
    if isinstance(points, dict):
        points = [points]
    joints = np.zeros((NUM_JOINTS, 2), dtype=np.float64)
    for pt in points:
        joints[int(pt["id"])] = [pt["x"], pt["y"]]
    return joints


def mpii_image_people(entry: dict[str, Any]) -> list[np.ndarray]:
    """All annotated people in one MPII `annolist` entry."""
    annorects = entry.get("annorect")
    if annorects is None:
        return []
    if not isinstance(annorects, list):
        annorects = [annorects]
    people = [mpii_person_keypoints(a) for a in annorects]
    return [p for p in people if p is not None]


class MediaPipeAnnotator:
    """MediaPipe Pose in static-image mode, returning pixel coordinates."""

    def __init__(self, **pose_kwargs: Any) -> None:
        import mediapipe as mp

        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(static_image_mode=True, **pose_kwargs)

    def __call__(self, image_path: str | Path) -> np.ndarray | None:
        import cv2

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Image at {image_path} could not be loaded.")
        height, width = image.shape[:2]
        results = self._pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.pose_landmarks:
            return None
        landmarks = results.pose_landmarks.landmark
        out = []
        for name in KEYPOINT_LANDMARKS:
            lm = landmarks[self._mp_pose.PoseLandmark[name]]
            out.append([lm.x * width, lm.y * height, lm.visibility])
        return np.asarray(out, dtype=np.float64)

    def close(self) -> None:
        self._pose.close()


def closest_person(people: list[np.ndarray], mediapipe_points: np.ndarray) -> np.ndarray | None:
    """Pick the annotated person closest to the MediaPipe detection.

    The original notebook scored each candidate by the sum, over MediaPipe points,
    of the distance to the nearest candidate joint.
    """
    mp_xy = np.asarray(mediapipe_points, dtype=np.float64)[:, :2]
    best, best_score = None, float("inf")
    for person in people:
        d = np.linalg.norm(mp_xy[:, None, :] - person[None, :, :], axis=2)
        score = float(np.min(d, axis=1).sum())
        if score < best_score:
            best, best_score = person, score
    return best
