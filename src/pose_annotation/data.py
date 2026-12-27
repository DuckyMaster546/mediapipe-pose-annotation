"""Loading and preparing the processed keypoint tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

#: MPII joint order used by both processed tables.
JOINT_NAMES: tuple[str, ...] = (
    "Right ankle",
    "Right knee",
    "Right hip",
    "Left hip",
    "Left knee",
    "Left ankle",
    "Pelvis",
    "Thorax",
    "Upper neck",
    "Head top",
    "Right wrist",
    "Right elbow",
    "Right shoulder",
    "Left shoulder",
    "Left elbow",
    "Left wrist",
)

#: MediaPipe landmark used for each MPII joint (four joints have no MediaPipe equivalent).
MEDIAPIPE_SOURCES: tuple[str, ...] = (
    "Right ankle",
    "Right knee",
    "Right hip",
    "Left hip",
    "Left knee",
    "Left ankle",
    "Left hip (pelvis proxy)",
    "Right shoulder (thorax proxy)",
    "Nose (upper neck proxy)",
    "Left ear (head top proxy)",
    "Right wrist",
    "Right elbow",
    "Right shoulder",
    "Left shoulder",
    "Left elbow",
    "Left wrist",
)

NUM_JOINTS = len(JOINT_NAMES)
NUM_COORDS = NUM_JOINTS * 2

DatasetName = Literal["mp2", "mediapipe"]

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATASET_FILES: dict[str, str] = {
    "mp2": "MP2_Processed.csv",
    "mediapipe": "MediaPipe_MP2_Processed.csv",
}

#: Number of softmax outputs used by the original notebooks.
NOTEBOOK_NUM_CLASSES = 1000


@dataclass(frozen=True)
class PoseTable:
    """One processed annotation table.

    Attributes
    ----------
    name:
        ``"mp2"`` (manual MPII annotations) or ``"mediapipe"``.
    images:
        Image filenames, shape ``(n,)``.
    coords:
        Pixel coordinates, shape ``(n, 32)``, stored as ``x0, y0, x1, y1, ...``.
    act_id:
        MPII activity IDs, shape ``(n,)``. ``-1`` marks images without a label.
    index:
        The saved pandas index column from the original CSV export.
    """

    name: str
    images: np.ndarray
    coords: np.ndarray
    act_id: np.ndarray
    index: np.ndarray

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    @property
    def joints(self) -> np.ndarray:
        """Coordinates reshaped to ``(n, 16, 2)``."""
        return self.coords.reshape(len(self), NUM_JOINTS, 2)

    def features(self, include_saved_index: bool = False) -> np.ndarray:
        """Model inputs.

        The original ``Extract.ipynb`` called ``pd.read_csv`` without ``index_col=0``,
        so the saved row index became the first of 33 input features. Pass
        ``include_saved_index=True`` to reproduce that behaviour.
        """
        if include_saved_index:
            return np.column_stack([self.index, self.coords]).astype(np.float64)
        return self.coords.astype(np.float64)


def dataset_path(name: DatasetName, data_dir: str | Path | None = None) -> Path:
    """Return the CSV path for ``name``."""
    if name not in DATASET_FILES:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {sorted(DATASET_FILES)}")
    return Path(data_dir) / DATASET_FILES[name] if data_dir else DATA_DIR / DATASET_FILES[name]


def load_pose_table(name: DatasetName, data_dir: str | Path | None = None) -> PoseTable:
    """Load a processed table, dropping the saved index and image columns from the features."""
    path = dataset_path(name, data_dir)
    frame = pd.read_csv(path)
    index_col = frame.columns[0]
    if str(index_col).startswith("Unnamed") or index_col == "":
        index = frame[index_col].to_numpy()
        frame = frame.drop(columns=[index_col])
    else:
        index = np.arange(len(frame))

    missing = {"image", "act_id"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    coord_cols = [c for c in frame.columns if c not in ("image", "act_id")]
    if len(coord_cols) != NUM_COORDS:
        raise ValueError(f"{path} has {len(coord_cols)} coordinate columns; expected {NUM_COORDS}")

    return PoseTable(
        name=name,
        images=frame["image"].to_numpy(),
        coords=frame[coord_cols].to_numpy(dtype=np.float64),
        act_id=frame["act_id"].to_numpy(dtype=np.float64),
        index=np.asarray(index, dtype=np.float64),
    )


def load_pair(data_dir: str | Path | None = None) -> tuple[PoseTable, PoseTable]:
    """Load the manual and MediaPipe tables and check that they describe the same rows."""
    manual = load_pose_table("mp2", data_dir)
    auto = load_pose_table("mediapipe", data_dir)
    if len(manual) != len(auto) or not np.array_equal(manual.images, auto.images):
        raise ValueError("Manual and MediaPipe tables are not aligned by image")
    if not np.array_equal(manual.act_id, auto.act_id):
        raise ValueError("Manual and MediaPipe tables disagree on act_id")
    return manual, auto


def missing_joint_mask(joints: np.ndarray) -> np.ndarray:
    """``True`` where a manual joint is unannotated, encoded as ``(0, 0)``. Shape ``(n, 16)``."""
    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim == 2:
        joints = joints.reshape(len(joints), NUM_JOINTS, 2)
    return np.all(joints == 0.0, axis=2)
