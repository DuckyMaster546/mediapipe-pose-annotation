"""Metrics that compare MediaPipe keypoints with the manual MPII annotations.

Two families of metrics are provided:

`paper_annotation_metrics`
    Reproduces the three numbers reported in the paper (Point Variance
    1,432,488.9476, MSE 46,209.3209, Point-wise Error Rate 98.85%) exactly as the
    original `getdata.ipynb` computed them. Two details of that computation matter
    when interpreting the numbers:

    * The notebook sliced `iloc[:, 2:-1]`, which starts at the *second* coordinate
      column, so the right-ankle x coordinate was left out (31 of 32 columns).
    * The "point-wise" error rate summed the squared differences over every
      coordinate of a row, so it is the share of *people* whose combined
      displacement across all joints exceeds 50 px, not the share of joints.

`per_joint_metrics`
    A per-joint view: Euclidean distance for each joint, the share of joints more
    than a threshold away, and a breakdown by joint. Unannotated manual joints,
    stored as ``(0, 0)``, can be excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import JOINT_NAMES, NUM_JOINTS


def _as_2d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D array of coordinates, got shape {arr.shape}")
    return arr


def point_variance(manual: np.ndarray, auto: np.ndarray) -> float:
    """Mean over rows of the summed squared coordinate differences (paper Eq. 1, as coded)."""
    manual, auto = _as_2d(manual), _as_2d(auto)
    return float(((manual - auto) ** 2).sum(axis=1).mean())


def coordinate_mse(manual: np.ndarray, auto: np.ndarray) -> float:
    """Mean squared difference over every coordinate entry."""
    manual, auto = _as_2d(manual), _as_2d(auto)
    return float(((manual - auto) ** 2).mean())


def row_displacement_error_rate(manual: np.ndarray, auto: np.ndarray, threshold: float = 50.0) -> float:
    """Share of rows whose Euclidean distance across all coordinates exceeds `threshold`."""
    manual, auto = _as_2d(manual), _as_2d(auto)
    distances = np.sqrt(((manual - auto) ** 2).sum(axis=1))
    return float((distances > threshold).mean())


@dataclass(frozen=True)
class PaperAnnotationMetrics:
    point_variance: float
    mse: float
    error_rate: float
    threshold: float
    columns_used: int

    def as_dict(self) -> dict[str, float]:
        return {
            "point_variance": self.point_variance,
            "mse": self.mse,
            "error_rate": self.error_rate,
            "threshold_px": self.threshold,
            "columns_used": self.columns_used,
        }


def paper_annotation_metrics(
    manual: np.ndarray,
    auto: np.ndarray,
    threshold: float = 50.0,
    notebook_slice: bool = True,
) -> PaperAnnotationMetrics:
    """Compute the paper's annotation metrics.

    Parameters
    ----------
    manual, auto:
        Coordinate arrays of shape ``(n, 32)``.
    threshold:
        Pixel threshold for the error rate (50 px in the paper).
    notebook_slice:
        If ``True`` (default), drop the first coordinate column, matching the
        original notebook's ``iloc[:, 2:-1]`` slice. If ``False``, use all 32 columns.
    """
    manual, auto = _as_2d(manual), _as_2d(auto)
    if manual.shape != auto.shape:
        raise ValueError(f"Shape mismatch: {manual.shape} vs {auto.shape}")
    if notebook_slice:
        manual, auto = manual[:, 1:], auto[:, 1:]
    return PaperAnnotationMetrics(
        point_variance=point_variance(manual, auto),
        mse=coordinate_mse(manual, auto),
        error_rate=row_displacement_error_rate(manual, auto, threshold),
        threshold=threshold,
        columns_used=int(manual.shape[1]),
    )


def joint_distances(manual_joints: np.ndarray, auto_joints: np.ndarray) -> np.ndarray:
    """Euclidean distance per joint. Inputs and output have shape ``(n, 16)`` (inputs ``(..., 2)``)."""
    manual_joints = np.asarray(manual_joints, dtype=np.float64)
    auto_joints = np.asarray(auto_joints, dtype=np.float64)
    if manual_joints.shape != auto_joints.shape or manual_joints.shape[-2:] != (NUM_JOINTS, 2):
        raise ValueError("Expected matching arrays of shape (n, 16, 2)")
    return np.linalg.norm(manual_joints - auto_joints, axis=2)


@dataclass
class PerJointMetrics:
    threshold: float
    joints_evaluated: int
    error_rate: float
    median_distance: float
    mean_distance: float
    per_joint: list[dict[str, float | str | int]] = field(default_factory=list)
    distances: np.ndarray | None = field(default=None, repr=False)

    def as_dict(self) -> dict:
        return {
            "threshold_px": self.threshold,
            "joints_evaluated": self.joints_evaluated,
            "per_joint_error_rate": self.error_rate,
            "median_joint_distance_px": self.median_distance,
            "mean_joint_distance_px": self.mean_distance,
            "per_joint": self.per_joint,
        }


def per_joint_metrics(
    manual_joints: np.ndarray,
    auto_joints: np.ndarray,
    threshold: float = 50.0,
    ignore_missing: bool = True,
) -> PerJointMetrics:
    """Per-joint error statistics.

    Parameters
    ----------
    ignore_missing:
        Skip manual joints stored as ``(0, 0)`` (not annotated).
    """
    manual_joints = np.asarray(manual_joints, dtype=np.float64)
    auto_joints = np.asarray(auto_joints, dtype=np.float64)
    dist = joint_distances(manual_joints, auto_joints)
    valid = np.ones_like(dist, dtype=bool)
    if ignore_missing:
        valid &= ~np.all(manual_joints == 0.0, axis=2)

    flat = dist[valid]
    per_joint: list[dict[str, float | str | int]] = []
    for j, name in enumerate(JOINT_NAMES):
        d = dist[valid[:, j], j]
        per_joint.append(
            {
                "joint": name,
                "count": int(d.size),
                "median_distance_px": float(np.median(d)) if d.size else float("nan"),
                "mean_distance_px": float(d.mean()) if d.size else float("nan"),
                "error_rate": float((d > threshold).mean()) if d.size else float("nan"),
            }
        )
    return PerJointMetrics(
        threshold=threshold,
        joints_evaluated=int(flat.size),
        error_rate=float((flat > threshold).mean()),
        median_distance=float(np.median(flat)),
        mean_distance=float(flat.mean()),
        per_joint=per_joint,
        distances=dist,
    )
