import numpy as np
import pytest

from pose_annotation.annotation_metrics import (
    coordinate_mse,
    paper_annotation_metrics,
    per_joint_metrics,
    point_variance,
)
from pose_annotation.data import load_pair


def test_paper_metrics_are_reproduced_exactly():
    manual, auto = load_pair()
    m = paper_annotation_metrics(manual.coords, auto.coords)
    # Values reported in the paper (Results section) and printed by the original notebook.
    assert m.point_variance == pytest.approx(1432488.9476, abs=1e-4)
    assert m.mse == pytest.approx(46209.3209, abs=1e-4)
    assert m.error_rate == pytest.approx(0.9885, abs=5e-5)
    assert m.columns_used == 31


def test_all_coordinate_variant():
    manual, auto = load_pair()
    m = paper_annotation_metrics(manual.coords, auto.coords, notebook_slice=False)
    assert m.columns_used == 32
    assert m.point_variance == pytest.approx(1602366.2190, abs=1e-3)


def test_identical_annotations_have_zero_error():
    rng = np.random.default_rng(0)
    pts = rng.uniform(1, 500, size=(20, 32))
    m = paper_annotation_metrics(pts, pts.copy())
    assert m.point_variance == 0
    assert m.mse == 0
    assert m.error_rate == 0


def test_metric_definitions_on_toy_data():
    manual = np.array([[0.0, 0.0, 3.0, 4.0]])
    auto = np.array([[0.0, 0.0, 0.0, 0.0]])
    assert point_variance(manual, auto) == pytest.approx(25.0)
    assert coordinate_mse(manual, auto) == pytest.approx(25.0 / 4)


def test_per_joint_error_rate_counts_joints_not_rows():
    manual = np.zeros((1, 16, 2))
    auto = np.zeros((1, 16, 2))
    manual[0, :, :] = 100.0  # all joints annotated
    auto[0, :, :] = 100.0
    auto[0, 0] = [100.0, 160.0]  # one joint off by 60 px
    res = per_joint_metrics(manual, auto, threshold=50.0)
    assert res.joints_evaluated == 16
    assert res.error_rate == pytest.approx(1 / 16)


def test_per_joint_ignores_unannotated_manual_joints():
    manual = np.full((1, 16, 2), 50.0)
    auto = np.full((1, 16, 2), 50.0)
    manual[0, 5] = [0.0, 0.0]  # unannotated -> would look like a huge error
    res = per_joint_metrics(manual, auto, ignore_missing=True)
    assert res.joints_evaluated == 15
    assert res.error_rate == 0
    res_all = per_joint_metrics(manual, auto, ignore_missing=False)
    assert res_all.joints_evaluated == 16
    assert res_all.error_rate > 0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        paper_annotation_metrics(np.zeros((3, 32)), np.zeros((3, 30)))
