import numpy as np
import pytest

from pose_annotation.data import (
    JOINT_NAMES,
    NUM_COORDS,
    load_pair,
    load_pose_table,
    missing_joint_mask,
)


def test_tables_load_and_align():
    manual, auto = load_pair()
    assert len(manual) == len(auto) == 15790
    assert manual.coords.shape == (15790, NUM_COORDS)
    assert np.array_equal(manual.images, auto.images)
    assert np.array_equal(manual.act_id, auto.act_id)
    assert len(JOINT_NAMES) == 16


def test_features_drop_or_keep_saved_index():
    table = load_pose_table("mp2")
    assert table.features().shape == (15790, 32)
    with_index = table.features(include_saved_index=True)
    assert with_index.shape == (15790, 33)
    assert np.array_equal(with_index[:, 0], table.index)


def test_activity_labels():
    table = load_pose_table("mediapipe")
    assert table.act_id.min() == -1
    assert table.act_id.max() == 983
    assert len(np.unique(table.act_id)) == 618


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        load_pose_table("coco")  # type: ignore[arg-type]


def test_missing_joint_mask_marks_zero_joints():
    joints = np.zeros((1, 16, 2))
    joints[0, 3] = [10.0, 20.0]
    mask = missing_joint_mask(joints)
    assert mask.sum() == 15
    assert not mask[0, 3]
