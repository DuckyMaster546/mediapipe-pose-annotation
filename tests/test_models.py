import numpy as np
import pytest

from pose_annotation.evaluation import classification_metrics

tf = pytest.importorskip("tensorflow")

from pose_annotation.models import MODEL_NAMES, build_model  # noqa: E402
from pose_annotation.training import TrainConfig, prepare_split  # noqa: E402


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_build_with_1000_outputs(name):
    model = build_model(name, input_dim=33)
    assert model.output_shape == (None, 1000)
    x = np.zeros((4, 33), dtype=np.float32)
    probs = model.predict(x, verbose=0)
    assert probs.shape == (4, 1000)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("rnn", 33)  # type: ignore[arg-type]


def test_split_matches_notebook():
    X_train, X_test, y_train, y_test = prepare_split(TrainConfig(model="dense", dataset="mp2").resolved())
    assert len(X_train) == 12632
    assert len(X_test) == 3158
    assert X_train.shape[1] == 33


def test_gan_label_shift_removes_negative_labels():
    _, _, y_train, y_test = prepare_split(TrainConfig(model="gan", dataset="mp2").resolved())
    assert min(y_train.min(), y_test.min()) == 0


def test_short_training_run_smoke():
    from pose_annotation.training import train_and_evaluate

    result = train_and_evaluate(TrainConfig(model="dense", dataset="mediapipe", epochs=1))
    assert 0.0 <= result.test_accuracy <= 1.0
    assert result.n_test == 3158
    assert len(result.history["loss"]) == 1


def test_classification_metrics_perfect_predictions():
    y = np.array([0, 1, 1, 2, 2, 2])
    m = classification_metrics(y, y)
    assert m["precision"] == 1 and m["recall"] == 1 and m["f1"] == 1
    assert m["cohen_kappa"] == 1 and m["accuracy"] == 1
