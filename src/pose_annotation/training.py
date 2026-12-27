"""Training and evaluation loop for one model on one annotation source."""

from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .data import DatasetName, load_pose_table
from .evaluation import classification_metrics
from .models import MODEL_NAMES, NUM_CLASSES, TRAINING_SETUP, build_model

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass
class TrainConfig:
    model: str
    dataset: str
    epochs: int | None = None
    batch_size: int = 32
    test_size: float = 0.2
    validation_split: float = 0.2
    seed: int = 42
    include_saved_index: bool = True
    label_shift: int | None = None
    data_dir: str | None = None

    def resolved(self) -> "TrainConfig":
        if self.model not in MODEL_NAMES:
            raise ValueError(f"Unknown model {self.model!r}; expected one of {MODEL_NAMES}")
        setup = TRAINING_SETUP[self.model]
        if self.epochs is None:
            self.epochs = int(setup["epochs"])
        if self.label_shift is None:
            self.label_shift = int(setup["label_shift"])
        return self


@dataclass
class TrainResult:
    model: str
    dataset: str
    epochs: int
    batch_size: int
    seed: int
    include_saved_index: bool
    label_shift: int
    n_train: int
    n_test: int
    test_loss: float
    test_accuracy: float
    precision: float
    recall: float
    f1: float
    cohen_kappa: float
    final_train_accuracy: float
    final_train_loss: float
    final_val_accuracy: float | None
    final_val_loss: float | None
    seconds: float
    history: dict[str, list[float]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def prepare_split(config: TrainConfig):
    """Return train/test features and integer labels using the notebook's split."""
    table = load_pose_table(config.dataset, config.data_dir)  # type: ignore[arg-type]
    X = table.features(include_saved_index=config.include_saved_index)
    y = table.act_id + float(config.label_shift or 0)
    return train_test_split(X, y, test_size=config.test_size, random_state=42)


def train_and_evaluate(config: TrainConfig, verbose: int = 0) -> TrainResult:
    """Train one model on one dataset and evaluate it on the held-out 20% test split.

    Dense and Transformer follow `Extract.ipynb` cell 5: one-hot labels, 20% of the
    training split used for validation. The "GAN" classifier follows cell 6: integer
    labels shifted by +1 and the test split passed as validation data.
    """
    from tensorflow.keras.utils import to_categorical

    config = config.resolved()
    set_seeds(config.seed)
    X_train, X_test, y_train, y_test = prepare_split(config)
    sparse = config.model == "gan"

    if not sparse:
        # Keras' to_categorical indexes negative labels from the end, so the 39 images
        # with act_id == -1 were trained as class 999 in the original notebook.
        y_train = np.where(y_train < 0, y_train + NUM_CLASSES, y_train)
        y_test = np.where(y_test < 0, y_test + NUM_CLASSES, y_test)
    if min(y_train.min(), y_test.min()) < 0 or max(y_train.max(), y_test.max()) >= NUM_CLASSES:
        raise ValueError("Labels fall outside [0, 1000) after applying the label shift")


    model = build_model(config.model, X_train.shape[1])  # type: ignore[arg-type]

    start = time.time()
    if sparse:
        history = model.fit(
            X_train,
            y_train,
            epochs=config.epochs,
            batch_size=config.batch_size,
            validation_data=(X_test, y_test),
            verbose=verbose,
        )
    else:
        history = model.fit(
            X_train,
            to_categorical(y_train, num_classes=NUM_CLASSES),
            epochs=config.epochs,
            batch_size=config.batch_size,
            validation_split=config.validation_split,
            verbose=verbose,
        )
    seconds = time.time() - start

    if sparse:
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    else:
        test_loss, test_acc = model.evaluate(X_test, to_categorical(y_test, num_classes=NUM_CLASSES), verbose=0)
    preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
    metrics = classification_metrics(y_test, preds)

    h = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    return TrainResult(
        model=config.model,
        dataset=config.dataset,
        epochs=int(config.epochs or 0),
        batch_size=config.batch_size,
        seed=config.seed,
        include_saved_index=config.include_saved_index,
        label_shift=int(config.label_shift or 0),
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        test_loss=float(test_loss),
        test_accuracy=float(test_acc),
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        cohen_kappa=metrics["cohen_kappa"],
        final_train_accuracy=h["accuracy"][-1],
        final_train_loss=h["loss"][-1],
        final_val_accuracy=h["val_accuracy"][-1] if "val_accuracy" in h else None,
        final_val_loss=h["val_loss"][-1] if "val_loss" in h else None,
        seconds=seconds,
        history=h,
    )
