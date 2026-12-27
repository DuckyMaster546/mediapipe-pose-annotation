"""Model architectures used in the study, ported from `Extract.ipynb`.

All three models predict the MPII activity ID (`act_id`) from the keypoint
coordinates of one person.

Dense
    11 fully connected ReLU layers of 128 units, then a softmax over 1,000 classes.
Transformer
    The same 11 Dense(128) layers, reshaped to a length-1 sequence, one
    ``MultiHeadAttention`` layer (8 heads, key dimension 64), global average
    pooling and a softmax over 1,000 classes.
"GAN"
    The notebook cell whose outputs match the paper's GAN rows is a plain
    feed-forward classifier: Dense(128), 13 x Dense(64), softmax over 1,000
    classes, trained for 1,000 epochs with sparse categorical cross-entropy and
    labels shifted by +1. It has no generator/discriminator pair. The name is kept
    so results line up with Table 1 of the paper.

The comments in the notebook say "20 hidden layers" / "10 hidden layers", but the
loops are ``range(10)`` extra layers after the first one.
"""

from __future__ import annotations

from typing import Literal

ModelName = Literal["dense", "transformer", "gan"]
MODEL_NAMES: tuple[str, ...] = ("dense", "transformer", "gan")

NUM_CLASSES = 1000

#: Training setup used for each model in the original notebooks / paper Table 1.
TRAINING_SETUP: dict[str, dict[str, int]] = {
    "dense": {"epochs": 500, "batch_size": 32, "label_shift": 0},
    "transformer": {"epochs": 500, "batch_size": 32, "label_shift": 0},
    "gan": {"epochs": 1000, "batch_size": 32, "label_shift": 1},
}


def _keras():
    try:
        from tensorflow import keras
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("TensorFlow is required for model training. Install it with: pip install tensorflow") from exc
    return keras


def build_dense(input_dim: int, num_classes: int = NUM_CLASSES):
    """Dense classifier: 11 x Dense(128, relu) + softmax."""
    keras = _keras()
    model = keras.Sequential(name="dense")
    model.add(keras.Input(shape=(input_dim,)))
    model.add(keras.layers.Dense(128, activation="relu"))
    for _ in range(10):
        model.add(keras.layers.Dense(128, activation="relu"))
    model.add(keras.layers.Dense(num_classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(), loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_transformer(input_dim: int, num_classes: int = NUM_CLASSES):
    """Dense stack followed by one multi-head self-attention layer."""
    keras = _keras()
    layers = keras.layers
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inputs)
    for _ in range(10):
        x = layers.Dense(128, activation="relu")(x)
    x = layers.Reshape((-1, 128))(x)
    x = layers.MultiHeadAttention(num_heads=8, key_dim=64)(x, x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="transformer")
    model.compile(optimizer=keras.optimizers.Adam(), loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_gan_classifier(input_dim: int, num_classes: int = NUM_CLASSES):
    """The feed-forward classifier reported as "GAN" in the paper."""
    keras = _keras()
    model = keras.Sequential(name="gan_classifier")
    model.add(keras.Input(shape=(input_dim,)))
    model.add(keras.layers.Dense(128, activation="relu"))
    for _ in range(13):
        model.add(keras.layers.Dense(64, activation="relu"))
    model.add(keras.layers.Dense(num_classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_model(name: ModelName, input_dim: int, num_classes: int = NUM_CLASSES):
    """Build and compile a model by name."""
    builders = {
        "dense": build_dense,
        "transformer": build_transformer,
        "gan": build_gan_classifier,
    }
    if name not in builders:
        raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
    return builders[name](input_dim, num_classes)
