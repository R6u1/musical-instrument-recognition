import keras
import tensorflow as tf
from keras import layers

import config as C


@keras.saving.register_keras_serializable(package="instruments")
def masked_bce(target, pred):
    """Binary cross-entropy over annotated entries only. target = [labels | mask]."""
    n = tf.shape(pred)[-1]
    y, mask = target[:, :n], target[:, n:]
    bce = keras.ops.binary_crossentropy(y, pred)
    return tf.reduce_sum(bce * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


@keras.saving.register_keras_serializable(package="instruments")
class MaskedAUC(keras.metrics.AUC):
    """ROC AUC per instrument (averaged), counting only annotated entries."""

    def update_state(self, target, pred, sample_weight=None):
        n = pred.shape[-1]
        return super().update_state(target[:, :n], pred, sample_weight=target[:, n:])


def _block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)
    return layers.Dropout(0.25)(x)


def build_model(input_shape, n_classes):
    inp = keras.Input(shape=input_shape, name="log_mel")
    x = inp
    for f in (32, 64, 128, 256):
        x = _block(x, f)
    avg = layers.GlobalAveragePooling2D()(x)
    mx = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([avg, mx])
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="sigmoid", name="instruments")(x)

    model = keras.Model(inp, out, name="instrument_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(C.LEARNING_RATE),
        loss=masked_bce,
        metrics=[MaskedAUC(multi_label=True, num_labels=n_classes, name="auc")],
    )
    return model
