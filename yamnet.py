"""YAMNet embeddings and the small classifier trained on top of them.

YAMNet (Google, Apache 2.0) is a MobileNet CNN pretrained on AudioSet (about 2 million
YouTube clips, 521 sound classes). For every 0.96 s frame (0.48 s hop) of 16 kHz audio it
returns a 1024-dimensional embedding. A 10 s block is described by the mean and the maximum
of its frame embeddings, and a small dense network maps that to the 20 instruments.
"""
import os
import tarfile

import keras
import librosa
import numpy as np
import tensorflow as tf
from keras import layers

import config as C
from model import MaskedAUC, masked_bce


def load_yamnet(path=C.YAMNET_DIR):
    """Load the YAMNet SavedModel, downloading it (14 MB) the first time."""
    if not os.path.exists(os.path.join(path, "saved_model.pb")):
        from download_openmic import download

        os.makedirs(path, exist_ok=True)
        archive = os.path.join(path, "yamnet.tar.gz")
        print("Downloading YAMNet (14 MB)...")
        download(C.YAMNET_URL, archive)
        with tarfile.open(archive, "r:gz") as t:
            t.extractall(path, filter="data")
        os.remove(archive)
    return tf.saved_model.load(path)


def to_yamnet_rate(y, sr=C.SR):
    return librosa.resample(y, orig_sr=sr, target_sr=C.YAMNET_SR).astype(np.float32)


def frame_embeddings(yamnet, wave16k):
    return yamnet(wave16k)[1].numpy()


def pool(frames):
    frames = frames.astype(np.float32)
    return np.concatenate([frames.mean(0), frames.max(0)])


def block_features(frames, block_s=C.BLOCK_SECONDS):
    """Pooled embedding for each consecutive block of block_s seconds -> (n_blocks, 2048)."""
    ids = (np.arange(len(frames)) * C.YAMNET_FRAME_HOP // block_s).astype(int)
    return np.stack([pool(frames[ids == b]) for b in np.unique(ids)])


def build_head(mean, variance, n_classes, hidden=256):
    """Dense classifier on pooled YAMNet embeddings; input normalization is part of the model."""
    inp = keras.Input((len(mean),), name="yamnet_pooled")
    x = layers.Normalization(mean=mean, variance=variance)(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(hidden, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n_classes, activation="sigmoid", name="instruments")(x)
    model = keras.Model(inp, out, name="yamnet_head")
    model.compile(keras.optimizers.Adam(1e-3), loss=masked_bce,
                  metrics=[MaskedAUC(multi_label=True, num_labels=n_classes, name="auc")])
    return model
