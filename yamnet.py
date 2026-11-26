"""YAMNet embeddings and the attention classifier trained on top of them.

YAMNet (Google, Apache 2.0) is a MobileNet CNN pretrained on AudioSet (about 2 million
YouTube clips, 521 sound classes). For every 0.96 s frame (0.48 s hop) of 16 kHz audio it
returns a 1024-dimensional embedding. A 10 s block has up to 21 frames. The classifier
scores every frame and, separately for each instrument, learns attention weights that
decide which frames matter, so an instrument heard only in part of the block still counts.
"""
import os
import tarfile

import keras
import librosa
import numpy as np
import tensorflow as tf
from keras import layers, ops

import config as C
from model import MaskedAUC, masked_bce

MAX_FRAMES = 21  # frames in a 10 s block (10 / 0.48, rounded up)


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


def block_frames(frames, block_s=C.BLOCK_SECONDS):
    """Split frame embeddings into consecutive blocks of block_s seconds."""
    ids = (np.arange(len(frames)) * C.YAMNET_FRAME_HOP // block_s).astype(int)
    return [frames[ids == b] for b in np.unique(ids)]


def pad_frames(blocks, dtype=np.float32):
    """List of (n_frames, 1024) arrays -> [frames (n, MAX_FRAMES, 1024), mask (n, MAX_FRAMES)]."""
    X = np.zeros((len(blocks), MAX_FRAMES, 1024), dtype)
    M = np.zeros((len(blocks), MAX_FRAMES), np.float32)
    for i, f in enumerate(blocks):
        f = f[:MAX_FRAMES]
        X[i, :len(f)] = f
        M[i, :len(f)] = 1.0
    return [X, M]


def build_head(frame_mean, frame_var, n_classes, hidden=256, name="yamnet_attention"):
    """Per-frame classifier + per-instrument attention over the frames of a block."""
    frames = keras.Input((MAX_FRAMES, 1024), name="frames")
    mask = keras.Input((MAX_FRAMES,), name="mask")
    x = layers.Normalization(mean=frame_mean, variance=frame_var)(frames)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(hidden, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    frame_probs = layers.Dense(n_classes, activation="sigmoid", name="frame_probs")(x)
    logits = layers.Dense(n_classes, name="attention")(x)
    logits = logits + (ops.expand_dims(mask, -1) - 1.0) * 1e9  # ignore padded frames
    weights = ops.softmax(logits, axis=1)
    out = ops.clip(ops.sum(weights * frame_probs, axis=1), 1e-6, 1 - 1e-6)
    model = keras.Model([frames, mask], out, name=name)
    model.compile(keras.optimizers.Adam(1e-3), loss=masked_bce,
                  metrics=[MaskedAUC(multi_label=True, num_labels=n_classes, name="auc")])
    return model


def average_models(models):
    """One model whose output is the mean of several trained heads (same inputs)."""
    frames = keras.Input((MAX_FRAMES, 1024), name="frames")
    mask = keras.Input((MAX_FRAMES,), name="mask")
    outs = []
    for m in models:
        clone = keras.models.clone_model(m)  # uncompiled copy: no optimizer state in the saved file
        clone.set_weights(m.get_weights())
        outs.append(clone([frames, mask]))
    out = layers.Average()(outs) if len(outs) > 1 else outs[0]
    return keras.Model([frames, mask], out, name="yamnet_head")
