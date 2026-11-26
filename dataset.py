"""OpenMIC-2018 loading, train/validation split, and the masked loss/metric for its partial labels."""
import csv
import json
import os

import keras
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

import config as C

LABELS_CSV = "openmic-2018-aggregated-labels.csv"


def find_root(data_dir):
    """Folder that contains the OpenMIC label file (the archive extracts one level deeper)."""
    if not os.path.isdir(data_dir):
        raise SystemExit(f"Folder '{data_dir}' does not exist. Download OpenMIC-2018 with: "
                         f"py download_openmic.py (or pass the correct --data_dir).")
    for dirpath, _, files in os.walk(data_dir):
        if LABELS_CSV in files:
            return dirpath
    raise SystemExit(f"'{LABELS_CSV}' not found in '{data_dir}'. Is OpenMIC-2018 extracted there?")


def _read_keys(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_openmic(data_dir):
    """Return (classes, audio, labels, train_keys, test_keys).

    labels[key] = (y, mask, relevance): y[j] = 1 if instrument j is present, mask[j] = 1 if it
    was annotated for that clip, relevance[j] = the annotators' agreement (0-1). Most clips are
    annotated for only a few of the 20 instruments, so unannotated entries must be ignored.
    """
    root = find_root(data_dir)
    with open(os.path.join(root, "class-map.json"), encoding="utf-8") as f:
        cmap = json.load(f)
    classes = sorted(cmap, key=cmap.get)

    audio = {}
    for dirpath, _, files in os.walk(os.path.join(root, "audio")):
        for f in files:
            if f.lower().endswith(C.AUDIO_EXTENSIONS) and not f.startswith("._"):
                audio[os.path.splitext(f)[0]] = os.path.join(dirpath, f)

    labels = {}
    with open(os.path.join(root, LABELS_CSV), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            y, m, rel = labels.setdefault(row["sample_key"], tuple(np.zeros(len(classes), np.float32) for _ in range(3)))
            j = cmap[row["instrument"]]
            rel[j] = float(row["relevance"])
            y[j] = float(rel[j] >= C.LABEL_THRESHOLD)
            m[j] = 1.0

    parts = os.path.join(root, "partitions")
    keep = lambda name: [k for k in _read_keys(os.path.join(parts, name)) if k in audio and k in labels]
    return classes, audio, labels, keep("split01_train.csv"), keep("split01_test.csv")


def split_train_val(keys, val_split=C.VAL_SPLIT, seed=C.SEED):
    """Split by clip, so windows of one clip never end up in both sets."""
    return train_test_split(sorted(keys), test_size=val_split, random_state=seed)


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
