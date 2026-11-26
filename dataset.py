import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config as C
from features import load_audio, log_mel, normalize, segment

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

    labels[key] = (y, mask, relevance): y[j] = 1 if instrument j is present, mask[j] = 1 if
    instrument j was annotated for that clip, relevance[j] = the annotators' agreement (0-1).
    Most clips are annotated for only a few of the 20 instruments, so unannotated entries must
    be ignored by the loss and the metrics.
    """
    root = find_root(data_dir)
    with open(os.path.join(root, "class-map.json"), encoding="utf-8") as f:
        cmap = json.load(f)
    classes = sorted(cmap, key=cmap.get)
    n = len(classes)

    audio = {}
    for dirpath, _, files in os.walk(os.path.join(root, "audio")):
        for f in files:
            if f.lower().endswith(C.AUDIO_EXTENSIONS) and not f.startswith("._"):
                audio[os.path.splitext(f)[0]] = os.path.join(dirpath, f)

    labels = {}
    with open(os.path.join(root, LABELS_CSV), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["sample_key"]
            if key not in labels:
                labels[key] = tuple(np.zeros(n, np.float32) for _ in range(3))
            y, m, rel = labels[key]
            j = cmap[row["instrument"]]
            rel[j] = float(row["relevance"])
            y[j] = float(rel[j] >= C.LABEL_THRESHOLD)
            m[j] = 1.0

    parts = os.path.join(root, "partitions")
    train_keys = [k for k in _read_keys(os.path.join(parts, "split01_train.csv")) if k in audio and k in labels]
    test_keys = [k for k in _read_keys(os.path.join(parts, "split01_test.csv")) if k in audio and k in labels]
    return classes, audio, labels, train_keys, test_keys


def split_train_val(keys, val_split=C.VAL_SPLIT, seed=C.SEED):
    """Split by clip, so windows of one clip never end up in both sets."""
    return train_test_split(sorted(keys), test_size=val_split, random_state=seed)


def _clip_features(path, max_per_file):
    segs, _ = segment(load_audio(path))
    if len(segs) > max_per_file:
        idx = np.unique(np.linspace(0, len(segs) - 1, max_per_file).astype(int))
        segs = segs[idx]
    return log_mel(segs).astype(np.float16)


def build_arrays(keys, audio, labels, max_per_file=C.MAX_SEGMENTS_PER_FILE, workers=8):
    """Log-Mel windows (float16, to save memory) with the clip's labels and mask repeated per window."""
    xs, ys, ms = [], [], []

    def work(key):
        try:
            return key, _clip_features(audio[key], max_per_file)
        except Exception as e:
            print(f"[warning] skipping {audio[key]}: {e}")
            return key, None

    with ThreadPoolExecutor(workers) as ex:
        for key, x in tqdm(ex.map(work, keys), total=len(keys), desc="Extracting features"):
            if x is None:
                continue
            y, m, _ = labels[key]
            xs.append(x)
            ys.append(np.repeat(y[None], len(x), 0))
            ms.append(np.repeat(m[None], len(x), 0))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)


def make_ds(X, Y, M, training, batch_size=C.BATCH_SIZE):
    """Targets are [labels | mask] concatenated; the masked loss and metrics split them again."""
    target = np.concatenate([Y, M], axis=1)
    ds = tf.data.Dataset.from_tensor_slices((X, target))
    if training:
        ds = ds.shuffle(len(X), seed=C.SEED, reshuffle_each_iteration=True)
    return (
        ds.map(lambda x, t: (normalize(x), t), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
