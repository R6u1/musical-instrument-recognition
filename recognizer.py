"""Combined recognizer: the log-Mel CNN and the YAMNet classifier, scored per 10 s block.

Used by predict.py (songs) and evaluate.py (10 s clips, i.e. one block), so both compute
scores in exactly the same way.
"""
import json
import os

import keras
import numpy as np

import config as C
from features import load_audio, log_mel, normalize, segment
from yamnet import block_frames, frame_embeddings, load_yamnet, pad_frames, to_yamnet_rate


def block_scores(probs, starts, block_s=C.BLOCK_SECONDS):
    """Average window probabilities inside consecutive blocks of block_s seconds."""
    ids = (starts // block_s).astype(int)
    blocks = np.unique(ids)
    return np.stack([probs[ids == b].mean(0) for b in blocks]), blocks * block_s


class Recognizer:
    def __init__(self, model_dir="models", use_yamnet=True):
        with open(os.path.join(model_dir, "labels.json"), encoding="utf-8") as f:
            self.classes = json.load(f)
        self.cnn = keras.models.load_model(os.path.join(model_dir, "instrument_cnn.keras"), compile=False)
        head_path = os.path.join(model_dir, "yamnet_head.keras")
        self.head = self.yamnet = None
        if use_yamnet and os.path.exists(head_path):
            self.head = keras.models.load_model(head_path, compile=False)
            self.yamnet = load_yamnet()

        self.rules = None
        rules_path = os.path.join(model_dir, "decision_rules.json")
        if os.path.exists(rules_path):
            with open(rules_path, encoding="utf-8") as f:
                self.rules = json.load(f)
        r = self.rules or {}
        self.hop = r.get("hop", C.HOP_SECONDS_PREDICT)
        self.block_s = r.get("block_seconds", C.BLOCK_SECONDS)
        self.cnn_weight = r.get("cnn_weight", C.CNN_WEIGHT) if self.head is not None else 1.0
        tmap = r.get("thresholds", {})
        self.thresholds = np.array([tmap.get(c, 0.5) for c in self.classes])

    def prepare(self, path):
        """Audio file -> model inputs (thread-safe, so files can be loaded in parallel)."""
        y = load_audio(path)
        segs, starts = segment(y, C.SEG_SECONDS, self.hop)
        wave16k = to_yamnet_rate(y) if self.yamnet is not None else None
        return normalize(log_mel(segs)), starts, wave16k, len(y) / C.SR

    def component_scores(self, prepared):
        """-> (CNN block scores, YAMNet block scores or None, block start times, duration)."""
        x, starts, wave16k, duration = prepared
        Pc, block_starts = block_scores(self.cnn(x, training=False).numpy(), starts, self.block_s)
        if self.yamnet is None:
            return Pc, None, block_starts, duration
        blocks = block_frames(frame_embeddings(self.yamnet, wave16k), self.block_s)
        Py = self.head(pad_frames(blocks), training=False).numpy()
        n = min(len(Pc), len(Py))
        return Pc[:n], Py[:n], block_starts[:n], duration

    def combine(self, Pc, Py, cnn_weight=None):
        w = self.cnn_weight if cnn_weight is None else cnn_weight
        return Pc if Py is None else w * Pc + (1 - w) * Py

    def song(self, path):
        """-> (combined block scores (n_blocks, n_classes), block start times, duration)."""
        Pc, Py, block_starts, duration = self.component_scores(self.prepare(path))
        return self.combine(Pc, Py), block_starts, duration
