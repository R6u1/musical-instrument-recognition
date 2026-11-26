"""Recognize the instruments in an audio file with the combined model (CNN + YAMNet classifier).

The song is scored in 10 s blocks (the length of the OpenMIC clips). An instrument is reported
when its score passes its threshold in at least MIN_BLOCK_FRAC of the blocks. The Recognizer
class is also used by evaluate.py, so both compute scores in the same way.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np

import config as C
from cnn import load_audio, log_mel, normalize, segment
from yamnet import block_frames, embed, load_yamnet, pad_frames, to_yamnet_rate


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

        rules_path = os.path.join(model_dir, "decision_rules.json")
        self.rules = None
        if os.path.exists(rules_path):
            with open(rules_path, encoding="utf-8") as f:
                self.rules = json.load(f)
        r = self.rules or {}
        self.hop = r.get("hop", C.HOP_SECONDS_PREDICT)
        self.block_s = r.get("block_seconds", C.BLOCK_SECONDS)
        self.cnn_weight = r.get("cnn_weight", C.CNN_WEIGHT) if self.head is not None else 1.0
        self.thresholds = np.array([r.get("thresholds", {}).get(c, 0.5) for c in self.classes])

    def prepare(self, path):
        """Audio file -> model inputs. Thread-safe, so files can be loaded in parallel."""
        y = load_audio(path)
        segs, starts = segment(y, C.SEG_SECONDS, self.hop)
        wave16k = to_yamnet_rate(y) if self.yamnet is not None else None
        return normalize(log_mel(segs)), starts, wave16k, len(y) / C.SR

    def component_scores(self, prepared):
        """-> (CNN block scores, YAMNet block scores or None, block start times, duration)."""
        x, starts, wave16k, duration = prepared
        probs = self.cnn(x, training=False).numpy()
        ids = (starts // self.block_s).astype(int)
        blocks = np.unique(ids)
        Pc = np.stack([probs[ids == b].mean(0) for b in blocks])
        block_starts = blocks * self.block_s
        if self.yamnet is None:
            return Pc, None, block_starts, duration
        Py = self.head(pad_frames(block_frames(embed(self.yamnet, wave16k), self.block_s)), training=False).numpy()
        n = min(len(Pc), len(Py))
        return Pc[:n], Py[:n], block_starts[:n], duration

    def combine(self, Pc, Py):
        return Pc if Py is None else self.cnn_weight * Pc + (1 - self.cnn_weight) * Py

    def song(self, path):
        """-> (combined block scores (n_blocks, n_classes), block start times, duration)."""
        Pc, Py, block_starts, duration = self.component_scores(self.prepare(path))
        return self.combine(Pc, Py), block_starts, duration


def plot_timeline(blocks, block_starts, th, rec, audio_path, out_dir):
    fig, ax = plt.subplots(figsize=(11, 0.4 * len(rec.classes) + 1.5))
    im = ax.imshow((blocks / th[None, :]).T, aspect="auto", cmap="magma", vmin=0, vmax=2, interpolation="nearest",
                   extent=[block_starts[0], block_starts[-1] + rec.block_s, len(rec.classes) - 0.5, -0.5])
    ax.set_yticks(range(len(rec.classes)), rec.classes)
    ax.set_xlabel("Time (s)")
    ax.set_title("Instrument score per 10 s block (score / threshold; above 1 = detected)")
    fig.colorbar(im, label="score / threshold")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(audio_path))[0] + "_timeline.png")
    fig.savefig(out, dpi=120)
    print(f"Timeline saved: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio", help="path to the audio file")
    p.add_argument("--model_dir", default="models")
    p.add_argument("--threshold", type=float, default=None,
                   help="one threshold for all instruments (default: tuned per instrument in decision_rules.json)")
    p.add_argument("--min_frac", type=float, default=C.MIN_BLOCK_FRAC,
                   help="report an instrument when it is detected in at least this share of 10 s blocks")
    p.add_argument("--cnn_only", action="store_true", help="use only the CNN, without the YAMNet classifier")
    p.add_argument("--plot", action="store_true", help="save the timeline as a PNG image")
    p.add_argument("--out_dir", default="results", help="folder for the timeline image")
    args = p.parse_args()

    rec = Recognizer(args.model_dir, use_yamnet=not args.cnn_only)
    th = rec.thresholds if args.threshold is None else np.full(len(rec.classes), args.threshold)
    if rec.rules is None and args.threshold is None:
        print("[warning] decision_rules.json not found: using 0.5 for every instrument. Run: py evaluate.py")

    blocks, block_starts, duration = rec.song(args.audio)
    frac = (blocks >= th[None, :]).mean(0)
    present = frac >= args.min_frac
    order = np.argsort(-frac - 1e-3 * blocks.max(0))

    model = "CNN + YAMNet" if rec.head is not None else "CNN only"
    rule = "per-instrument thresholds" if args.threshold is None else f"fixed threshold {args.threshold:.2f}"
    print(f"\nFile: {args.audio}  |  duration: {duration:.1f}s  |  {len(blocks)} blocks of {rec.block_s:.0f}s  |  "
          f"{model}, {rule}")
    print(f"{'Instrument':<19}{'Thr':>5}{'Max':>6}{'% blocks':>10}  Present")
    print("-" * 49)
    for i in order:
        print(f"{rec.classes[i]:<19}{th[i]:>5.2f}{blocks[:, i].max():>6.2f}{frac[i] * 100:>9.0f}%  "
              f"{'YES' if present[i] else '-'}")
    found = [rec.classes[i] for i in order if present[i]]
    print("\nDetected instruments:", ", ".join(found) if found else "none")
    if args.plot:
        plot_timeline(blocks, block_starts, th, rec, args.audio, args.out_dir)


if __name__ == "__main__":
    main()
