import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np

import config as C
from features import file_windows


def block_scores(probs, starts, block_s):
    """Average window probabilities inside consecutive blocks of block_s seconds."""
    ids = (starts // block_s).astype(int)
    blocks = np.unique(ids)
    return np.stack([probs[ids == b].mean(0) for b in blocks]), blocks * block_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio", help="path to the audio file")
    p.add_argument("--model_dir", default="models")
    p.add_argument("--threshold", type=float, default=None,
                   help="one threshold for all instruments (default: tuned per instrument in decision_rules.json)")
    p.add_argument("--min_frac", type=float, default=C.MIN_BLOCK_FRAC,
                   help="report an instrument when it is detected in at least this share of 10 s blocks")
    p.add_argument("--hop", type=float, default=None,
                   help="step between 3 s windows in seconds (default: value from decision_rules.json, else 1.5)")
    p.add_argument("--plot", action="store_true", help="save the timeline as a PNG image")
    p.add_argument("--out_dir", default="results", help="folder for the timeline image")
    args = p.parse_args()

    model = keras.models.load_model(os.path.join(args.model_dir, "instrument_cnn.keras"), compile=False)
    with open(os.path.join(args.model_dir, "labels.json"), encoding="utf-8") as f:
        classes = json.load(f)
    rules_path = os.path.join(args.model_dir, "decision_rules.json")
    rules = None
    if os.path.exists(rules_path):
        with open(rules_path, encoding="utf-8") as f:
            rules = json.load(f)
    if args.threshold is not None or rules is None:
        th = np.full(len(classes), 0.5 if args.threshold is None else args.threshold)
        rule = f"fixed threshold {th[0]:.2f}"
    else:
        tmap = rules["rules"]["per_class"]["thresholds"]
        th = np.array([tmap.get(c, 0.5) for c in classes])
        rule = "per-instrument thresholds"
    if args.hop is None:
        args.hop = rules.get("hop", C.HOP_SECONDS_PREDICT) if rules else C.HOP_SECONDS_PREDICT
    block_s = rules.get("block_seconds", C.BLOCK_SECONDS) if rules else C.BLOCK_SECONDS

    x, starts, duration = file_windows(args.audio, args.hop)
    probs = model.predict(x, batch_size=64, verbose=0)
    blocks, block_starts = block_scores(probs, starts, block_s)
    active = blocks >= th[None, :]
    frac = active.mean(0)
    present = frac >= args.min_frac
    order = np.argsort(-frac - 1e-3 * blocks.max(0))

    print(f"\nFile: {args.audio}  |  duration: {duration:.1f}s  |  {len(blocks)} blocks of {block_s:.0f}s  |  {rule}")
    print(f"{'Instrument':<19}{'Thr':>5}{'Max':>6}{'% blocks':>10}  Present")
    print("-" * 49)
    for i in order:
        print(f"{classes[i]:<19}{th[i]:>5.2f}{blocks[:, i].max():>6.2f}{frac[i] * 100:>9.0f}%  "
              f"{'YES' if present[i] else '-'}")
    found = [classes[i] for i in order if present[i]]
    print("\nDetected instruments:", ", ".join(found) if found else "none")

    if args.plot:
        fig, ax = plt.subplots(figsize=(11, 0.4 * len(classes) + 1.5))
        end = block_starts[-1] + block_s
        im = ax.imshow((blocks / th[None, :]).T, aspect="auto", cmap="magma", vmin=0, vmax=2,
                       extent=[block_starts[0], end, len(classes) - 0.5, -0.5], interpolation="nearest")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Time (s)")
        ax.set_title("Instrument score per 10 s block (score / threshold; above 1 = detected)")
        fig.colorbar(im, label="score / threshold")
        fig.tight_layout()
        os.makedirs(args.out_dir, exist_ok=True)
        out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(args.audio))[0] + "_timeline.png")
        fig.savefig(out, dpi=120)
        print(f"Timeline saved: {out}")


if __name__ == "__main__":
    main()
