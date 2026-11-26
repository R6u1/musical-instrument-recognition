import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from recognizer import Recognizer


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
    classes = rec.classes
    th = rec.thresholds if args.threshold is None else np.full(len(classes), args.threshold)
    model = "CNN + YAMNet" if rec.head is not None else "CNN only"
    rule = "per-instrument thresholds" if args.threshold is None else f"fixed threshold {args.threshold:.2f}"
    if rec.rules is None and args.threshold is None:
        print("[warning] decision_rules.json not found: using 0.5 for every instrument. Run: py evaluate.py")

    blocks, block_starts, duration = rec.song(args.audio)
    active = blocks >= th[None, :]
    frac = active.mean(0)
    present = frac >= args.min_frac
    order = np.argsort(-frac - 1e-3 * blocks.max(0))

    print(f"\nFile: {args.audio}  |  duration: {duration:.1f}s  |  {len(blocks)} blocks of {rec.block_s:.0f}s  |  "
          f"{model}, {rule}")
    print(f"{'Instrument':<19}{'Thr':>5}{'Max':>6}{'% blocks':>10}  Present")
    print("-" * 49)
    for i in order:
        print(f"{classes[i]:<19}{th[i]:>5.2f}{blocks[:, i].max():>6.2f}{frac[i] * 100:>9.0f}%  "
              f"{'YES' if present[i] else '-'}")
    found = [classes[i] for i in order if present[i]]
    print("\nDetected instruments:", ", ".join(found) if found else "none")

    if args.plot:
        fig, ax = plt.subplots(figsize=(11, 0.4 * len(classes) + 1.5))
        end = block_starts[-1] + rec.block_s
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
