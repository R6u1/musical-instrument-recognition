"""Tiny synthetic dataset in the OpenMIC-2018 layout, to check that the pipeline runs end to end.

Each 10 s clip mixes 1-2 of three mathematically generated "instruments"; labels, class map
and train/test split files are written in the same format as OpenMIC.
"""
import argparse
import csv
import json
import os

import numpy as np
import soundfile as sf

import config as C

rng = np.random.default_rng(0)
SEC = 10.0


def _t(sec):
    return np.arange(int(sec * C.SR)) / C.SR


def pluck(sec=SEC):
    out = np.zeros(int(sec * C.SR))
    for start in np.arange(0, sec - 0.5, 0.5):
        f0 = rng.choice([110, 147, 196, 247, 330])
        t = _t(0.5)
        note = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6)) * np.exp(-6 * t)
        i = int(start * C.SR)
        out[i:i + len(note)] += note
    return out


def sustained(sec=SEC):
    f0 = rng.choice([262, 330, 392, 523])
    t = _t(sec)
    return sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 3, 5, 7)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t))


def drums(sec=SEC):
    out = np.zeros(int(sec * C.SR))
    for start in np.arange(0, sec - 0.25, 0.25):
        t = _t(0.25)
        burst = rng.normal(size=len(t)) * np.exp(-25 * t)
        kick = np.sin(2 * np.pi * 60 * t) * np.exp(-15 * t)
        i = int(start * C.SR)
        out[i:i + len(t)] += burst + kick
    return out


GENERATORS = {"drums": drums, "guitar": pluck, "piano": sustained}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=60, help="number of clips")
    args = p.parse_args()

    names = list(GENERATORS)
    os.makedirs(os.path.join(args.out, "audio", "000"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "partitions"), exist_ok=True)
    with open(os.path.join(args.out, "class-map.json"), "w") as f:
        json.dump({n: i for i, n in enumerate(names)}, f)

    keys, rows = [], []
    for i in range(args.n):
        key = f"000{i:03d}_0"
        chosen = rng.choice(names, size=rng.integers(1, 3), replace=False)
        y = sum(GENERATORS[n]() for n in chosen) + 0.02 * rng.normal(size=int(SEC * C.SR))
        y = (y / (np.max(np.abs(y)) + 1e-9) * 0.8).astype(np.float32)
        sf.write(os.path.join(args.out, "audio", "000", key + ".wav"), y, C.SR)
        keys.append(key)
        rows += [(key, n, 1.0 if n in chosen else 0.0, 3) for n in names]

    with open(os.path.join(args.out, "openmic-2018-aggregated-labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_key", "instrument", "relevance", "num_responses"])
        w.writerows(rows)
    cut = int(0.75 * len(keys))
    for name, part in (("split01_train.csv", keys[:cut]), ("split01_test.csv", keys[cut:])):
        with open(os.path.join(args.out, "partitions", name), "w") as f:
            f.write("\n".join(part) + "\n")
    print(f"Synthetic dataset ({args.n} clips, classes {names}) created in {args.out}")


if __name__ == "__main__":
    main()
