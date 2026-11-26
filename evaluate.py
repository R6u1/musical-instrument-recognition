"""Evaluate the model on the official OpenMIC-2018 test split.

Per-instrument decision thresholds are tuned on the validation clips (held out from training
by train.py) and then applied unchanged to the test clips, so the test scores are unbiased.
Only annotated (clip, instrument) pairs are scored.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import keras
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

import config as C
from dataset import load_openmic
from features import file_windows

GRID = np.round(np.arange(0.02, 0.96, 0.02), 2)


def clip_scores(keys, audio, model, hop, desc):
    """Mean window probability per clip -> array (n_clips, n_classes)."""
    out = np.zeros((len(keys), model.output_shape[-1]), np.float32)
    with ThreadPoolExecutor(8) as ex:
        feats = ex.map(lambda k: file_windows(audio[k], hop)[0], keys)
        for i, x in enumerate(tqdm(feats, total=len(keys), desc=desc)):
            out[i] = model(x, training=False).numpy().mean(0)
    return out


def load_or_compute(name, keys, audio, args, model_path):
    sig = json.dumps([os.path.getmtime(model_path), os.path.getsize(model_path), args.hop, keys])
    path = os.path.join(args.model_dir, f"{name}_scores.npz")
    if not args.recompute and os.path.exists(path):
        z = np.load(path)
        if str(z["sig"]) == sig:
            print(f"Using cached {name} scores ({path}).")
            return z["S"]
    model = keras.models.load_model(model_path, compile=False)
    S = clip_scores(keys, audio, model, args.hop, name)
    np.savez(path, sig=sig, S=S)
    return S


def prf(y, pred):
    return prf_counts(int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum()))


def prf_counts(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, fp, fn


def best_threshold(y, s):
    scores = [(prf(y, s >= t)[2], -t) for t in GRID]
    return float(-max(scores)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=C.DATA_DIR)
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--hop", type=float, default=C.HOP_SECONDS_PREDICT)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N test clips (quick test)")
    ap.add_argument("--recompute", action="store_true", help="recompute scores (ignore the cache)")
    args = ap.parse_args()

    model_path = os.path.join(args.model_dir, "instrument_cnn.keras")
    with open(os.path.join(args.model_dir, "labels.json"), encoding="utf-8") as f:
        classes = json.load(f)
    with open(os.path.join(args.model_dir, "split.json"), encoding="utf-8") as f:
        val_keys = json.load(f)["val"]
    _, audio, labels, _, test_keys = load_openmic(args.data_dir)
    if args.limit:
        test_keys = test_keys[:args.limit]
    print(f"Validation clips: {len(val_keys)} | test clips: {len(test_keys)}")

    Sv = load_or_compute("val", val_keys, audio, args, model_path)
    St = load_or_compute("test", test_keys, audio, args, model_path)
    Yv = np.stack([labels[k][0] for k in val_keys]) > 0
    Mv = np.stack([labels[k][1] for k in val_keys]) > 0
    Yt = np.stack([labels[k][0] for k in test_keys]) > 0
    Mt = np.stack([labels[k][1] for k in test_keys]) > 0

    head = f"{'Instrument':<19}{'Thr':>5}{'Prec':>6}{'Rec':>6}{'F1':>6}{'F1@0.5':>8}{'AUC':>6}{'AP':>6}{'Pos':>5}{'Neg':>5}"
    lines = [f"OpenMIC-2018 test split: {len(test_keys)} clips, hop={args.hop}s, clip score = mean over windows.",
             "Thresholds tuned on the validation clips; scores below are on the unseen test clips,",
             "using only the (clip, instrument) pairs that were annotated.", "", head, "-" * len(head)]
    thresholds, rows = {}, []
    tot = np.zeros(3, int)
    tot05 = np.zeros(3, int)
    for j, c in enumerate(classes):
        th = best_threshold(Yv[Mv[:, j], j], Sv[Mv[:, j], j]) if Mv[:, j].any() else 0.5
        thresholds[c] = th
        y, s = Yt[Mt[:, j], j], St[Mt[:, j], j]
        if len(y) == 0:
            continue
        p, r, f, tp, fp, fn = prf(y, s >= th)
        f05 = prf(y, s >= 0.5)
        tot += (tp, fp, fn)
        tot05 += f05[3:]
        both = 0 < y.sum() < len(y)
        auc = roc_auc_score(y, s) if both else float("nan")
        ap_ = average_precision_score(y, s) if both else float("nan")
        rows.append((f, f05[2], auc, ap_))
        lines.append(f"{c:<19}{th:>5.2f}{p:>6.2f}{r:>6.2f}{f:>6.2f}{f05[2]:>8.2f}{auc:>6.2f}{ap_:>6.2f}"
                     f"{int(y.sum()):>5}{int(len(y) - y.sum()):>5}")

    R = np.array(rows)
    mp, mr, mf = prf_counts(*tot)[:3]
    mf05 = prf_counts(*tot05)[2]
    lines += ["-" * len(head),
              f"{'macro average':<19}{'':>5}{'':>6}{'':>6}{np.mean(R[:, 0]):>6.2f}{np.mean(R[:, 1]):>8.2f}"
              f"{np.nanmean(R[:, 2]):>6.2f}{np.nanmean(R[:, 3]):>6.2f}",
              f"{'micro average':<19}{'':>5}{mp:>6.2f}{mr:>6.2f}{mf:>6.2f}{mf05:>8.2f}",
              "", "Thr = tuned threshold, F1@0.5 = F1 with a fixed 0.5 threshold, "
                  "AP = average precision, Pos/Neg = annotated test clips."]

    rules = {"default_rule": "per_class", "aggregate": "mean", "hop": args.hop,
             "block_seconds": C.BLOCK_SECONDS, "classes": classes,
             "rules": {"per_class": {"thresholds": thresholds}},
             "test": {"macro_f1": float(np.mean(R[:, 0])), "micro_f1": float(mf),
                      "macro_auc": float(np.nanmean(R[:, 2]))}}
    with open(os.path.join(args.model_dir, "decision_rules.json"), "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)

    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(args.model_dir, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nSaved {os.path.join(args.model_dir, 'test_report.txt')} and decision_rules.json")


if __name__ == "__main__":
    main()
