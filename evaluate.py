"""Evaluate the combined model (CNN + YAMNet classifier) on the official OpenMIC-2018 test split.

Per-instrument thresholds are chosen on the validation clips (held out from training) to
maximize F-beta (beta = THRESHOLD_BETA < 1 favors precision, i.e. fewer false detections),
then applied unchanged to the test clips, so the test scores are unbiased. Only annotated
(clip, instrument) pairs are scored. The CNN alone and the YAMNet classifier alone are
reported as well, for comparison.
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

import config as C
from dataset import load_openmic
from recognizer import Recognizer

GRID = np.round(np.arange(0.02, 0.96, 0.02), 2)


def prf(y, pred):
    return prf_counts(int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum()))


def prf_counts(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, fp, fn


def best_threshold(y, s, beta=1.0):
    """Threshold that maximizes F-beta on (y, s)."""
    def fbeta(t):
        p, r = prf(y, s >= t)[:2]
        return (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0
    return float(max(GRID, key=lambda t: (fbeta(t), t)))


def clip_scores(rec, keys, audio, desc):
    """Mean block score per clip for both components -> (CNN, YAMNet or None)."""
    Sc, Sy = [], []
    with ThreadPoolExecutor(8) as ex:
        for prepared in tqdm(ex.map(lambda k: rec.prepare(audio[k]), keys), total=len(keys), desc=desc):
            Pc, Py, _, _ = rec.component_scores(prepared)
            Sc.append(Pc.mean(0))
            Sy.append(Py.mean(0) if Py is not None else Pc.mean(0) * np.nan)
    Sy = np.array(Sy)
    return np.array(Sc), (None if np.isnan(Sy).all() else Sy)


def load_or_compute(rec, val_keys, test_keys, audio, args):
    paths = [os.path.join(args.model_dir, n) for n in ("instrument_cnn.keras", "yamnet_head.keras")]
    stamp = [(os.path.getmtime(p), os.path.getsize(p)) if os.path.exists(p) else None for p in paths]
    sig = json.dumps([stamp, rec.hop, rec.block_s, val_keys, test_keys])
    path = os.path.join(args.model_dir, "eval_cache.npz")
    if not args.recompute and os.path.exists(path):
        z = np.load(path)
        if str(z["sig"]) == sig:
            print(f"Using cached clip scores ({path}). Use --recompute after retraining.")
            get = lambda k: z[k] if k in z.files else None
            return get("Sc_val"), get("Sy_val"), get("Sc_test"), get("Sy_test")
    Sc_val, Sy_val = clip_scores(rec, val_keys, audio, "validation")
    Sc_test, Sy_test = clip_scores(rec, test_keys, audio, "test")
    arrays = {"Sc_val": Sc_val, "Sc_test": Sc_test}
    if Sy_val is not None:
        arrays.update(Sy_val=Sy_val, Sy_test=Sy_test)
    np.savez(path, sig=sig, **arrays)
    return Sc_val, Sy_val, Sc_test, Sy_test


def evaluate(Sv, St, Yv, Mv, Yt, Mt, beta):
    """Thresholds from validation, scores on test -> (summary dict, per-instrument rows, thresholds)."""
    rows, ths, tot = [], [], np.zeros(3, int)
    for j in range(Yv.shape[1]):
        th = best_threshold(Yv[Mv[:, j], j], Sv[Mv[:, j], j], beta) if Mv[:, j].any() else 0.5
        ths.append(th)
        y, s = Yt[Mt[:, j], j], St[Mt[:, j], j]
        p, r, f, tp, fp, fn = prf(y, s >= th)
        tot += (tp, fp, fn)
        both = 0 < y.sum() < len(y)
        rows.append((th, p, r, f, roc_auc_score(y, s) if both else np.nan,
                     average_precision_score(y, s) if both else np.nan, int(y.sum()), int(len(y) - y.sum())))
    R = np.array(rows, dtype=float)
    mp, mr, mf = prf_counts(*tot)[:3]
    summary = {"macro_f1": float(np.mean(R[:, 3])), "micro_precision": float(mp), "micro_recall": float(mr),
               "micro_f1": float(mf), "macro_auc": float(np.nanmean(R[:, 4])), "macro_ap": float(np.nanmean(R[:, 5]))}
    return summary, rows, ths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=C.DATA_DIR)
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--beta", type=float, default=C.THRESHOLD_BETA,
                    help="thresholds maximize F-beta on validation; < 1 favors precision")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N test clips (quick test)")
    ap.add_argument("--recompute", action="store_true", help="recompute clip scores (ignore the cache)")
    args = ap.parse_args()

    rec = Recognizer(args.model_dir)
    classes = rec.classes
    with open(os.path.join(args.model_dir, "split.json"), encoding="utf-8") as f:
        val_keys = json.load(f)["val"]
    _, audio, labels, _, test_keys = load_openmic(args.data_dir)
    if args.limit:
        test_keys = test_keys[:args.limit]
    print(f"Validation clips: {len(val_keys)} | test clips: {len(test_keys)} | "
          f"YAMNet classifier: {'yes' if rec.head is not None else 'not found, CNN only'}")

    Sc_val, Sy_val, Sc_test, Sy_test = load_or_compute(rec, val_keys, test_keys, audio, args)
    stack = lambda ks, i: np.stack([labels[k][i] for k in ks]) > 0
    Yv, Mv, Yt, Mt = stack(val_keys, 0), stack(val_keys, 1), stack(test_keys, 0), stack(test_keys, 1)

    variants = [("CNN only", Sc_val, Sc_test)]
    if Sy_val is not None:
        variants += [("YAMNet classifier only", Sy_val, Sy_test),
                     (f"combined ({rec.cnn_weight:.1f} CNN + {1 - rec.cnn_weight:.1f} YAMNet)",
                      rec.combine(Sc_val, Sy_val), rec.combine(Sc_test, Sy_test))]
    head = f"{'Model':<34}{'macro F1':>9}{'Prec':>6}{'Rec':>6}{'micro F1':>9}{'AUC':>6}{'AP':>6}"
    lines = [f"OpenMIC-2018 test split: {len(test_keys)} clips. Thresholds maximize F{args.beta:g} on the "
             f"{len(val_keys)} validation clips;", "scores are on the unseen test clips, annotated "
             "(clip, instrument) pairs only.", "", head, "-" * len(head)]
    for name, Sv, St in variants:
        summary, rows, ths = evaluate(Sv, St, Yv, Mv, Yt, Mt, args.beta)
        s = summary
        lines.append(f"{name:<34}{s['macro_f1']:>9.3f}{s['micro_precision']:>6.2f}{s['micro_recall']:>6.2f}"
                     f"{s['micro_f1']:>9.3f}{s['macro_auc']:>6.3f}{s['macro_ap']:>6.3f}")

    ph = f"{'Instrument':<19}{'Thr':>5}{'Prec':>6}{'Rec':>6}{'F1':>6}{'AUC':>6}{'AP':>6}{'Pos':>5}{'Neg':>5}"
    lines += ["", f"Per instrument, {variants[-1][0]}:", "", ph, "-" * len(ph)]
    for c, (th, p, r, f, auc, ap_, pos, neg) in zip(classes, rows):
        lines.append(f"{c:<19}{th:>5.2f}{p:>6.2f}{r:>6.2f}{f:>6.2f}{auc:>6.2f}{ap_:>6.2f}{pos:>5}{neg:>5}")
    lines += ["", "Thr = threshold, Prec/Rec = precision/recall, AUC = ROC AUC, AP = average precision,",
              "Pos/Neg = annotated test clips with / without the instrument."]

    rules = {"thresholds": dict(zip(classes, ths)), "beta": args.beta, "cnn_weight": rec.cnn_weight,
             "hop": rec.hop, "block_seconds": rec.block_s, "classes": classes, "test": summary}
    with open(os.path.join(args.model_dir, "decision_rules.json"), "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(args.model_dir, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nSaved {os.path.join(args.model_dir, 'test_report.txt')} and decision_rules.json")


if __name__ == "__main__":
    main()
