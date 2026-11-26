import argparse
import hashlib
import json
import os

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score

import config as C
from dataset import build_arrays, load_openmic, make_ds, split_train_val
from model import build_model


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, key in enumerate(("loss", "auc")):
        ax[i].plot(history.history[key], label="train")
        ax[i].plot(history.history["val_" + key], label="val")
        ax[i].set_title(key.upper() if key == "auc" else "Loss")
        ax[i].set_xlabel("epoch")
        ax[i].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def load_or_build(train_keys, val_keys, audio, labels, out_dir, use_cache=True):
    params = [C.SR, C.SEG_SECONDS, C.N_FFT, C.HOP_LENGTH, C.N_MELS, C.FMIN, C.FMAX,
              C.MAX_SEGMENTS_PER_FILE, C.LABEL_THRESHOLD]
    sig = hashlib.md5(json.dumps([train_keys, val_keys, params]).encode()).hexdigest()
    path = os.path.join(out_dir, "features_cache.npz")
    if use_cache and os.path.exists(path):
        try:
            z = np.load(path)
            if str(z["sig"]) == sig:
                print("Using cached features.")
                return tuple(z[k] for k in ("Xtr", "Ytr", "Mtr", "Xva", "Yva", "Mva"))
        except Exception:
            pass
    tr = build_arrays(train_keys, audio, labels)
    va = build_arrays(val_keys, audio, labels)
    if use_cache:
        np.savez(path, sig=sig, Xtr=tr[0], Ytr=tr[1], Mtr=tr[2], Xva=va[0], Yva=va[1], Mva=va[2])
    return tr + va


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=C.DATA_DIR, help="folder with the extracted OpenMIC-2018 dataset")
    p.add_argument("--out_dir", default="models")
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--batch_size", type=int, default=C.BATCH_SIZE)
    p.add_argument("--limit", type=int, default=0, help="use only the first N training clips (quick test)")
    p.add_argument("--no_cache", action="store_true", help="recompute features")
    args = p.parse_args()

    keras.utils.set_random_seed(C.SEED)
    os.makedirs(args.out_dir, exist_ok=True)

    classes, audio, labels, train_keys, test_keys = load_openmic(args.data_dir)
    if args.limit:
        train_keys = train_keys[:args.limit]
    tr_keys, va_keys = split_train_val(train_keys)
    print(f"Instruments ({len(classes)}): {classes}")
    print(f"Clips: train={len(tr_keys)}  val={len(va_keys)}  test={len(test_keys)} (test is not used here)")

    Xtr, Ytr, Mtr, Xva, Yva, Mva = load_or_build(tr_keys, va_keys, audio, labels, args.out_dir, not args.no_cache)
    print(f"Windows: train={len(Xtr)}  val={len(Xva)}  shape={Xtr.shape[1:]}")

    with open(os.path.join(args.out_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    with open(os.path.join(args.out_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"train": tr_keys, "val": va_keys}, f)

    train_ds = make_ds(Xtr, Ytr, Mtr, training=True, batch_size=args.batch_size)
    val_ds = make_ds(Xva, Yva, Mva, training=False, batch_size=args.batch_size)

    model = build_model(Xtr.shape[1:] + (1,), len(classes))
    model.summary()

    best_path = os.path.join(args.out_dir, "instrument_cnn.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_auc", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks,
                        verbose=2)
    plot_history(history, os.path.join(args.out_dir, "history.png"))

    probs = model.predict(val_ds, verbose=0)
    lines = ["Validation ROC AUC per instrument (3 s windows, annotated entries only)", "",
             f"{'Instrument':<20}{'AUC':>6}{'Pos':>6}{'Neg':>6}", "-" * 38]
    aucs = []
    for j, c in enumerate(classes):
        sel = Mva[:, j] > 0
        y = Yva[sel, j]
        if 0 < y.sum() < len(y):
            a = roc_auc_score(y, probs[sel, j])
            aucs.append(a)
            lines.append(f"{c:<20}{a:>6.3f}{int(y.sum()):>6}{int(len(y) - y.sum()):>6}")
    lines += ["-" * 38, f"{'mean':<20}{np.mean(aucs):>6.3f}"]
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nModel saved to {best_path}. Next: py evaluate.py --model_dir {args.out_dir}")


if __name__ == "__main__":
    main()
