"""Train both parts of the combined model on the same OpenMIC-2018 train/validation clips.

1. CNN on log-Mel windows (several hours on a CPU)     -> models/instrument_cnn.keras
2. Attention classifier on YAMNet embeddings (minutes) -> models/yamnet_head.keras

Features are cached in the output folder, so later runs start training right away.
"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import config as C
from cnn import build_arrays, build_model, load_audio, make_ds
from dataset import load_openmic, split_train_val
from yamnet import average_models, build_head, embed, load_yamnet, pad_frames, to_yamnet_rate

YAMNET_HEADS = 3


def cached(path, parts, compute, use_cache):
    """Load arrays from an .npz cache if it was built from the same inputs, else compute and save them."""
    sig = hashlib.md5(json.dumps(parts).encode()).hexdigest()
    if use_cache and os.path.exists(path):
        try:
            z = np.load(path)
            if str(z["sig"]) == sig:
                print(f"Using cached features ({path}).")
                return {k: z[k] for k in z.files if k != "sig"}
        except Exception:
            pass
    arrays = compute()
    if use_cache:
        np.savez(path, sig=sig, **arrays)
    return arrays


def auc_report(title, classes, Y, M, probs, path):
    lines = [title, "", f"{'Instrument':<20}{'AUC':>6}{'Pos':>6}{'Neg':>6}", "-" * 38]
    aucs = []
    for j, c in enumerate(classes):
        y = Y[M[:, j] > 0, j]
        if 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, probs[M[:, j] > 0, j]))
            lines.append(f"{c:<20}{aucs[-1]:>6.3f}{int(y.sum()):>6}{int(len(y) - y.sum()):>6}")
    lines += ["-" * 38, f"{'mean':<20}{np.mean(aucs):>6.3f}"]
    report = "\n".join(lines)
    print("\n" + report)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report + "\n")


def train_cnn(args, classes, audio, labels, tr_keys, va_keys):
    params = [C.SR, C.SEG_SECONDS, C.N_FFT, C.HOP_LENGTH, C.N_MELS, C.FMIN, C.FMAX,
              C.MAX_SEGMENTS_PER_FILE, C.LABEL_THRESHOLD]
    names = ("Xtr", "Ytr", "Mtr", "Xva", "Yva", "Mva")
    d = cached(os.path.join(args.out_dir, "features_cache.npz"), [tr_keys, va_keys, params],
               lambda: dict(zip(names, build_arrays(tr_keys, audio, labels) + build_arrays(va_keys, audio, labels))),
               not args.no_cache)
    print(f"CNN windows: train={len(d['Xtr'])}  val={len(d['Xva'])}  shape={d['Xtr'].shape[1:]}")
    train_ds = make_ds(d["Xtr"], d["Ytr"], d["Mtr"], training=True, batch_size=args.batch_size)
    val_ds = make_ds(d["Xva"], d["Yva"], d["Mva"], training=False, batch_size=args.batch_size)

    model = build_model(d["Xtr"].shape[1:] + (1,), len(classes))
    path = os.path.join(args.out_dir, "instrument_cnn.keras")
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2, callbacks=[
        keras.callbacks.ModelCheckpoint(path, monitor="val_auc", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)])

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, key in zip(ax, ("loss", "auc")):
        a.plot(history.history[key], label="train")
        a.plot(history.history["val_" + key], label="val")
        a.set_title(key.upper() if key == "auc" else "Loss")
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "history.png"), dpi=120)
    plt.close(fig)

    auc_report("CNN: validation ROC AUC per instrument (3 s windows, annotated entries only)", classes,
               d["Yva"], d["Mva"], model.predict(val_ds, verbose=0), os.path.join(args.out_dir, "report.txt"))
    print(f"Saved {path}")


def train_yamnet(args, classes, audio, labels, tr_keys, va_keys):
    def compute():
        yamnet = load_yamnet()
        with ThreadPoolExecutor(8) as ex:
            waves = ex.map(lambda k: to_yamnet_rate(load_audio(audio[k])), tr_keys + va_keys)
            frames = [embed(yamnet, w) for w in tqdm(waves, total=len(tr_keys) + len(va_keys), desc="YAMNet")]
        X, M = pad_frames(frames, dtype=np.float16)
        return {"X": X, "M": M}

    d = cached(os.path.join(args.out_dir, "yamnet_frames.npz"), [tr_keys + va_keys, C.YAMNET_SR, C.SR],
               compute, not args.no_cache)
    n = len(tr_keys)
    Xtr, Xva = [d["X"][:n].astype(np.float32), d["M"][:n]], [d["X"][n:].astype(np.float32), d["M"][n:]]
    frames = Xtr[0][Xtr[1] > 0]
    stack = lambda ks, i: np.stack([labels[k][i] for k in ks])
    Mtr, Yva, Mva = stack(tr_keys, 1), stack(va_keys, 0), stack(va_keys, 1)
    target_tr = np.concatenate([stack(tr_keys, 2) * Mtr, Mtr], 1)  # soft labels: annotators' agreement

    heads = []
    for i in range(YAMNET_HEADS):
        keras.utils.set_random_seed(C.SEED + i)
        head = build_head(frames.mean(0), frames.var(0) + 1e-6, len(classes), name=f"attention_{i}")
        h = head.fit(Xtr, target_tr, validation_data=(Xva, np.concatenate([Yva, Mva], 1)), epochs=200,
                     batch_size=64, verbose=0, callbacks=[keras.callbacks.EarlyStopping(
                         monitor="val_auc", mode="max", patience=15, restore_best_weights=True)])
        print(f"YAMNet head {i + 1}/{YAMNET_HEADS}: best validation AUC {max(h.history['val_auc']):.4f}")
        heads.append(head)
    model = average_models(heads)
    path = os.path.join(args.out_dir, "yamnet_head.keras")
    model.save(path)
    auc_report(f"YAMNet classifier ({YAMNET_HEADS} heads averaged): validation ROC AUC per instrument "
               "(10 s clips, annotated entries only)", classes, Yva, Mva, model.predict(Xva, verbose=0),
               os.path.join(args.out_dir, "report_yamnet.txt"))
    print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=C.DATA_DIR, help="folder with the extracted OpenMIC-2018 dataset")
    p.add_argument("--out_dir", default="models")
    p.add_argument("--only", choices=["cnn", "yamnet"], help="train only one of the two models")
    p.add_argument("--epochs", type=int, default=C.EPOCHS, help="CNN epochs")
    p.add_argument("--batch_size", type=int, default=C.BATCH_SIZE, help="CNN batch size")
    p.add_argument("--limit", type=int, default=0, help="use only the first N training clips (quick test)")
    p.add_argument("--no_cache", action="store_true", help="recompute the features")
    args = p.parse_args()

    keras.utils.set_random_seed(C.SEED)
    os.makedirs(args.out_dir, exist_ok=True)
    classes, audio, labels, train_keys, test_keys = load_openmic(args.data_dir)
    if args.limit:
        train_keys = train_keys[:args.limit]
    tr_keys, va_keys = split_train_val(train_keys)
    print(f"Instruments ({len(classes)}): {classes}")
    print(f"Clips: train={len(tr_keys)}  val={len(va_keys)}  test={len(test_keys)} (test is not used here)")
    with open(os.path.join(args.out_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    with open(os.path.join(args.out_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"train": tr_keys, "val": va_keys}, f)

    if args.only != "yamnet":
        train_cnn(args, classes, audio, labels, tr_keys, va_keys)
    if args.only != "cnn":
        train_yamnet(args, classes, audio, labels, tr_keys, va_keys)
    print("\nNext: py evaluate.py --recompute")


if __name__ == "__main__":
    main()
