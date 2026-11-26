"""Train the classifier on top of YAMNet embeddings (second half of the combined model).

Uses the same train/validation clips as train.py. Targets are the OpenMIC relevance values
("soft labels", 0-1) of the annotated instruments; unannotated instruments are masked out.
Pooled embeddings are cached in models/yamnet_features.npz, so retraining takes about a minute.
"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import keras
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import config as C
from dataset import load_openmic, split_train_val
from features import load_audio
from yamnet import build_head, frame_embeddings, load_yamnet, pool, to_yamnet_rate


def pooled_features(keys, audio, out_dir, use_cache=True):
    sig = hashlib.md5(json.dumps([keys, C.YAMNET_SR, C.SR]).encode()).hexdigest()
    path = os.path.join(out_dir, "yamnet_features.npz")
    if use_cache and os.path.exists(path):
        z = np.load(path)
        if str(z["sig"]) == sig:
            print("Using cached YAMNet features.")
            return z["X"]
    yamnet = load_yamnet()
    X = np.zeros((len(keys), 2048), np.float32)
    with ThreadPoolExecutor(8) as ex:
        waves = ex.map(lambda k: to_yamnet_rate(load_audio(audio[k])), keys)
        for i, w in enumerate(tqdm(waves, total=len(keys), desc="YAMNet embeddings")):
            X[i] = pool(frame_embeddings(yamnet, w))
    np.savez(path, sig=sig, X=X)
    return X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=C.DATA_DIR)
    p.add_argument("--out_dir", default="models")
    p.add_argument("--limit", type=int, default=0, help="use only the first N training clips (quick test)")
    p.add_argument("--no_cache", action="store_true", help="recompute the YAMNet features")
    args = p.parse_args()

    keras.utils.set_random_seed(C.SEED)
    classes, audio, labels, train_keys, _ = load_openmic(args.data_dir)
    if args.limit:
        train_keys = train_keys[:args.limit]
    tr_keys, va_keys = split_train_val(train_keys)
    print(f"Clips: train={len(tr_keys)}  val={len(va_keys)}")

    X = pooled_features(tr_keys + va_keys, audio, args.out_dir, not args.no_cache)
    Xtr, Xva = X[:len(tr_keys)], X[len(tr_keys):]
    stack = lambda ks, i: np.stack([labels[k][i] for k in ks])
    Mtr, Yva, Mva = stack(tr_keys, 1), stack(va_keys, 0), stack(va_keys, 1)
    soft_tr = stack(tr_keys, 2) * Mtr

    model = build_head(Xtr.mean(0), Xtr.var(0) + 1e-6, len(classes))
    model.fit(Xtr, np.concatenate([soft_tr, Mtr], 1), validation_data=(Xva, np.concatenate([Yva, Mva], 1)),
              epochs=200, batch_size=64, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=15,
                                                       restore_best_weights=True)])
    path = os.path.join(args.out_dir, "yamnet_head.keras")
    model.save(path)

    probs = model.predict(Xva, verbose=0)
    lines = ["YAMNet classifier: validation ROC AUC per instrument (10 s clips, annotated entries only)", "",
             f"{'Instrument':<20}{'AUC':>6}", "-" * 26]
    aucs = []
    for j, c in enumerate(classes):
        sel = Mva[:, j] > 0
        if 0 < Yva[sel, j].sum() < sel.sum():
            aucs.append(roc_auc_score(Yva[sel, j], probs[sel, j]))
            lines.append(f"{c:<20}{aucs[-1]:>6.3f}")
    lines += ["-" * 26, f"{'mean':<20}{np.mean(aucs):>6.3f}"]
    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out_dir, "report_yamnet.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved {path}. Next: py evaluate.py")


if __name__ == "__main__":
    main()
