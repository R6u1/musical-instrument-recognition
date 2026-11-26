"""Train the attention classifier on top of YAMNet embeddings (second half of the combined model).

Uses the same train/validation clips as train.py. Targets are the OpenMIC relevance values
("soft labels", 0-1) of the annotated instruments; unannotated instruments are masked out.
Three heads are trained with different random seeds and averaged into models/yamnet_head.keras.
Frame embeddings are cached in models/yamnet_frames.npz, so retraining takes a few minutes.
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
from yamnet import average_models, build_head, frame_embeddings, load_yamnet, pad_frames, to_yamnet_rate

N_HEADS = 3


def clip_frames(keys, audio, out_dir, use_cache=True):
    """Padded YAMNet frame embeddings for each clip -> [frames (n, 21, 1024) float16, mask (n, 21)]."""
    sig = hashlib.md5(json.dumps([keys, C.YAMNET_SR, C.SR]).encode()).hexdigest()
    path = os.path.join(out_dir, "yamnet_frames.npz")
    if use_cache and os.path.exists(path):
        z = np.load(path)
        if str(z["sig"]) == sig:
            print("Using cached YAMNet frame embeddings.")
            return [z["X"], z["M"]]
    yamnet = load_yamnet()
    with ThreadPoolExecutor(8) as ex:
        waves = ex.map(lambda k: to_yamnet_rate(load_audio(audio[k])), keys)
        frames = [frame_embeddings(yamnet, w) for w in tqdm(waves, total=len(keys), desc="YAMNet embeddings")]
    X, M = pad_frames(frames, dtype=np.float16)
    np.savez(path, sig=sig, X=X, M=M)
    return [X, M]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=C.DATA_DIR)
    p.add_argument("--out_dir", default="models")
    p.add_argument("--limit", type=int, default=0, help="use only the first N training clips (quick test)")
    p.add_argument("--no_cache", action="store_true", help="recompute the YAMNet embeddings")
    args = p.parse_args()

    classes, audio, labels, train_keys, _ = load_openmic(args.data_dir)
    if args.limit:
        train_keys = train_keys[:args.limit]
    tr_keys, va_keys = split_train_val(train_keys)
    print(f"Clips: train={len(tr_keys)}  val={len(va_keys)}")

    X, M = clip_frames(tr_keys + va_keys, audio, args.out_dir, not args.no_cache)
    n = len(tr_keys)
    Xtr, Xva = [X[:n].astype(np.float32), M[:n]], [X[n:].astype(np.float32), M[n:]]
    valid = Xtr[0][Xtr[1] > 0]
    stack = lambda ks, i: np.stack([labels[k][i] for k in ks])
    Mtr, Yva, Mva = stack(tr_keys, 1), stack(va_keys, 0), stack(va_keys, 1)
    target_tr = np.concatenate([stack(tr_keys, 2) * Mtr, Mtr], 1)
    target_va = np.concatenate([Yva, Mva], 1)

    heads = []
    for i in range(N_HEADS):
        keras.utils.set_random_seed(C.SEED + i)
        head = build_head(valid.mean(0), valid.var(0) + 1e-6, len(classes), name=f"attention_{i}")
        h = head.fit(Xtr, target_tr, validation_data=(Xva, target_va), epochs=200, batch_size=64, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=15,
                                                              restore_best_weights=True)])
        print(f"Head {i + 1}/{N_HEADS}: best validation AUC {max(h.history['val_auc']):.4f} "
              f"after {len(h.history['val_auc'])} epochs")
        heads.append(head)
    model = average_models(heads)
    path = os.path.join(args.out_dir, "yamnet_head.keras")
    model.save(path)

    probs = model.predict(Xva, verbose=0)
    lines = [f"YAMNet attention classifier ({N_HEADS} heads averaged): validation ROC AUC per instrument",
             "(10 s clips, annotated entries only)", "", f"{'Instrument':<20}{'AUC':>6}", "-" * 26]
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
    print(f"\nSaved {path}. Next: py evaluate.py --recompute")


if __name__ == "__main__":
    main()
