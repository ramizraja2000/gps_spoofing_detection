"""
generic_pipeline.py  --  CNN+LSTM classifier for ANY number of input features.

The number of features (10, 20, 1000, ...) is read from your data file. Nothing
is hardcoded to 13 x 8 = 104.

Your file (CSV or XLSX) needs:
  * one row per time step, in time order
  * N numeric feature columns (any N)
  * one label column with integer classes 0..K-1  (needed for train/test metrics)

Commands
--------
  # train + test (saves model, scaler, metadata, report into --out)
  python generic_pipeline.py train  --data mydata.csv --label Output --out run1

  # test a saved model on another labelled file
  python generic_pipeline.py test   --data other.csv  --label Output --out run1

  # one input -> prediction (uses the LAST seq_len rows of the file)
  python generic_pipeline.py predict --data newrows.csv --out run1

Useful options: --features colA colB ... (default: every numeric column except
the label / --drop columns), --seq-len 10, --stride 1, --epochs 50.
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import MinMaxScaler

# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------

def read_table(path):
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def pick_features(df, label, features, drop):
    if features:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns not found: {missing[:10]}")
        return list(features)
    skip = set(drop or [])
    if label:
        skip.add(label)
    cols = []
    for c in df.columns:
        if c in skip:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() > 0.9:  # mostly numeric -> use as feature
            cols.append(c)
    if not cols:
        raise ValueError("No numeric feature columns found.")
    return cols


def clean(df, feat_cols, label):
    """Numeric-coerce, drop bad rows. Keeps the ORIGINAL row index so windows
    never silently span a removed row."""
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    X = X.replace([np.inf, -np.inf], np.nan)
    if label:
        y = pd.to_numeric(df[label], errors="coerce")
        ok = X.notna().all(axis=1) & y.notna()
        return X[ok], y[ok].astype(int)
    ok = X.notna().all(axis=1)
    return X[ok], None


def make_windows(X, y, orig_idx, seq_len, stride):
    """Sliding windows inside one block. A window is kept only if its rows were
    consecutive in the original file. Label = label at the LAST time step."""
    xs, ys = [], []
    for s in range(0, len(X) - seq_len + 1, stride):
        e = s + seq_len
        if orig_idx[e - 1] - orig_idx[s] != seq_len - 1:
            continue
        xs.append(X[s:e])
        if y is not None:
            ys.append(y[e - 1])
    if not xs:
        return np.empty((0, seq_len, X.shape[1]), np.float32), np.empty((0,), np.int32)
    return np.asarray(xs, np.float32), (np.asarray(ys, np.int32) if y is not None else None)


# ----------------------------------------------------------------------------
# Blocked split (train / val / test come from DIFFERENT stretches of time)
# ----------------------------------------------------------------------------
PATTERN = ["train", "train", "test", "train", "train",
           "val", "train", "train", "test", "train"]  # 70 / 10 / 20


def blocked_split(n_rows, n_blocks, gap):
    """Cut the timeline into n_blocks contiguous blocks and give each to one
    split. `gap` rows are dropped at each block edge (>= seq_len) so no window
    can touch a neighbouring block."""
    edges = np.linspace(0, n_rows, n_blocks + 1).astype(int)
    out = {"train": [], "val": [], "test": []}
    for b in range(n_blocks):
        s, e = edges[b] + gap // 2, edges[b + 1] - gap // 2
        if e > s:
            out[PATTERN[b % len(PATTERN)]].append((s, e))
    return out


# ----------------------------------------------------------------------------
# Model (same architecture as yours; input width comes from the data)
# ----------------------------------------------------------------------------

def build_model(seq_len, num_features, num_classes, lr=1e-3, dropout=0.3):
    import tensorflow as tf
    from tensorflow.keras import layers as L

    inp = L.Input(shape=(seq_len, num_features), name="input_sequence")
    x = L.Conv1D(32, 3, activation="relu", padding="same")(inp)
    x = L.BatchNormalization()(x)
    x = L.MaxPooling1D(2)(x)
    x = L.Dropout(dropout)(x)
    x = L.Conv1D(64, 3, activation="relu", padding="same")(x)
    x = L.BatchNormalization()(x)
    x = L.Dropout(dropout)(x)
    x = L.LSTM(64, unroll=True)(x)
    x = L.Dropout(dropout)(x)
    x = L.Dense(32, activation="relu")(x)
    x = L.Dropout(dropout)(x)
    out = L.Dense(num_classes, activation="softmax", name="class_output")(x)
    m = tf.keras.Model(inp, out, name=f"CNN_LSTM_{num_features}features")
    m.compile(optimizer=tf.keras.optimizers.Adam(lr),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              metrics=["accuracy"])
    return m


def class_weights(y, num_classes, cap=5.0):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    w = np.ones(num_classes)
    present = counts > 0
    w[present] = len(y) / (present.sum() * counts[present])
    return np.minimum(w, cap)


# ----------------------------------------------------------------------------
# Prepare / train / test / predict
# ----------------------------------------------------------------------------

def prepare(args):
    df = read_table(args.data)
    feat_cols = pick_features(df, args.label, args.features, args.drop)
    X, y = clean(df, feat_cols, args.label)
    print(f"[data] {len(df)} rows -> {len(X)} usable | {len(feat_cols)} features")
    if len(feat_cols) >= 500:
        print("[data] NOTE: >=500 features -> windows are large; "
              "use --stride 5 (or more) if you run out of memory.")

    Xv, yv, idx = X.values, y.values, X.index.values
    gap = max(args.gap, args.seq_len)
    split = blocked_split(len(Xv), args.n_blocks, gap)

    # scaler fitted ONLY on training rows, in float64
    train_rows = np.concatenate([np.arange(s, e) for s, e in split["train"]])
    scaler = MinMaxScaler().fit(Xv[train_rows])
    Xs = scaler.transform(Xv)
    Xs = np.clip(Xs, -1.0, 2.0)  # keep unseen-range values from exploding

    data = {}
    for name, segs in split.items():
        xs, ys = [], []
        for s, e in segs:
            xw, yw = make_windows(Xs[s:e], yv[s:e], idx[s:e], args.seq_len, args.stride)
            if len(xw):
                xs.append(xw), ys.append(yw)
        data[name] = (np.concatenate(xs), np.concatenate(ys)) if xs else (None, None)
        n = 0 if data[name][0] is None else len(data[name][0])
        counts = np.bincount(data[name][1]).tolist() if n else []
        print(f"[split] {name}: {n} windows, class counts={counts}")
    num_classes = int(yv.max()) + 1
    return data, scaler, feat_cols, num_classes


def evaluate(model, X, y, num_classes, title, out_dir=None):
    proba = model.predict(X, batch_size=128, verbose=0)
    pred = proba.argmax(1)
    labels = list(range(num_classes))
    acc = float((pred == y).mean())
    rep = classification_report(y, pred, labels=labels,
                                target_names=[f"Class {c}" for c in labels],
                                zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    print(f"\n=== {title} ===\nAccuracy: {acc:.4f}\n{rep}\nConfusion matrix (rows=actual):\n{cm}")
    if out_dir:
        with open(os.path.join(out_dir, f"{title.lower().replace(' ', '_')}_report.txt"), "w") as f:
            f.write(f"Accuracy: {acc:.6f}\n\n{rep}\nConfusion matrix (rows=actual):\n{cm}\n")
        with open(os.path.join(out_dir, f"{title.lower().replace(' ', '_')}_metrics.json"), "w") as f:
            json.dump({"accuracy": acc, "confusion_matrix": cm.tolist()}, f, indent=2)
    return acc


def cmd_train(args):
    import tensorflow as tf
    os.makedirs(args.out, exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    data, scaler, feat_cols, K = prepare(args)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data["train"], data["val"], data["test"]
    if Xtr is None or Xva is None:
        raise SystemExit("Train or validation split is empty - not enough rows. "
                         "Reduce --n-blocks or --gap.")

    model = build_model(args.seq_len, len(feat_cols), K)
    ckpt = os.path.join(args.out, "model.keras")
    cb = [tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True)]
    w = class_weights(ytr, K)[ytr]
    model.fit(Xtr, tf.keras.utils.to_categorical(ytr, K), sample_weight=w,
              validation_data=(Xva, tf.keras.utils.to_categorical(yva, K)),
              epochs=args.epochs, batch_size=args.batch, callbacks=cb, verbose=2)

    joblib.dump(scaler, os.path.join(args.out, "scaler.joblib"))
    meta = {"feature_names": feat_cols, "num_features": len(feat_cols),
            "seq_len": args.seq_len, "num_classes": K,
            "scaler_min": scaler.data_min_.tolist(),
            "scaler_scale": scaler.scale_.tolist()}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    best = tf.keras.models.load_model(ckpt)
    if Xte is not None:
        evaluate(best, Xte, yte, K, "Held-out TEST", args.out)
    else:
        print("[warn] test split is empty.")
    print(f"\n[done] saved model, scaler, meta, reports in: {args.out}")


def load_run(out):
    import tensorflow as tf
    meta = json.load(open(os.path.join(out, "meta.json")))
    scaler = joblib.load(os.path.join(out, "scaler.joblib"))
    model = tf.keras.models.load_model(os.path.join(out, "model.keras"))
    return model, scaler, meta


def to_scaled_rows(df, meta, scaler, label=None):
    cols = meta["feature_names"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"This file lacks {len(missing)} of the {len(cols)} features the "
                         f"model was trained on, e.g. {missing[:5]}. "
                         "A trained model needs the SAME features it was trained with.")
    X, y = clean(df, cols, label)
    return np.clip(scaler.transform(X.values), -1.0, 2.0), (y.values if y is not None else None), X.index.values


def cmd_test(args):
    model, scaler, meta = load_run(args.out)
    df = read_table(args.data)
    Xs, y, idx = to_scaled_rows(df, meta, scaler, args.label)
    Xw, yw = make_windows(Xs, y, idx, meta["seq_len"], args.stride)
    if not len(Xw):
        raise SystemExit("No complete windows in this file.")
    evaluate(model, Xw, yw, meta["num_classes"], "Test on new file", args.out)


def cmd_predict(args):
    model, scaler, meta = load_run(args.out)
    df = read_table(args.data)
    Xs, _, _ = to_scaled_rows(df, meta, scaler, None)
    L = meta["seq_len"]
    if len(Xs) < L:
        if not args.repeat_pad:
            raise SystemExit(f"Need at least {L} rows (the model looks at {L} consecutive "
                             f"time steps); got {len(Xs)}. Add --repeat-pad to repeat the "
                             "first row (less reliable).")
        Xs = np.vstack([np.repeat(Xs[:1], L - len(Xs), axis=0), Xs])
    window = Xs[-L:][None].astype(np.float32)
    p = model.predict(window, verbose=0)[0]
    print(f"Predicted class: {int(p.argmax())}")
    print("Probabilities:", {f"class {i}": round(float(v), 4) for i, v in enumerate(p)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("mode", choices=["train", "test", "predict"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="run")
    ap.add_argument("--label", default="Output")
    ap.add_argument("--features", nargs="*")
    ap.add_argument("--drop", nargs="*", default=[], help="columns to exclude (e.g. timestamps)")
    ap.add_argument("--seq-len", type=int, default=10)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n-blocks", type=int, default=20)
    ap.add_argument("--gap", type=int, default=20)
    ap.add_argument("--repeat-pad", action="store_true")
    args = ap.parse_args()
    {"train": cmd_train, "test": cmd_test, "predict": cmd_predict}[args.mode](args)


if __name__ == "__main__":
    main()
