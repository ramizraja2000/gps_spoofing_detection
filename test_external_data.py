"""
test_external_data.py

Runs new labelled files (xlsx or csv) through your trained 8-channel
CNN+LSTM (outputs/models/cnn_lstm_all.keras) and prints per-channel accuracy
and a classification report.

Files must have the SAME layout as your training CSV: a 2-row header and 112
columns (8 channels x [13 receiver features + Output]). Anything else is
rejected up front with an explanation, because the model's 104 inputs cannot
be reconstructed from other column sets.

Usage:
    python test_external_data.py file1.xlsx file2.xlsx ...
    python test_external_data.py "data/*.xlsx" --sheet Balanced
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

import config


def read_table(path, sheet):
    if path.lower().endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(path)
        name = sheet if sheet in xl.sheet_names else xl.sheet_names[0]
        return xl.parse(name, header=[0, 1]), name
    return pd.read_csv(path, header=[0, 1]), None


def check_schema(df):
    """Return None if compatible, else a human-readable reason."""
    if df.shape[1] != 112:
        return (f"has {df.shape[1]} columns, model needs the 112-column layout "
                f"(8 channels x 14). Columns seen: "
                f"{[c[0] if isinstance(c, tuple) else c for c in df.columns][:8]}...")
    found = set(df.columns.get_level_values(1))
    missing = [c for c in config.CHANNELS if c not in found]
    if missing:
        return f"second header row lacks channels {missing}"
    return None


def split_xy(df):
    expected = config.FEATURE_GROUPS + ["Output"]
    xs, ys = [], {}
    for ch in config.CHANNELS:
        block = df.loc[:, df.columns.get_level_values(1) == ch].copy()
        block.columns = expected
        x = block[config.FEATURE_GROUPS].apply(pd.to_numeric, errors="coerce")
        x.columns = [f"{ch}_{f}" for f in config.FEATURE_GROUPS]
        xs.append(x)
        ys[ch] = pd.to_numeric(block["Output"], errors="coerce")
    X = pd.concat(xs, axis=1)
    Y = pd.DataFrame(ys, index=X.index)
    ok = np.isfinite(X).all(axis=1) & Y.notna().all(axis=1)
    return X[ok].astype(np.float32), Y[ok].astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--sheet", default="Balanced")
    args = ap.parse_args()

    paths = sorted({p for pat in args.files for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("No files matched.")

    # ---- 1. schema check BEFORE loading TensorFlow / the model ----
    usable = []
    for p in paths:
        df, sheet = read_table(p, args.sheet)
        reason = check_schema(df)
        if reason:
            print(f"[skip] {os.path.basename(p)}: {reason}")
        else:
            usable.append((p, df))
    if not usable:
        raise SystemExit("\nNo file is compatible with the model's input format. "
                         "Nothing to test.")

    # ---- 2. model + the SAME scaler used in training ----
    from tensorflow.keras.models import load_model
    from sklearn.metrics import accuracy_score, classification_report
    from grouped_split_preprocessing import prepare_data_grouped, build_windows_from_segments

    model = load_model(os.path.join(config.MODEL_DIR, f"cnn_lstm_{config.TARGET_CHANNEL}.keras"))
    scaler = prepare_data_grouped()["scaler"]   # refits deterministically on train rows

    # ---- 3. evaluate each file ----
    all_true, all_pred = [], []
    for p, df in usable:
        X, Y = split_xy(df)
        Xs = scaler.transform(X.values).astype(np.float32)
        Xw, Yw = build_windows_from_segments(Xs, Y.values, [(0, len(Xs))],
                                             config.SEQUENCE_LENGTH, config.STRIDE)
        out = model.predict(Xw, batch_size=config.BATCH_SIZE, verbose=0)
        if not isinstance(out, dict):
            out = dict(zip(model.output_names, out))
        pred = np.stack([out[f"{ch}_output"].argmax(1) for ch in config.CHANNELS], axis=1)
        all_true.append(Yw); all_pred.append(pred)

        print(f"\n=== {os.path.basename(p)}  ({len(Xw)} windows) ===")
        for i, ch in enumerate(config.CHANNELS):
            print(f"{ch}: accuracy {accuracy_score(Yw[:, i], pred[:, i]):.4f}")

    T, P = np.concatenate(all_true), np.concatenate(all_pred)
    print("\n=== COMBINED ===")
    for i, ch in enumerate(config.CHANNELS):
        print(f"\n[{ch}]")
        print(classification_report(T[:, i], P[:, i], labels=list(range(config.NUM_CLASSES)),
                                    zero_division=0))


if __name__ == "__main__":
    main()
