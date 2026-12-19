"""Data loading, cleaning, chronological splitting, scaling and sequencing."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.utils import to_categorical

import config


def _read_multi_header(path):
    df = pd.read_csv(path, header=[0, 1])
    print(f"[data] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    if df.shape[1] != 112:
        raise ValueError(f"Expected 112 columns, found {df.shape[1]}.")
    return df


def load_multi_header_all(path):
    df = _read_multi_header(path)

    expected = config.FEATURE_GROUPS + ["Output"]
    x_parts = []
    y_parts = {}

    for ch in config.CHANNELS:
        mask = df.columns.get_level_values(1) == ch
        block = df.loc[:, mask].copy()

        if block.shape[1] != 14:
            raise ValueError(
                f"{ch}: expected 14 columns (13 features + Output), "
                f"found {block.shape[1]}"
            )

        block.columns = expected

        x = block[config.FEATURE_GROUPS].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(block["Output"], errors="coerce")

        x.columns = [f"{ch}_{f}" for f in config.FEATURE_GROUPS]
        x_parts.append(x)
        y_parts[ch] = y

        classes = sorted(y.dropna().unique().tolist())
        print(f"[data] {ch}: 13 features, labels={classes}")

    X = pd.concat(x_parts, axis=1)
    Y = pd.DataFrame(y_parts, index=X.index)

    return X, Y


def load_flat_dataset(path):
    df = pd.read_csv(path)
    X = df[config.FLAT_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[config.FLAT_LABEL_COLUMN], errors="coerce")
    return X, pd.DataFrame({"ch0": y})


def load_raw_dataset():
    if config.DATASET_FORMAT == "multi_header_8channel":
        if config.TARGET_CHANNEL != "all":
            raise ValueError(
                "This version is configured for TARGET_CHANNEL='all'. "
                "It preserves all 8 channel labels as 8 outputs."
            )
        return load_multi_header_all(config.DATASET_PATH)
    if config.DATASET_FORMAT == "flat_single_channel":
        return load_flat_dataset(config.DATASET_PATH)
    raise ValueError(f"Unknown DATASET_FORMAT: {config.DATASET_FORMAT}")


def clean_dataset(X, Y):
    combined = pd.concat([X, Y.add_prefix("__label_")], axis=1)
    before = len(combined)

    combined = combined.replace([np.inf, -np.inf], np.nan).dropna()

    after = len(combined)
    print(f"[data] Cleaning: {before} -> {after} rows; removed {before-after}")

    X_clean = combined[X.columns].astype(np.float32)
    Y_clean = combined[[f"__label_{ch}" for ch in Y.columns]].copy()
    Y_clean.columns = Y.columns
    Y_clean = Y_clean.astype(np.int32)

    # Ground truth must be one of the four dataset classes.
    bad = ~Y_clean.isin(range(config.NUM_CLASSES)).all(axis=1)
    if bad.any():
        raise ValueError(
            f"Found {int(bad.sum())} rows with labels outside "
            f"0..{config.NUM_CLASSES-1}."
        )

    return X_clean, Y_clean


def chronological_split(X, Y):
    n = len(X)
    test_start = int(n * (1.0 - config.TEST_SIZE))
    val_start = int(n * (1.0 - config.TEST_SIZE - config.VAL_SIZE))

    if val_start <= 0 or test_start <= val_start:
        raise ValueError("Invalid VAL_SIZE/TEST_SIZE configuration.")

    X_train, X_val, X_test = (
        X.iloc[:val_start].copy(),
        X.iloc[val_start:test_start].copy(),
        X.iloc[test_start:].copy(),
    )
    Y_train, Y_val, Y_test = (
        Y.iloc[:val_start].copy(),
        Y.iloc[val_start:test_start].copy(),
        Y.iloc[test_start:].copy(),
    )

    print(
        f"[data] Chronological split: "
        f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
    )
    return X_train, X_val, X_test, Y_train, Y_val, Y_test


def build_sequences(X, Y, seq_len, stride=1):
    Xv = np.asarray(X, dtype=np.float32)
    Yv = np.asarray(Y, dtype=np.int32)

    xs, ys = [], []
    for start in range(0, len(Xv) - seq_len + 1, stride):
        end = start + seq_len
        xs.append(Xv[start:end])
        ys.append(Yv[end - 1])  # target is the label at the final timestep

    if not xs:
        raise ValueError("Not enough rows to create sequences.")

    X_seq = np.asarray(xs, dtype=np.float32)
    Y_seq = np.asarray(ys, dtype=np.int32)

    print(f"[data] Sequences: X={X_seq.shape}, Y={Y_seq.shape}")
    return X_seq, Y_seq


def _make_output_dict(Y_raw):
    return {
        f"{ch}_output": to_categorical(
            Y_raw[:, i], num_classes=config.NUM_CLASSES
        ).astype(np.float32)
        for i, ch in enumerate(config.CHANNELS)
    }


def _class_weights(Y_raw):
    result = {}
    n = len(Y_raw)

    for i, ch in enumerate(config.CHANNELS):
        counts = np.bincount(Y_raw[:, i], minlength=config.NUM_CLASSES)
        weights = np.ones(config.NUM_CLASSES, dtype=np.float32)

        present = counts > 0
        if present.any():
            weights[present] = n / (
                present.sum() * counts[present].astype(np.float32)
            )

        # No training samples of an absent class means no sample receives it.
        weights[~present] = 1.0

        result[f"{ch}_output"] = weights[Y_raw[:, i]].astype(np.float32)
        print(
            f"[data] {ch} train counts={counts.tolist()} "
            f"class_weights={np.round(weights, 4).tolist()}"
        )

    return result


def prepare_data():
    X, Y = load_raw_dataset()
    X, Y = clean_dataset(X, Y)

    (
        X_train_raw, X_val_raw, X_test_raw,
        Y_train_raw_df, Y_val_raw_df, Y_test_raw_df
    ) = chronological_split(X, Y)

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    X_train, Y_train_raw = build_sequences(
        X_train_scaled, Y_train_raw_df.values,
        config.SEQUENCE_LENGTH, config.STRIDE
    )
    X_val, Y_val_raw = build_sequences(
        X_val_scaled, Y_val_raw_df.values,
        config.SEQUENCE_LENGTH, config.STRIDE
    )
    X_test, Y_test_raw = build_sequences(
        X_test_scaled, Y_test_raw_df.values,
        config.SEQUENCE_LENGTH, config.STRIDE
    )

    y_train = _make_output_dict(Y_train_raw)
    y_val = _make_output_dict(Y_val_raw)
    y_test = _make_output_dict(Y_test_raw)

    sample_weights = (
        _class_weights(Y_train_raw)
        if config.USE_CLASS_WEIGHTS else None
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "y_train_raw": Y_train_raw,
        "y_val_raw": Y_val_raw,
        "y_test_raw": Y_test_raw,
        "sample_weights": sample_weights,
        "scaler": scaler,
        "num_features": X_train.shape[-1],
        "num_classes": config.NUM_CLASSES,
        "feature_names": list(X.columns),
    }


if __name__ == "__main__":
    d = prepare_data()
    print("[data] Preprocessing check completed.")
    print("[data] Train:", d["X_train"].shape)
    print("[data] Validation:", d["X_val"].shape)
    print("[data] Test:", d["X_test"].shape)
