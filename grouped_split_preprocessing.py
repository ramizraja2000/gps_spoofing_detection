"""
grouped_split_preprocessing.py

Drop-in replacement for the split step of data_preprocessing.py.

PROBLEM THIS FIXES:
    Your CSV is organized as long contiguous blocks per channel: a big run of
    class 0 (authentic), interrupted by short bursts of class 1/2/3 (spoofed)
    scattered at different, uneven points in time for each channel. A plain
    chronological 70/10/20 row-cut slices through these bursts essentially at
    random, so val/test end up missing entire classes for entire channels
    (confirmed: ch0/ch5/ch6 val was 100% class 0, several test channels had
    0% of one or more classes). The model then gets graded on conditions it
    was structurally never able to learn.

FIX:
    1. Find every "segment" -- a maximal run of rows where NO channel's label
       changes (i.e. all 8 channel outputs are constant). This uses the union
       of every channel's change-points, so segments are consistent across
       all channels simultaneously.
    2. Treat each segment as an atomic, indivisible unit. Group segments by
       their (ch0_label, ..., ch7_label) signature and, within each group,
       shuffle and assign segments to train/val/test in ~70/10/20 proportion
       (by row count). This guarantees every split gets a fair share of every
       label combination that exists in the data -- no more "val has zero
       class 3 for ch5" situations.
    3. Build sliding windows SEPARATELY inside each segment (never across a
       segment boundary), then concatenate all windows belonging to a split.
       This preserves your original no-leakage guarantee: a window is only
       ever built from rows that were truly consecutive in the source data.

USAGE (in your training script):
    from grouped_split_preprocessing import prepare_data_grouped
    d = prepare_data_grouped()
    # d has the exact same keys as data_preprocessing.prepare_data():
    # X_train, X_val, X_test, y_train, y_val, y_test,
    # y_train_raw, y_val_raw, y_test_raw, sample_weights, scaler,
    # num_features, num_classes, feature_names

Then retrain with this d instead of the old prepare_data(), re-export to
.tflite, and regenerate gps_model_data.h as usual. No changes needed to the
.ino file itself -- it just runs whatever model you give it.
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.utils import to_categorical

import config
from data_preprocessing import load_raw_dataset, clean_dataset


def find_segments(Y):
    """Y: (n_rows, n_channels) int array. Returns list of (start, end) row
    ranges (end exclusive) where ALL channels' labels are constant, i.e. a
    segment boundary occurs wherever ANY channel's label changes."""
    n = len(Y)
    changed = np.zeros(n, dtype=bool)
    for ci in range(Y.shape[1]):
        col = Y[:, ci]
        changed[1:] |= (col[1:] != col[:-1])
    boundaries = np.where(changed)[0]
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [n]])
    return list(zip(starts.tolist(), ends.tolist()))


def assign_segments_to_splits(segments, Y, val_size, test_size, seed):
    """NOTE: 'seed' and 'Y' are accepted for API compatibility but are no
    longer used -- see below for why.

    EARLIER APPROACH (removed): grouped whole segments by their joint
    8-channel label signature and assigned entire segments to a single
    split. This failed badly: because different channels get spoofed at
    different, mostly non-overlapping times, almost every interesting
    segment has a UNIQUE 8-channel signature, so most rare-class groups
    had exactly one segment -- which the old logic dumped entirely into
    test. Result: train ended up with almost no non-zero classes, and test
    was overloaded with everything rare. Confirmed by the run: train was
    ~100% class 0 across 6 of 8 channels, while test absorbed nearly all
    minority-class rows.

    FIX: instead of assigning a whole block to one split, slice EACH block
    itself chronologically into a 70/10/20 (train/val/test) run of rows.
    Every block -- including short spoof bursts -- now contributes
    proportionally to all three splits, so any class with enough rows in a
    block appears in every split. Windows are still only ever built within
    one of these sub-ranges, so no window spans two unrelated blocks.

    A PURGE GAP (config.SPLIT_GAP_ROWS) is dropped between each chunk. GPS
    features change slowly row-to-row, so without a gap the last train
    window and first val/test window are only 1 row apart and share 9 of 10
    timesteps -- nearly a duplicate. That inflates val/test accuracy during
    training without genuine generalization. The gap removes that overlap
    entirely. Rows inside the gap are dropped (not assigned to any split)."""
    gap = getattr(config, "SPLIT_GAP_ROWS", 0)
    train_segs, val_segs, test_segs = [], [], []
    dropped_rows = 0

    for (s, e) in segments:
        length = e - s
        test_len = int(round(length * test_size))
        val_len = int(round(length * val_size))
        train_len = length - test_len - val_len

        # Shrink each chunk so a gap fits on both sides of it without
        # eating into the neighboring chunk. If a chunk (after reserving
        # gaps) would end up <= 0, drop it entirely for this block -- some
        # very short spoof bursts simply won't have enough rows for every
        # split once purge gaps are reserved, which is an unavoidable
        # trade-off for a leakage-free evaluation.
        train_len_eff = train_len - gap // 2 if val_len > 0 or test_len > 0 else train_len
        val_len_eff = val_len - gap if val_len > 0 else 0
        test_len_eff = test_len - gap // 2 if test_len > 0 else test_len

        cursor = s
        if train_len_eff > 0:
            train_segs.append((cursor, cursor + train_len_eff))
        cursor += train_len

        if val_len_eff > 0:
            val_start = cursor + gap // 2
            val_segs.append((val_start, val_start + val_len_eff))
        cursor += val_len

        if test_len_eff > 0:
            test_start = cursor + gap // 2
            test_end = min(e, test_start + test_len_eff)
            if test_end > test_start:
                test_segs.append((test_start, test_end))

        dropped_rows += length - (train_len_eff if train_len_eff > 0 else 0) \
            - (val_len_eff if val_len_eff > 0 else 0) \
            - (test_len_eff if test_len_eff > 0 else 0)

    print(f"[grouped-split] Purge gap = {gap} rows/side; "
          f"~{dropped_rows} rows dropped across all block boundaries.")
    return train_segs, val_segs, test_segs


def build_windows_from_segments(X, Y, segments, seq_len, stride=1):
    """Builds sliding windows independently inside each (start, end) segment
    so no window ever spans two non-adjacent original blocks. Concatenates
    all resulting windows."""
    xs, ys = [], []
    for (s, e) in segments:
        Xseg = X[s:e]
        Yseg = Y[s:e]
        for start in range(0, len(Xseg) - seq_len + 1, stride):
            end = start + seq_len
            xs.append(Xseg[start:end])
            ys.append(Yseg[end - 1])  # label at final timestep, same convention as before
    if not xs:
        raise ValueError("No windows produced -- segments shorter than seq_len were dropped entirely.")
    X_seq = np.asarray(xs, dtype=np.float32)
    Y_seq = np.asarray(ys, dtype=np.int32)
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
            weights[present] = n / (present.sum() * counts[present].astype(np.float32))
        weights[~present] = 1.0

        per_channel_caps = getattr(config, "PER_CHANNEL_MAX_CLASS_WEIGHT", {})
        cap = per_channel_caps.get(ch, getattr(config, "MAX_CLASS_WEIGHT", None))
        if cap is not None:
            weights = np.minimum(weights, cap)

        result[f"{ch}_output"] = weights[Y_raw[:, i]].astype(np.float32)
        print(f"[grouped-split] {ch} train counts={counts.tolist()} "
              f"class_weights={np.round(weights, 4).tolist()}")
    return result


def prepare_data_grouped():
    X, Y = load_raw_dataset()
    X, Y = clean_dataset(X, Y)

    Y_arr = Y.values  # (n_rows, n_channels)
    segments = find_segments(Y_arr)
    print(f"[grouped-split] Found {len(segments)} label-consistent segments "
          f"across all channels.")

    train_segs, val_segs, test_segs = assign_segments_to_splits(
        segments, Y_arr, config.VAL_SIZE, config.TEST_SIZE, config.RANDOM_STATE
    )

    def seg_rows(segs):
        idx = np.concatenate([np.arange(s, e) for (s, e) in segs]) if segs else np.array([], dtype=int)
        return idx

    train_idx = seg_rows(train_segs)
    val_idx = seg_rows(val_segs)
    test_idx = seg_rows(test_segs)

    print(f"[grouped-split] Rows: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)} "
          f"(target ratios were train={1 - config.VAL_SIZE - config.TEST_SIZE:.2f}, "
          f"val={config.VAL_SIZE:.2f}, test={config.TEST_SIZE:.2f})")

    X_train_raw = X.values[train_idx]
    X_val_raw = X.values[val_idx]
    X_test_raw = X.values[test_idx]

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    # Re-express segments as LOCAL index ranges within each split's own row
    # order (train_idx/val_idx/test_idx are already sorted ascending since
    # seg_rows concatenates sorted segments in order).
    def local_segments(segs, global_start_of_split):
        out = []
        offset = 0
        for (s, e) in segs:
            length = e - s
            out.append((offset, offset + length))
            offset += length
        return out

    train_local_segs = local_segments(train_segs, 0)
    val_local_segs = local_segments(val_segs, 0)
    test_local_segs = local_segments(test_segs, 0)

    X_train, Y_train_raw = build_windows_from_segments(
        X_train_scaled, Y_arr[train_idx], train_local_segs, config.SEQUENCE_LENGTH, config.STRIDE
    )
    X_val, Y_val_raw = build_windows_from_segments(
        X_val_scaled, Y_arr[val_idx], val_local_segs, config.SEQUENCE_LENGTH, config.STRIDE
    )
    X_test, Y_test_raw = build_windows_from_segments(
        X_test_scaled, Y_arr[test_idx], test_local_segs, config.SEQUENCE_LENGTH, config.STRIDE
    )

    print(f"[grouped-split] Windows: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    y_train = _make_output_dict(Y_train_raw)
    y_val = _make_output_dict(Y_val_raw)
    y_test = _make_output_dict(Y_test_raw)

    sample_weights = _class_weights(Y_train_raw) if config.USE_CLASS_WEIGHTS else None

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
    d = prepare_data_grouped()
    print("\n[grouped-split] Preprocessing check completed.")
    print("[grouped-split] Train:", d["X_train"].shape)
    print("[grouped-split] Validation:", d["X_val"].shape)
    print("[grouped-split] Test:", d["X_test"].shape)

    print("\n=== Per-split class distribution (grouped split) ===")
    for name, y_raw in [("TRAIN", d["y_train_raw"]), ("VAL", d["y_val_raw"]), ("TEST", d["y_test_raw"])]:
        print(f"\n{name}:")
        for ci, ch in enumerate(config.CHANNELS):
            counts = np.bincount(y_raw[:, ci], minlength=config.NUM_CLASSES)
            print(f"  {ch}: {counts.tolist()}")