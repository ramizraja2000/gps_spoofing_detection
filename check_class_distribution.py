"""
check_class_distribution.py

Prints how many rows/windows exist for each (channel, class) combination,
separately for train / val / test, using your exact preprocessing pipeline
(config.py + data_preprocessing.py). Use this to confirm whether class 3
(or any class) is under-represented -- which is the most likely reason the
model confidently mispredicts it on unseen (val/test) data.

Usage:
    python check_class_distribution.py
"""

import numpy as np

import config
from data_preprocessing import prepare_data


def print_distribution(name, y_raw, channels, num_classes):
    print(f"\n=== {name} class distribution (per channel) ===")
    header = "chan |" + "".join(f"  class{c}   |" for c in range(num_classes))
    print(header)
    n = len(y_raw)
    for ci, ch in enumerate(channels):
        counts = np.bincount(y_raw[:, ci], minlength=num_classes)
        row = f"{ch:4s} |"
        for c in range(num_classes):
            pct = 100.0 * counts[c] / n if n else 0.0
            row += f" {counts[c]:5d} ({pct:4.1f}%)|"
        print(row)
    print(f"total windows in {name}: {n}")


def main():
    print("[check] Loading and preprocessing dataset...")
    d = prepare_data()

    channels = config.CHANNELS
    num_classes = config.NUM_CLASSES

    print_distribution("TRAIN", d["y_train_raw"], channels, num_classes)
    print_distribution("VAL", d["y_val_raw"], channels, num_classes)
    print_distribution("TEST", d["y_test_raw"], channels, num_classes)

    # Combined, whole-dataset view
    # y_all = np.concatenate([d["y_train_raw"], d["y_val_raw"], d["y_test_raw"]], axis=0)
    print_distribution("WHOLE DATASET (train+val+test)", np.concatenate([d["y_train_raw"], d["y_val_raw"], d["y_test_raw"]], axis=0), channels, num_classes)

    # Flag any (channel, class, split) combo that is zero or very thin
    # print("\n=== WARNINGS: classes with < 5 windows in a split (per channel) ===")
    # any_warning = False
    # for name, y_raw in [("train", d["y_train_raw"]), ("val", d["y_val_raw"]), ("test", d["y_test_raw"])]:
    #     for ci, ch in enumerate(channels):
    #         counts = np.bincount(y_raw[:, ci], minlength=num_classes)
    #         for c in range(num_classes):
    #             if counts[c] < 5:
    #                 any_warning = True
    #                 print(f"  {name:5s} | {ch} | class {c}: only {counts[c]} window(s)")
    # if not any_warning:
    #     print("  none -- every (channel, class) has at least 5 windows in every split.")

    print("\n[check] Done.")


if __name__ == "__main__":
    main()
