"""
evaluate_full_dataset.py

Runs your CNN+LSTM .tflite model against EVERY window in the WHOLE dataset
(train + val + test recombined) using your exact preprocessing pipeline
(data_preprocessing.py + config.py), and prints accuracy, precision, recall
and F1 per class per channel.

This is not a sample -- every window produced by build_sequences() for every
split is scored, so the numbers reflect the complete dataset your model has
ever seen or could see.

Usage:
    python evaluate_full_dataset.py

Requires: same folder as config.py, data_preprocessing.py, and the dataset
CSV pointed to by config.DATASET_PATH. Needs tensorflow (for tf.lite.Interpreter)
and the same deps data_preprocessing.py already needs (pandas, sklearn, numpy).
"""

import numpy as np
import tensorflow as tf

import config
from grouped_split_preprocessing import prepare_data_grouped


def load_interpreter(tflite_path):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    return interpreter


def map_outputs_to_channels(interpreter, channels):
    """Match each output tensor to its channel by NAME, not index --
    avoids the scrambled-order bug you hit on-device."""
    output_details = interpreter.get_output_details()
    name_to_detail = {}
    for d in output_details:
        # tensor names typically look like "StatefulPartitionedCall:0" pre-signature,
        # or contain "chN_output" if signature names are preserved. Try signature API first.
        name_to_detail[d["name"]] = d

    # Prefer the signature-based runner: guarantees correct name->tensor mapping.
    try:
        sig = interpreter.get_signature_runner("serving_default")
        return sig  # caller will invoke via sig(**inputs) and index by "chN_output"
    except Exception:
        pass

    # Fallback: try to find chN_output substrings in raw tensor names.
    mapping = {}
    for ch in channels:
        key = f"{ch}_output"
        match = next((d for name, d in name_to_detail.items() if key in name), None)
        if match is None:
            raise RuntimeError(
                f"Could not find output tensor for {key}. "
                f"Available tensor names: {list(name_to_detail.keys())}"
            )
        mapping[ch] = match
    return mapping


def run_inference_signature(sig, X, batch_size=256):
    """Runs the whole array X (N, seq_len, num_features) through the signature
    runner in batches, returns dict {ch: (N, num_classes) prob array}."""
    n = X.shape[0]
    input_key = list(sig.get_input_details().keys())[0]
    out_keys = list(sig.get_output_details().keys())

    results = {k: [] for k in out_keys}
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = X[start:end].astype(np.float32)
        out = sig(**{input_key: batch})
        for k in out_keys:
            results[k].append(out[k])
    return {k: np.concatenate(v, axis=0) for k, v in results.items()}


def main():
    print("[eval] Loading and preprocessing full dataset (train+val+test)...")
    d = prepare_data_grouped()

    X_all = np.concatenate([d["X_train"], d["X_val"], d["X_test"]], axis=0)
    Y_all = np.concatenate([d["y_train_raw"], d["y_val_raw"], d["y_test_raw"]], axis=0)
    split_all = np.concatenate([
        np.zeros(len(d["X_train"]), dtype=np.int32),
        np.ones(len(d["X_val"]), dtype=np.int32),
        np.full(len(d["X_test"]), 2, dtype=np.int32),
    ])

    print(f"[eval] Total windows: {len(X_all)} "
          f"(train={len(d['X_train'])}, val={len(d['X_val'])}, test={len(d['X_test'])})")

    tflite_path = f"{config.TFLITE_DIR}/cnn_lstm_all.tflite"
    print(f"[eval] Loading model: {tflite_path}")
    interpreter = load_interpreter(tflite_path)

    channels = config.CHANNELS
    num_classes = config.NUM_CLASSES

    mapping = map_outputs_to_channels(interpreter, channels)

    if hasattr(mapping, "get_output_details"):
        # It's a signature runner
        print("[eval] Running inference via signature runner (name-matched outputs)...")
        preds = run_inference_signature(mapping, X_all)
        # preds keys are like "ch0_output" -> (N, num_classes)
        pred_class = {ch: np.argmax(preds[f"{ch}_output"], axis=1) for ch in channels}
    else:
        raise RuntimeError(
            "Signature runner unavailable and raw-tensor fallback path needs manual "
            "batching via interpreter.invoke(); re-export the model with signatures "
            "enabled, or ask for the raw-tensor batched version of this script."
        )

    # ---------------- metrics ----------------
    cls_total = np.zeros((len(channels), num_classes), dtype=np.int64)
    cls_correct = np.zeros((len(channels), num_classes), dtype=np.int64)
    cls_pred = np.zeros((len(channels), num_classes), dtype=np.int64)

    cls_total_test = np.zeros((len(channels), num_classes), dtype=np.int64)
    cls_correct_test = np.zeros((len(channels), num_classes), dtype=np.int64)
    cls_pred_test = np.zeros((len(channels), num_classes), dtype=np.int64)

    ch_total = np.zeros(len(channels), dtype=np.int64)
    ch_correct = np.zeros(len(channels), dtype=np.int64)

    for ci, ch in enumerate(channels):
        true = Y_all[:, ci]
        pred = pred_class[ch]
        ok = (true == pred)

        ch_total[ci] = len(true)
        ch_correct[ci] = ok.sum()

        for c in range(num_classes):
            cls_total[ci, c] = (true == c).sum()
            cls_pred[ci, c] = (pred == c).sum()
            cls_correct[ci, c] = ((true == c) & (pred == c)).sum()

        test_mask = split_all == 2
        true_t, pred_t = true[test_mask], pred[test_mask]
        for c in range(num_classes):
            cls_total_test[ci, c] = (true_t == c).sum()
            cls_pred_test[ci, c] = (pred_t == c).sum()
            cls_correct_test[ci, c] = ((true_t == c) & (pred_t == c)).sum()

    # ---------------- print ----------------
    print("\n=== ACCURACY PER CHANNEL (whole dataset, all splits) ===")
    for ci, ch in enumerate(channels):
        acc = 100.0 * ch_correct[ci] / ch_total[ci] if ch_total[ci] else 0.0
        print(f"{ch}: {acc:6.2f} %  ({ch_correct[ci]}/{ch_total[ci]})")
    mean_acc = 100.0 * ch_correct.sum() / ch_total.sum()
    print(f"mean: {mean_acc:6.2f} %")

    def print_table(title, total, correct, pred=None, f1=False, prf=False):
        print(f"\n=== {title} ===")
        header = "chan |" + "".join(f"  class{c}        |" for c in range(num_classes))
        print(header)
        for ci, ch in enumerate(channels):
            row = f"{ch:4s} |"
            for c in range(num_classes):
                t = total[ci, c]
                if t == 0 and (pred is None or pred[ci, c] == 0):
                    row += "      n/a       |"
                    continue
                if prf:
                    p = 100.0 * correct[ci, c] / pred[ci, c] if pred[ci, c] else 0.0
                    r = 100.0 * correct[ci, c] / t if t else 0.0
                    f = (2 * p * r / (p + r)) if (p + r) else 0.0
                    row += f" P{p:4.1f} R{r:4.1f} F{f:4.1f} |"
                elif f1:
                    p = 100.0 * correct[ci, c] / pred[ci, c] if pred[ci, c] else 0.0
                    r = 100.0 * correct[ci, c] / t if t else 0.0
                    f = (2 * p * r / (p + r)) if (p + r) else 0.0
                    row += f"     {f:5.1f}%      |"
                elif pred is not None:
                    v = 100.0 * correct[ci, c] / pred[ci, c] if pred[ci, c] else 0.0
                    row += f" {v:5.1f}% ({correct[ci, c]:2d}/{pred[ci, c]:2d}) |"
                else:
                    v = 100.0 * correct[ci, c] / t if t else 0.0
                    row += f" {v:5.1f}% ({correct[ci, c]:2d}/{t:2d}) |"
            print(row)

    print_table("RECALL PER CLASS (whole dataset, all splits)", cls_total, cls_correct)
    print_table("PRECISION PER CLASS (whole dataset, all splits)", cls_total, cls_correct, pred=cls_pred)
    print_table("F1 PER CLASS (whole dataset, all splits)", cls_total, cls_correct, pred=cls_pred, f1=True)
#    // print_table("TEST SPLIT: PRECISION / RECALL / F1 PER CLASS", cls_total_test, cls_correct_test,
#                 pred=cls_pred_test, prf=True)

    print("\n[eval] Done.")


if __name__ == "__main__":
    main()