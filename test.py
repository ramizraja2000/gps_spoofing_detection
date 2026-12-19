"""Independent test-set evaluation for the trained 8-output model.

This file is intentionally separate from training. It uses only the 20%
chronological test split and reports metrics independently for ch0...ch7.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from tensorflow.keras.models import load_model

import config
from grouped_split_preprocessing import prepare_data_grouped


def safe_auc(y_true, probabilities):
    scores = {}
    for c in range(config.NUM_CLASSES):
        binary = (y_true == c).astype(int)
        if binary.min() == binary.max():
            scores[str(c)] = None
        else:
            scores[str(c)] = float(
                roc_auc_score(binary, probabilities[:, c])
            )
    try:
        scores["macro"] = float(
            roc_auc_score(
                np.eye(config.NUM_CLASSES)[y_true],
                probabilities,
                average="macro",
                multi_class="ovr",
            )
        )
    except ValueError:
        scores["macro"] = None
    return scores


def save_confusion(y_true, y_pred, ch):
    cm = confusion_matrix(
        y_true, y_pred, labels=list(range(config.NUM_CLASSES))
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=range(config.NUM_CLASSES),
        yticks=range(config.NUM_CLASSES),
        xticklabels=range(config.NUM_CLASSES),
        yticklabels=range(config.NUM_CLASSES),
        xlabel="Predicted",
        ylabel="Actual",
        title=f"Confusion Matrix - {ch}",
    )
    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.tight_layout()
    path = os.path.join(
        config.PLOTS_DIR,
        f"test_confusion_matrix_{ch}.png"
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roc(y_true, proba, ch):
    fig, ax = plt.subplots(figsize=(6, 5))
    plotted = False

    for c in range(config.NUM_CLASSES):
        binary = (y_true == c).astype(int)
        if binary.min() == binary.max():
            continue
        fpr, tpr, _ = roc_curve(binary, proba[:, c])
        ax.plot(fpr, tpr, label=f"Class {c}")

        plotted = True

    ax.plot([0, 1], [0, 1], linestyle=":")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves - {ch}")
    if plotted:
        ax.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join(config.PLOTS_DIR, f"test_roc_{ch}.png"),
        dpi=150
    )
    plt.close(fig)


def main():
    print("=" * 70)
    print("INDEPENDENT TESTING - 8 CHANNELS")
    print("=" * 70)

    model_path = os.path.join(
        config.MODEL_DIR,
        f"cnn_lstm_{config.TARGET_CHANNEL}.keras"
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run python train.py first."
        )

    model = load_model(model_path)
    data = prepare_data_grouped()

    predictions = model.predict(data["X_test"], batch_size=config.BATCH_SIZE, verbose=1)
    # The model returns one named probability array per channel.
    if not isinstance(predictions, dict):
        predictions = dict(zip(model.output_names, predictions))

    results = {
        "model": model_path,
        "test_sequences": int(len(data["X_test"])),
        "sequence_length": config.SEQUENCE_LENGTH,
        "channels": {},
    }

    report_path = os.path.join(
        config.OUTPUT_DIR,
        f"testing_report_{config.TARGET_CHANNEL}.txt"
    )

    with open(report_path, "w", encoding="utf-8") as report_file:
        report_file.write("8-CHANNEL CNN+LSTM INDEPENDENT TEST REPORT\n")
        report_file.write("=" * 70 + "\n\n")

        for i, ch in enumerate(config.CHANNELS):
            y_true = data["y_test_raw"][:, i]
            proba = predictions[f"{ch}_output"]
            y_pred = np.argmax(proba, axis=1)

            accuracy = accuracy_score(y_true, y_pred)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=list(range(config.NUM_CLASSES)),
                zero_division=0,
            )

            report = classification_report(
                y_true,
                y_pred,
                labels=list(range(config.NUM_CLASSES)),
                target_names=[f"Class {c}" for c in range(config.NUM_CLASSES)],
                zero_division=0,
            )

            aucs = safe_auc(y_true, proba)

            results["channels"][ch] = {
                "accuracy": float(accuracy),
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "f1": f1.tolist(),
                "support": support.tolist(),
                "roc_auc": aucs,
            }

            report_file.write(f"\nCHANNEL: {ch}\n")
            report_file.write("-" * 50 + "\n")
            report_file.write(f"Accuracy: {accuracy:.6f}\n")
            report_file.write(f"ROC-AUC: {json.dumps(aucs)}\n")
            report_file.write("\nClassification report:\n")
            report_file.write(report)
            report_file.write("\n")

            print(f"\n[{ch}] Accuracy = {accuracy:.4f}")
            print(report)

            save_confusion(y_true, y_pred, ch)
            save_roc(y_true, proba, ch)

    json_path = os.path.join(
        config.OUTPUT_DIR,
        f"testing_metrics_{config.TARGET_CHANNEL}.json"
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[test] Text report: {report_path}")
    print(f"[test] JSON metrics: {json_path}")
    print("[test] Test data was not used during training.")


if __name__ == "__main__":
    main()