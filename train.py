"""Train the 8-channel CNN+LSTM model for exactly EPOCHS by default."""

import json
import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint

import config
from grouped_split_preprocessing import prepare_data_grouped
from model import build_cnn_lstm_model


def plot_training_history(history, path):
    h = history.history

    plt.figure(figsize=(10, 5))
    plt.plot(h["loss"], label="Training total loss")
    plt.plot(h["val_loss"], label="Validation total loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("8-Channel CNN+LSTM Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    for ch in config.CHANNELS:
        key = f"{ch}_output_accuracy"
        val_key = f"val_{key}"
        if key in h and val_key in h:
            plt.plot(h[key], label=f"{ch} train")
            plt.plot(h[val_key], linestyle="--", label=f"{ch} val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Per-Channel Training and Validation Accuracy")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(
        os.path.join(config.PLOTS_DIR,
                     f"accuracy_curves_{config.TARGET_CHANNEL}.png"),
        dpi=150
    )
    plt.close()


def main():
    print("=" * 70)
    print("TRAINING 8-CHANNEL CNN + LSTM")
    print(f"Requested epochs: {config.EPOCHS}")
    print(f"Early stopping enabled: {config.USE_EARLY_STOPPING}")
    print("=" * 70)

    data = prepare_data_grouped()

    model = build_cnn_lstm_model(
        config.SEQUENCE_LENGTH,
        data["num_features"],
        data["num_classes"],
    )

    model_path = os.path.join(
        config.MODEL_DIR,
        f"cnn_lstm_{config.TARGET_CHANNEL}.keras"
    )

    callbacks = [
        ModelCheckpoint(
            model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        )
    ]

    if config.USE_EARLY_STOPPING:
        from tensorflow.keras.callbacks import EarlyStopping
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            )
        )

    fit_kwargs = dict(
        x=data["X_train"],
        y=data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    if data["sample_weights"] is not None:
        fit_kwargs["sample_weight"] = data["sample_weights"]

    history = model.fit(**fit_kwargs)

    # Save the final epoch model as well; the checkpoint remains the best-val model.
    final_path = os.path.join(
        config.MODEL_DIR,
        f"cnn_lstm_{config.TARGET_CHANNEL}_final.keras"
    )
    model.save(final_path)

    plot_training_history(
        history,
        os.path.join(
            config.PLOTS_DIR,
            f"loss_curves_{config.TARGET_CHANNEL}.png"
        ),
    )

    meta = {
        "target_channel": config.TARGET_CHANNEL,
        "sequence_length": config.SEQUENCE_LENGTH,
        "num_features": data["num_features"],
        "num_classes": data["num_classes"],
        "channels": config.CHANNELS,
        "feature_names": data["feature_names"],
        "epochs_requested": config.EPOCHS,
        "early_stopping": config.USE_EARLY_STOPPING,
        "class_weights": config.USE_CLASS_WEIGHTS,
        "split": {
            "method": "grouped_proportional_per_segment",
            "train": 1.0 - config.TEST_SIZE - config.VAL_SIZE,
            "validation": config.VAL_SIZE,
            "test": config.TEST_SIZE,
            "actual_windows": {
                "train": int(data["X_train"].shape[0]),
                "val": int(data["X_val"].shape[0]),
                "test": int(data["X_test"].shape[0]),
            },
        },
    }

    meta_path = os.path.join(
        config.MODEL_DIR,
        f"meta_{config.TARGET_CHANNEL}.json"
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[train] Best-validation model: {model_path}")
    print(f"[train] Final-epoch model: {final_path}")
    print(f"[train] Metadata: {meta_path}")

    return model, data, history


if __name__ == "__main__":
    main()