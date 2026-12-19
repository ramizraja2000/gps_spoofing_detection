"""
convert_to_tflite.py

Converts outputs/models/cnn_lstm_all.keras (the best-val checkpoint, NOT the
_final one) to outputs/tflite/cnn_lstm_all.tflite, ready for
evaluate_full_dataset.py or deploy_tflite.py's Arduino header generation.

Usage:
    python convert_to_tflite.py
"""

import os
import tensorflow as tf

import config

MODEL_PATH = os.path.join(config.MODEL_DIR, f"cnn_lstm_{config.TARGET_CHANNEL}.keras")
TFLITE_PATH = os.path.join(config.TFLITE_DIR, f"cnn_lstm_{config.TARGET_CHANNEL}.tflite")


def main():
    print(f"[convert] Loading Keras model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if config.QUANTIZE_TFLITE:
        print("[convert] Applying default (dynamic-range) quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    os.makedirs(config.TFLITE_DIR, exist_ok=True)
    with open(TFLITE_PATH, "wb") as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"[convert] Wrote {TFLITE_PATH} ({size_kb:.1f} KB)")

    # Sanity check: list output tensor / signature names so we can confirm
    # ch0_output..ch7_output survived the conversion.
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()
    try:
        sig = interpreter.get_signature_runner("serving_default")
        print("[convert] Signature outputs:", list(sig.get_output_details().keys()))
    except Exception as e:
        print(f"[convert] WARNING: no usable signature runner ({e}); "
              f"raw output tensor names: "
              f"{[d['name'] for d in interpreter.get_output_details()]}")


if __name__ == "__main__":
    main()
