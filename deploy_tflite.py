"""Convert the trained 8-output Keras model to TensorFlow Lite."""

import os
import tensorflow as tf
import config


def main():
    model_path = os.path.join(
        config.MODEL_DIR,
        f"cnn_lstm_{config.TARGET_CHANNEL}.keras"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run train.py first."
        )

    print(f"[tflite] Loading {model_path}")
    model = tf.keras.models.load_model(model_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if config.QUANTIZE_TFLITE:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    output_path = os.path.join(
        config.TFLITE_DIR,
        f"cnn_lstm_{config.TARGET_CHANNEL}.tflite"
    )

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    print(f"[tflite] Saved: {output_path}")
    print(f"[tflite] Size: {os.path.getsize(output_path)/1024:.1f} KB")


if __name__ == "__main__":
    main()
