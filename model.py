"""8-output CNN+LSTM model: 104 input features -> one classifier per channel."""

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy

import config


def build_cnn_lstm_model(seq_len, num_features, num_classes=4):
    inputs = Input(
        shape=(seq_len, num_features),
        name="gps_sequence"
    )

    x = Conv1D(
        config.CONV_FILTERS,
        config.CONV_KERNEL_SIZE,
        activation="relu",
        padding="same",
    )(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(config.DROPOUT_RATE)(x)

    x = Conv1D(
        config.CONV_FILTERS * 2,
        config.CONV_KERNEL_SIZE,
        activation="relu",
        padding="same",
    )(x)
    x = BatchNormalization()(x)
    x = Dropout(config.DROPOUT_RATE)(x)

    x = LSTM(
        config.LSTM_UNITS,
        return_sequences=False,
        unroll=True,
    )(x)
    x = Dropout(config.DROPOUT_RATE)(x)

    x = Dense(config.DENSE_UNITS, activation="relu")(x)
    x = Dropout(config.DROPOUT_RATE)(x)

    # Use a dictionary rather than a positional list.  The labels and
    # per-output class weights are named by channel, so this keeps all Keras
    # input structures consistent on current Keras releases.
    outputs = {
        f"{ch}_output": Dense(
            num_classes,
            activation="softmax",
            name=f"{ch}_output"
        )(x)
        for ch in config.CHANNELS
    }

    model = Model(inputs=inputs, outputs=outputs,
                  name="CNN_LSTM_GPS_Spoof_Detector_8Channel")

    model.compile(
        optimizer=Adam(learning_rate=config.LEARNING_RATE),
        loss={
            f"{ch}_output": CategoricalCrossentropy(
                label_smoothing=config.LABEL_SMOOTHING
            )
            for ch in config.CHANNELS
        },
        metrics={
            f"{ch}_output": ["accuracy"]
            for ch in config.CHANNELS
        },
    )

    model.summary()
    return model


if __name__ == "__main__":
    build_cnn_lstm_model(
        config.SEQUENCE_LENGTH, 104, config.NUM_CLASSES
    )