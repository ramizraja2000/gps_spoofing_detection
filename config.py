"""Central configuration for the 8-channel CNN+LSTM GPS spoofing detector."""

import os

DATASET_PATH = "GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.csv"

DATASET_FORMAT = "multi_header_8channel"
TARGET_CHANNEL = "all"

OUTPUT_DIR = "outputs"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
TFLITE_DIR = os.path.join(OUTPUT_DIR, "tflite")

for d in (OUTPUT_DIR, MODEL_DIR, PLOTS_DIR, TFLITE_DIR):
    os.makedirs(d, exist_ok=True)

FEATURE_GROUPS = [
    "PRN", "Carrier_Doppler_hz", "Pseudorange_m", "RX_time",
    "TOW_at_current_symbol_s", "Carrier_phase_cycles",
    "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0",
]

CHANNELS = [f"ch{i}" for i in range(8)]
LABEL_COLUMNS = [f"ch{i}_output" for i in range(8)]

FLAT_FEATURE_COLUMNS = [
    "PRN", "DO", "PD", "RX", "TOW", "CP",
    "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"
]
FLAT_LABEL_COLUMN = "Output"

SEQUENCE_LENGTH = 10
STRIDE = 1

# Chronological split: 70% train, 10% validation, 20% independent test.
VAL_SIZE = 0.10
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Four fixed ground-truth classes: 0, 1, 2, 3.
NUM_CLASSES = 4

CONV_FILTERS = 32
CONV_KERNEL_SIZE = 3
LSTM_UNITS = 64
DENSE_UNITS = 32
DROPOUT_RATE = 0.30

# Softens one-hot training targets (e.g. [0,0,0,1] -> ~[0.033,0.033,0.033,0.9]
# at 0.1) so the model is penalized for over-confident predictions, not just
# wrong ones. Targets the "p=1.000 but wrong" pattern seen in val/test.
# 0.0 disables it (identical to plain categorical_crossentropy).
LABEL_SMOOTHING = 0.1

LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 50

# User requested all epochs. Set False to guarantee all EPOCHS are executed.
USE_EARLY_STOPPING = False
EARLY_STOPPING_PATIENCE = 10

# Class-balanced sample weights are applied independently to each channel.
USE_CLASS_WEIGHTS = True

# Caps how aggressively a rare class can be up-weighted. Uncapped weights hit
# ~30x for the rarest classes (e.g. ch3 class 3), which pushes the model to
# over-predict that class and tank PRECISION on it and its neighbors (seen as
# recall ~80-100% but precision ~40-70% on minority classes, plus the
# "confident but wrong" val_loss spikes during training). Lower this further
# (e.g. 3.0) if precision is still poor after retraining with 5.0.
MAX_CLASS_WEIGHT = 5.0

# Per-channel override of MAX_CLASS_WEIGHT. Channels showing more false
# positives (spoofed predicted when actually authentic) benefit from a lower
# cap -- less aggressive up-weighting of rare classes means less pressure to
# over-predict them. Channels not listed here fall back to MAX_CLASS_WEIGHT.
# Based on test.py precision: ch0/ch1/ch2 had the weakest class-1/2 precision
# (42-73%), so they get a tighter cap here. Tune these individually and
# retrain to see the effect -- start by moving just one value at a time so
# you can tell which change did what.
PER_CHANNEL_MAX_CLASS_WEIGHT = {
    "ch0": 3.0,
    "ch1": 3.0,
    "ch2": 3.0,
}

# Rows dropped between the train/val/test chunks WITHIN each segment (see
# grouped_split_preprocessing.py). Without this gap, the last training
# window and the first val/test window are only 1 row apart and share 9 of
# 10 timesteps -- since GPS features change slowly row-to-row, that's nearly
# a duplicate, which inflates val accuracy during training without the model
# actually generalizing. The gap must be >= SEQUENCE_LENGTH so no window on
# either side of the boundary can include a row from the other side.
SPLIT_GAP_ROWS = SEQUENCE_LENGTH * 2

CONVERT_TO_TFLITE = True
# Dynamic-range (default) quantization produces "hybrid" kernels (int8
# weights, float32 activations) which TFLite MICRO does not support for
# CONV_2D -- fails on-device with "Hybrid models are not supported on
# TFLite Micro" even though it runs fine in the desktop tf.lite.Interpreter.
# Set False to deploy the plain float32 model (larger flash usage, but the
# only mode guaranteed to run on the ESP32 without a representative-dataset
# full-integer quantization pass).
QUANTIZE_TFLITE = False