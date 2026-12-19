# 8-Channel CNN+LSTM GPS Spoofing Detector

This version fixes the major issue in the previous `TARGET_CHANNEL="all"` implementation.

The dataset contains 8 channel-specific labels. They are not identical across channels, so the old code's approach of taking the first non-null label was scientifically incorrect. The new model keeps all 8 ground truths:

**8 channels × 13 features = 104 input features**

and produces:

**8 independent softmax outputs × 4 classes**

## Run

1. Put `GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.csv` in this folder.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Optional preprocessing check:

```bash
python data_preprocessing.py
```

4. Train exactly 50 epochs:

```bash
python train.py
```

5. Run independent test:

```bash
python test.py
```

6. Convert to TFLite:

```bash
python deploy_tflite.py
```

Or run everything:

```bash
python main.py
```

## Important

`USE_EARLY_STOPPING = False`, so all 50 epochs are run unless you change `EPOCHS`.

Training uses:
- 70% chronological training data
- 10% chronological validation data
- 20% independent chronological test data
- MinMaxScaler fitted only on training data
- sequence length = 10
- class-balanced sample weights calculated independently for each channel

The test set is not used as validation during training.

## Outputs

- `outputs/models/cnn_lstm_all.keras` — best validation model
- `outputs/models/cnn_lstm_all_final.keras` — model after final epoch
- `outputs/models/meta_all.json`
- `outputs/testing_report_all.txt`
- `outputs/testing_metrics_all.json`
- `outputs/plots/test_confusion_matrix_ch*.png`
- `outputs/plots/test_roc_ch*.png`
- training curves
- `outputs/tflite/cnn_lstm_all.tflite`

## Dataset basis

The uploaded project documentation describes the CSV as 112 columns, about 158K rows, and 8 channels with 13 features plus an Output label per channel. It also notes that the original research trained one model per channel. This implementation deliberately changes the experiment to a multi-output all-channel model so that channel-specific ground truth is preserved.
