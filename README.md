# 8-Channel CNN+LSTM GPS Spoofing Detection

A multi-output CNN+LSTM that classifies GPS receiver data as authentic or spoofed. Each sample is a
10-timestep window of 8 channels × 13 features = 104 inputs. The model produces 8 independent
softmax outputs (one per channel), each with 4 classes.

**Status:** The model trains and evaluates on PC. The ESP32 deployment is **not validated yet**.
The firmware's embedded model does not match the exported `.tflite` file (see Known limitations).

## Project layout

|File|Purpose|
|-|-|
|`config.py`|All settings: paths, split sizes, model size, class-weight caps, epochs|
|`grouped\\\_split\\\_preprocessing.py`|Splits the data into train/val/test and builds windows (used by training and testing)|
|`data\\\_preprocessing.py`|Loads and cleans the CSV (used by the grouped split). Its own chronological split is not used for training|
|`model.py`|Model architecture|
|`train.py`|Trains for `EPOCHS` epochs and saves the best and final models|
|`test.py`|Evaluates the best model on the held-out test windows|
|`convert\\\_to\\\_tflite.py`|Exports the trained model to `.tflite`|
|`generate\\\_model\\\_header.py`|Writes `gps\\\_model\\\_data.h` (the model as a C array) for the ESP32|
|`main.py`|Runs training, testing, and conversion in order|
|`test\\\_external\\\_data.py`|Scores new labelled files with the same scaler|
|`evaluate\\\_full\\\_dataset.py`|Scores the `.tflite` on all windows, including training data. Use only as a sanity check|
|`check\\\_windows\\\_pc.py`|Runs the `.tflite` on the windows in `gps\\\_test\\\_data.h` and maps output tensors to channels|
|`pc\\\_reference\\\_eval.py`|PC reference table for comparing against the ESP32 (needs `gps\\\_scaled.bin`, see below)|
|`gps\\\_spoof\\\_test.ino`|ESP32 sketch: runs the model on the test windows and prints accuracy and per-class metrics|

## Setup

1. Put `GPS\\\_Dataset\\\_3D\\\_8\\\_Channels\\\_Authentic\\\_and\\\_Simulated.csv` in the project folder.
2. Create a virtual environment and install the requirements:

```
   pip install -r requirements.txt
   ```

TensorFlow 2.16 or later is needed to load the saved `.keras` models. The PC check scripts also
need `ai-edge-litert`:

```
   pip install ai-edge-litert
   ```

## Train, test, and export

```
python train.py                         # 50 epochs; saves best and final models
python test.py                          # independent test on the held-out windows
python convert\\\_to\\\_tflite.py             # writes outputs/tflite/cnn\\\_lstm\\\_all.tflite
python generate\\\_model\\\_header.py         # writes gps\\\_model\\\_data.h for the ESP32
```

`python main.py` runs training, testing, and conversion in sequence.

## Method

* **Split:** The timeline is divided into *segments*, runs where no channel's label changes. Each
segment is split 70/10/20 in time. A purge gap of 20 rows separates the partitions, so no window
spans two splits. Windows are built only inside a segment.
* **Scaling:** `MinMaxScaler`, fitted on training rows only.
* **Class weights:** Computed per channel from training windows and capped at 5.0 (3.0 for ch0–ch2).
* **Training:** 50 epochs, no early stopping (`USE\\\_EARLY\\\_STOPPING = False`), label smoothing 0.1.
* **Quantization:** Off (`QUANTIZE\\\_TFLITE = False`). The model is exported as float32, because
dynamic-range quantization produces kernels that TFLite Micro does not support.

## Outputs

* `outputs/models/cnn\\\_lstm\\\_all.keras`: best validation-loss checkpoint
* `outputs/models/cnn\\\_lstm\\\_all\\\_final.keras`: final-epoch model
* `outputs/models/meta\\\_all.json`: feature names and split counts
* `outputs/testing\\\_report\\\_all.txt`, `outputs/testing\\\_metrics\\\_all.json`: test results
* `outputs/plots/`: confusion matrices, ROC curves, training curves
* `outputs/tflite/cnn\\\_lstm\\\_all.tflite`: exported model
* `gps\\\_model\\\_data.h`: model as a C array for the ESP32

## ESP32 test

1. Copy `gps\\\_model\\\_data.h` and `gps\\\_test\\\_data.h` next to `gps\\\_spoof\\\_test.ino`.
2. Install the `TensorFlowLite\\\_ESP32` Arduino library.
3. If the sketch is too large, set Tools → Partition Scheme → "Huge APP (3MB No OTA)".
4. Flash the sketch and open the serial monitor at 115200 baud. It prints per-channel accuracy and
per-class precision, recall, and F1 for the 140 test windows.

**Output mapping:** The exported `.tflite` lists its output tensors in a scrambled order, so the
sketch maps channels to outputs with `kOutputForChannel = {6, 0, 4, 1, 7, 5, 3, 2}`. Run
`check\\\_windows\\\_pc.py` on the same `.tflite` to confirm this mapping. If you change the model, rerun
it and update the array.

**PC comparison:** Run `check\\\_windows\\\_pc.py` on the `.tflite` to get PC predictions for the same
140 windows, then compare them with the serial output.



