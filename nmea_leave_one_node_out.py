"""
nmea_leave_one_node_out.py

Binary spoof/authentic CNN+LSTM on the 21-column NMEA-style CSV, evaluated by
leave-one-node-out: train on 3 nodes, test on the 4th (never seen in training).
Windows never cross a session break (Date change or Time going backwards) or a
dropped NaN row. Same architecture family as model.py, 2-class softmax head.

Usage: python nmea_leave_one_node_out.py GPS_balanced_labeled_combined.csv [--epochs 30]
"""
import argparse, numpy as np, pandas as pd
import tensorflow as tf
from tensorflow.keras import layers as L
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

SEQ = 10
BASE = ["Fix_quality", "Num_sats_used", "Sats_in_view", "HDOP", "PDOP", "VDOP",
        "Mean_SNR", "Max_SNR", "Min_SNR", "SNR_std", "Speed_knots", "Speed_kmh"]
POS = ["Latitude", "Longitude", "Altitude_m"]

def windows(df, feats):
    """df: one node, original order. Returns raw windows + labels (no scaling yet)."""
    df = df.reset_index(drop=True)
    ok = df[feats].notna().all(axis=1) & df["Label"].notna()
    seg = ((df["Date"] != df["Date"].shift()) | (df["Time"] < df["Time"].shift())
           | (~ok) | (~ok.shift(fill_value=True))).cumsum()
    xs, ys = [], []
    for _, g in df[ok].groupby(seg[ok]):
        X, y = g[feats].values.astype(np.float32), g["Label"].values
        for e in range(SEQ, len(X) + 1):
            xs.append(X[e - SEQ:e]); ys.append(y[e - 1])
    return np.array(xs), np.array(ys, dtype=int)

def build(nf):
    i = L.Input((SEQ, nf))
    x = L.Conv1D(32, 3, padding="same", activation="relu")(i)
    x = L.BatchNormalization()(x); x = L.MaxPooling1D(2)(x); x = L.Dropout(0.3)(x)
    x = L.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = L.BatchNormalization()(x); x = L.Dropout(0.3)(x)
    x = L.LSTM(64, unroll=True)(x); x = L.Dropout(0.3)(x)
    x = L.Dense(32, activation="relu")(x); x = L.Dropout(0.3)(x)
    o = L.Dense(2, activation="softmax")(x)
    m = tf.keras.Model(i, o)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
    return m

def run(df, feats, name, epochs):
    print(f"\n########## {name}  ({len(feats)} features) ##########")
    per = {n: windows(g, feats) for n, g in df.groupby("Node")}
    allT, allP, rows = [], [], []
    for hold in sorted(per):
        tr = [per[n] for n in per if n != hold]
        Xtr, ytr = np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr])
        Xte, yte = per[hold]
        sc = MinMaxScaler().fit(Xtr.reshape(-1, len(feats)))
        f = lambda X: np.clip(sc.transform(X.reshape(-1, len(feats))), -1, 2).reshape(X.shape).astype(np.float32)
        tf.keras.utils.set_random_seed(42)
        cw = len(ytr) / (2 * np.bincount(ytr, minlength=2))
        m = build(len(feats))
        m.fit(f(Xtr), tf.keras.utils.to_categorical(ytr, 2), sample_weight=cw[ytr],
              epochs=epochs, batch_size=64, verbose=0)
        p = m.predict(f(Xte), verbose=0); pred = p.argmax(1)
        acc = (pred == yte).mean()
        auc = roc_auc_score(yte, p[:, 1]) if len(set(yte)) > 1 else float("nan")
        print(f"hold out node {hold}: windows={len(yte)} class counts={np.bincount(yte, minlength=2).tolist()} "
              f"acc={acc:.3f} AUC={auc:.3f}")
        print(confusion_matrix(yte, pred, labels=[0, 1]))
        allT.append(yte); allP.append(pred)
    T, P = np.concatenate(allT), np.concatenate(allP)
    print(f"\n--- {name}: pooled held-out results ---")
    print(classification_report(T, P, target_names=["authentic(0)", "spoofed(1)"], digits=3, zero_division=0))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    run(df, BASE, "A: no position features", a.epochs)
    run(df, BASE + POS, "B: with Lat/Lon/Alt", a.epochs)
