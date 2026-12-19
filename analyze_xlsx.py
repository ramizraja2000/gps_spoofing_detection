r"""
analyze_xlsx.py -- summarizes NMEA-style xlsx files (Node, Lat, Lon, HDOP, SNR...)
per file and per node. No labels or model needed.

Usage:  python analyze_xlsx.py "data\*.xlsx" [--sheet Balanced] [--out summary.csv]
"""
import argparse, glob, os
import numpy as np
import pandas as pd

def summarize(path, sheet):
    xl = pd.ExcelFile(path)
    df = xl.parse(sheet if sheet in xl.sheet_names else xl.sheet_names[0])
    rows = []
    for node, g in df.groupby("Node"):
        lat0 = g["Latitude"].mean()
        n_m = (g["Latitude"] - g["Latitude"].mean()) * 111320
        e_m = (g["Longitude"] - g["Longitude"].mean()) * 111320 * np.cos(np.radians(lat0))
        rows.append({
            "file": os.path.basename(path), "node": node, "rows": len(g),
            "mean_snr": g["Mean_SNR"].mean(), "max_snr": g["Max_SNR"].mean(),
            "sats_used": g["Num_sats_used"].mean(), "sats_view": g["Sats_in_view"].mean(),
            "hdop": g["HDOP"].mean(), "pdop": g["PDOP"].mean(),
            "pos_jitter_m": float(np.sqrt(n_m.var() + e_m.var())),
            "alt_std_m": g["Altitude_m"].std(),
            "fix_ok_pct": 100 * (g["Fix_quality"] > 0).mean(),
        })
    return rows

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--sheet", default="Balanced")
ap.add_argument("--out", default="xlsx_summary.csv")
a = ap.parse_args()
paths = sorted({p for pat in a.files for p in glob.glob(pat)})
res = pd.DataFrame([r for p in paths for r in summarize(p, a.sheet)])
res.to_csv(a.out, index=False)
pd.set_option("display.width", 200)
print(f"{len(paths)} files, {len(res)} file/node rows -> {a.out}\n")
print("=== Per-node averages across all files ===")
print(res.drop(columns="file").groupby("node").mean().round(2).to_string())
