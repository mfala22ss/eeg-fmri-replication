"""Print, for every fMRI image of a scan, the EEG that goes with it.

One row per fMRI image: its time, the measured posterior cingulate signal, the
fingerprint's held-out prediction of it, the whole-brain signal, and the Pz
band power both at that moment and 4 to 8 s earlier (the blood-flow delay).
Band power is shown as z-scores within the scan so the bands are comparable.

Writes a table (.csv) and a figure (.png, transparent background) per scan,
and prints the first rows on screen.

Run:  ../.venv/bin/python efp_printout.py                 (sub01-scan01)
      ../.venv/bin/python efp_printout.py sub11-scan01    (one named scan)
      ../.venv/bin/python efp_printout.py all             (every scan)

Status: UNTESTED (written 2026-10-01, not yet run).
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efp_model import (N_OUTER, OUT_DIR, PRIMARY, best_alpha, blocks, build_design, purge,
                       ridge_path)

GLOBAL = "global signal clean"
ROWS_ON_SCREEN = 40
PRINT_DIR = os.path.join(OUT_DIR, "printout")


def zscore(x):
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)


def held_out_prediction(x, y):
    """Prediction for every image, each made by a model that never saw that stretch of time."""
    predicted, everything = np.full(len(y), np.nan), np.arange(len(y))
    for test in blocks(len(y), N_OUTER):
        train = purge(everything, test)
        choice = best_alpha(x, y[:, None], train)[0]
        predicted[test] = ridge_path(x[train], y[train, None], x[test])[choice, :, 0]
    return predicted


def scan_table(scan):
    """Return (table with one row per fMRI image, band labels)."""
    design = build_design(scan)
    labels = [f"{a:g}-{b:g}Hz" for a, b in design["bands"]]
    bold = design["bold"].astype(np.float64)
    target = bold[:, design["regions"].index(PRIMARY)]
    spans = design["spans"]
    table = pd.DataFrame({
        "image": spans["image"],
        "time_s": np.round(design["times"], 2),
        "eeg_now_from_s": spans["now_from"], "eeg_now_to_s": spans["now_to"],
        "eeg_earlier_from_s": spans["earlier_from"], "eeg_earlier_to_s": spans["earlier_to"],
        "fmri_pcc": target,
        "fmri_pcc_predicted": held_out_prediction(design["efp"], target),
        "fmri_whole_brain": bold[:, design["regions"].index(GLOBAL)],
    })
    now = zscore(design["efp"][:, :len(labels)])          # the most recent half second
    earlier = zscore(design["fixed"])                     # 4 to 8 s before the image
    for k, label in enumerate(labels):
        table[f"pz_now_{label}"] = now[:, k]
    for k, label in enumerate(labels):
        table[f"pz_4to8s_earlier_{label}"] = earlier[:, k]
    return table, labels


def draw(scan, table, labels, path):
    minutes = table["time_s"] / 60
    figure, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True,
                                gridspec_kw={"height_ratios": [1.2, 1.2, 1.6]})
    r = np.corrcoef(table["fmri_pcc"], table["fmri_pcc_predicted"])[0, 1]
    axes[0].plot(minutes, zscore(table["fmri_pcc"]), color="#1f4e79", label="measured")
    axes[0].plot(minutes, zscore(table["fmri_pcc_predicted"]), color="#c0392b",
                 label=f"predicted from Pz EEG (held-out, r = {r:.2f})")
    axes[0].set_ylabel("posterior cingulate\nfMRI (z)")
    axes[0].legend(loc="upper right", frameon=False, ncol=2)
    axes[1].plot(minutes, zscore(table["fmri_whole_brain"]), color="#555555")
    axes[1].set_ylabel("whole-brain\nfMRI (z)")
    bands = table[[f"pz_4to8s_earlier_{label}" for label in labels]].to_numpy().T
    image = axes[2].imshow(bands, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-3, vmax=3,
                           extent=[minutes.iloc[0], minutes.iloc[-1], -0.5, len(labels) - 0.5])
    axes[2].set_yticks(range(len(labels)))
    axes[2].set_yticklabels(labels)
    axes[2].set_ylabel("EEG band at Pz,\n4 to 8 s earlier")
    axes[2].set_xlabel("time in scan (minutes)")
    figure.colorbar(image, ax=axes, shrink=0.5, label="band power (z)")
    figure.suptitle(f"{scan}: EEG at Pz and the fMRI signal it accompanies")
    figure.savefig(path, dpi=160, transparent=True, bbox_inches="tight")
    plt.close(figure)


def print_scan(scan, show):
    table, labels = scan_table(scan)
    csv = os.path.join(PRINT_DIR, f"{scan}_eeg_with_fmri.csv")
    png = os.path.join(PRINT_DIR, f"{scan}_eeg_with_fmri.png")
    table.round(3).to_csv(csv, index=False)
    draw(scan, table, labels, png)
    r = np.corrcoef(table["fmri_pcc"], table["fmri_pcc_predicted"])[0, 1]
    print(f"{scan}: {len(table)} fMRI images, held-out r = {r:.3f}\n  table : {csv}\n  figure: {png}")
    if show:
        compact = table[["image", "time_s", "eeg_earlier_from_s", "eeg_earlier_to_s", "fmri_pcc",
                         "fmri_pcc_predicted", "fmri_whole_brain"]
                        + [f"pz_4to8s_earlier_{label}" for label in labels]].copy()
        compact.columns = ["image", "fMRI_time_s", "EEG_from_s", "EEG_to_s", "fMRI_PCC",
                           "predicted", "whole_brain"] + labels
        print(f"\nfirst {ROWS_ON_SCREEN} images (EEG columns: Pz band power 4 to 8 s earlier, z-scores)")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(compact.head(ROWS_ON_SCREEN).round(2).to_string(index=False))


def main():
    os.makedirs(PRINT_DIR, exist_ok=True)
    choice = sys.argv[1] if len(sys.argv) > 1 else "sub01-scan01"
    if choice == "all":
        scans = pd.read_csv(os.path.join(OUT_DIR, "scans.csv"))
        for scan in scans[scans["aligned"]]["scan"]:
            print_scan(scan, show=False)
    else:
        print_scan(choice, show=True)


if __name__ == "__main__":
    main()
