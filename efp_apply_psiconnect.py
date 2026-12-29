"""Give the frozen reference a PsiConnect EEG recording and get estimated BOLD out.

Uses the shared fingerprint trained on NeuroBOLT (common_fingerprint.npz) on the
baseline resting EEG of one PsiConnect subject. No fMRI is used to make the
estimate. The output is what the model expects the fMRI signal to have been
doing DURING THE EEG RECORDING, one value every 2.1 s.

PsiConnect's fMRI was recorded on a different occasion, so the estimate cannot
be scored against it moment by moment. The subject's real posterior cingulate
signal is drawn underneath for a side-by-side look only.

Run:  ../.venv/bin/python efp_apply_psiconnect.py              (sub-PC002)
      ../.venv/bin/python efp_apply_psiconnect.py sub-PC010    (a named subject)

Status: UNTESTED (written 2026-10-01, not yet run).
"""

import configparser
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efp_model import DATA_DIR, OUT_DIR, T_R, band_series, window_index
from efp_prepare import band_power

PSI_DIR = "/path/to/datasets/psiconnect/ds006110"
PSI_EXPERIMENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                              "PsiConnect-DMN-EEG-vs-fMRI")
WINDOWS_CSV = os.path.join(PSI_EXPERIMENT, "03-eeg-source", "rest_windows.csv")
FMRI_NPZ = os.path.join(PSI_EXPERIMENT, "08-envelope-connectivity", "results", "fmri_series.npz")
FMRI_INFO = os.path.join(PSI_EXPERIMENT, "08-envelope-connectivity", "results",
                         "fmri_series_info.csv")
SESSION = "ses-01"                       # baseline, no dosing
ELECTRODE = "Pz"
PCC_COLUMN = 1                           # order in fmri_series.npz: mPFC, PCC, LIPC, RIPC
SAVE_DIR = os.path.join(OUT_DIR, "psiconnect")


def read_header(vhdr_path):
    """Return (data path, channel names, resolutions in uV, sampling rate) of a BrainVision file."""
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.optionxform = str
    with open(vhdr_path, encoding="utf-8") as handle:
        handle.readline()
        parser.read_string(handle.read().split("[Comment]")[0])
    common = parser["Common Infos"]
    entries = [parser["Channel Infos"][f"Ch{k + 1}"].split(",")
               for k in range(int(common["NumberOfChannels"]))]
    names = [e[0] for e in entries]
    resolutions = np.array([float(e[2] or 1) for e in entries])
    data_path = os.path.join(os.path.dirname(vhdr_path), common["DataFile"])
    return data_path, names, resolutions, 1e6 / float(common["SamplingInterval"])


def read_rest_channel(subject, channel):
    """The rest segment of one channel, in uV, as recorded (reference FCz), and its rate."""
    windows = pd.read_csv(WINDOWS_CSV)
    row = windows[(windows["subject"] == subject) & (windows["session"] == SESSION)
                  & (windows["status"] == "ok")]
    if row.empty:
        raise ValueError(f"{subject} has no usable baseline rest segment")
    vhdr = os.path.join(PSI_DIR, subject, SESSION, "eeg",
                        f"{subject}_{SESSION}_task-series_eeg.vhdr")
    data_path, names, resolutions, rate = read_header(vhdr)
    raw = np.memmap(data_path, dtype="<i2", mode="r").reshape(-1, len(names))
    first = int(round(float(row["start_s"].iloc[0]) * rate))
    last = int(round(float(row["end_s"].iloc[0]) * rate))
    index = names.index(channel)
    return raw[first:last, index].astype(np.float64) * resolutions[index], rate


def features(signal_uv, rate, model):
    """The same 240 predictors the model was trained on, z-scored within this recording."""
    times, freqs, power = band_power(signal_uv[None, :], rate)
    series = band_series(power[0], freqs, model["bands"])
    n_lags = int(model["n_lags"])
    sample_times = np.arange(T_R / 2, times[-1], T_R)
    last = window_index(times, sample_times, 0.0)
    keep = last >= n_lags - 1
    lags = last[keep, None] - np.arange(n_lags)[None, :]
    x = series[lags].reshape(keep.sum(), -1)
    return sample_times[keep], (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def draw(subject, table, real, real_tr, path):
    figure, axes = plt.subplots(2, 1, figsize=(13, 6.5))
    axes[0].plot(table["eeg_time_s"], table["estimated_Cingulate cortex posterior"],
                 color="#c0392b", label="posterior cingulate (estimated)")
    axes[0].plot(table["eeg_time_s"], table["estimated_global signal clean"],
                 color="#555555", linestyle="--", label="whole brain (estimated)")
    axes[0].set_title(f"{subject}: BOLD estimated from Pz EEG alone, during the EEG recording")
    axes[0].set_xlabel("time in the EEG rest segment (s)")
    axes[0].set_ylabel("estimated BOLD\n(model units)")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    if real is not None:
        axes[1].plot(np.arange(len(real)) * real_tr, zscore(real), color="#1f4e79")
        axes[1].set_title("The same person's measured posterior cingulate fMRI, recorded on a "
                          "different occasion: not comparable moment by moment")
    axes[1].set_xlabel("time in the fMRI scan (s)")
    axes[1].set_ylabel("measured BOLD (z)")
    figure.tight_layout()
    figure.savefig(path, dpi=160, transparent=True, bbox_inches="tight")
    plt.close(figure)


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "sub-PC002"
    os.makedirs(SAVE_DIR, exist_ok=True)
    model = np.load(os.path.join(DATA_DIR, "common_fingerprint.npz"))
    signal_uv, rate = read_rest_channel(subject, ELECTRODE)
    times, x = features(signal_uv, rate, model)
    table = pd.DataFrame({"eeg_time_s": np.round(times, 2)})
    for k, target in enumerate(model["targets"]):
        table[f"estimated_{target}"] = x @ model["weights"][k]
    real, real_tr = None, np.nan
    if os.path.isfile(FMRI_NPZ) and subject in np.load(FMRI_NPZ).files:
        real = np.load(FMRI_NPZ)[subject][:, PCC_COLUMN]
        info = pd.read_csv(FMRI_INFO).set_index("subject")
        real_tr = float(info.loc[subject, "t_r"])
    csv = os.path.join(SAVE_DIR, f"{subject}_estimated_bold.csv")
    png = os.path.join(SAVE_DIR, f"{subject}_estimated_bold.png")
    table.round(4).to_csv(csv, index=False)
    draw(subject, table, real, real_tr, png)

    pcc = table["estimated_Cingulate cortex posterior"]
    whole = table["estimated_global signal clean"]
    print(f"{subject}: EEG rest segment {len(signal_uv) / rate:.0f} s at {rate:g} Hz, electrode {ELECTRODE}")
    print(f"estimates produced: {len(table)} (one every {T_R} s, the first after 12 s of EEG)")
    print(f"spread of the posterior cingulate estimate: {pcc.std():.3f} model units "
          f"(a perfect prediction would have spread 1.0)")
    print(f"correlation between the posterior cingulate and whole-brain estimates: "
          f"{np.corrcoef(pcc, whole)[0, 1]:+.3f}")
    print("score against measured fMRI: not possible, the fMRI was recorded on another occasion")
    print(f"table : {csv}\nfigure: {png}")
    print("\nfirst 20 estimates:")
    print(table.head(20).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
