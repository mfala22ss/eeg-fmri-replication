"""Prepare every NeuroBOLT scan for the EEG fingerprint model.

For each scan: read the EEG (EEGLAB .set header, .fdt samples), compute band
power over time for every scalp channel, read the fMRI region table, and work
out when each fMRI image was taken from the scanner triggers in the EEG file.
One .npz per scan is written, plus the frequency bands shared by all scans.

Run:  ../.venv/bin/python efp_prepare.py

Status: UNTESTED as a whole (written 2026-10-01). The file-reading steps were
checked against one sample pair, sub01-scan01.
"""

import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat

DATA_DIR = "/path/to/datasets/neurobolt"
OUT_DIR = os.path.join(DATA_DIR, "derived")
HERE = os.path.dirname(os.path.abspath(__file__))

NON_SCALP_PREFIXES = ("EOG", "EMG", "ECG")
TRIGGER = "R149"                 # one per fMRI image; 525 samples apart in sub01-scan01
T_R = 2.1                        # seconds, dataset page
WINDOW_S = 1.0                   # spectrogram window
HOP_S = 0.5                      # spectrogram step: band power twice a second
FREQ_HZ = (1.0, 45.0)
N_BANDS = 10
THETA_HZ, ALPHA_HZ = (4.0, 7.0), (8.0, 13.0)
ALLOWED_PICKLE_GLOBALS = {            # measured on sub01-scan01, 2026-10-01
    ("builtins", "slice"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.numeric", "_frombuffer"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
}


class TableOnlyUnpickler(pickle.Unpickler):
    """Loads a pandas table and nothing else.

    A pickle can run code when opened. This loader accepts only the eleven
    components that the sample file (sub01-scan01) asks for, all of them
    pandas and numpy data-container builders, and refuses any other request.
    """

    def find_class(self, module, name):
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(f"refused to load {module}.{name}")
        return super().find_class(module, name)


def read_table(path):
    with open(path, "rb") as handle:
        table = TableOnlyUnpickler(handle).load()
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{path} did not contain a table")
    return table


def read_eeg(set_path):
    """Return (channels x samples array, labels, rate, trigger samples, 0-based)."""
    header = loadmat(set_path, squeeze_me=True, struct_as_record=False)
    n_channels, n_samples = int(header["nbchan"]), int(header["pnts"])
    fdt = os.path.join(os.path.dirname(set_path), str(header["datfile"]))
    data = np.memmap(fdt, dtype="<f4", mode="r").reshape(n_samples, n_channels).T
    labels = [str(c.labels) for c in np.atleast_1d(header["chanlocs"])]
    triggers = np.array([float(e.latency) - 1 for e in np.atleast_1d(header["event"])
                         if str(e.type) == TRIGGER])
    return data, labels, float(header["srate"]), triggers


def band_power(data, rate):
    """Power over time. Returns (window centre times, frequencies, channels x time x freq)."""
    step, window = int(round(HOP_S * rate)), int(round(WINDOW_S * rate))
    freqs, times, power = signal.spectrogram(
        np.asarray(data, dtype=np.float64), fs=rate, window="hann", nperseg=window,
        noverlap=window - step, detrend="constant", scaling="density", axis=-1)
    keep = (freqs >= FREQ_HZ[0]) & (freqs <= FREQ_HZ[1])
    return times, freqs[keep], np.transpose(power[:, keep, :], (0, 2, 1))


def log_ratio(power, freqs, numerator, denominator):
    top = power[..., (freqs >= numerator[0]) & (freqs <= numerator[1])].sum(axis=-1)
    bottom = power[..., (freqs >= denominator[0]) & (freqs <= denominator[1])].sum(axis=-1)
    return np.log(top / bottom)


def prepare_scan(set_path):
    """Write one .npz for a scan. Returns a row for the summary table."""
    scan = os.path.basename(set_path).replace("_eeg.set", "")
    pkl = os.path.join(DATA_DIR, "fMRI_difumo64", f"{scan}_difumo64_roi.pkl")
    bold = read_table(pkl)
    data, labels, rate, triggers = read_eeg(set_path)
    scalp = [i for i, name in enumerate(labels) if not name.upper().startswith(NON_SCALP_PREFIXES)]
    times, freqs, power = band_power(data[scalp], rate)
    spacing = float(np.median(np.diff(triggers))) / rate if len(triggers) > 1 else np.nan
    aligned = len(triggers) == len(bold) and abs(spacing - T_R) < 0.01
    np.savez_compressed(
        os.path.join(OUT_DIR, f"{scan}.npz"),
        window_times=times, freqs=freqs, power=power.astype(np.float32),
        theta_alpha=log_ratio(power, freqs, THETA_HZ, ALPHA_HZ).astype(np.float32),
        channels=np.array([labels[i] for i in scalp]), trigger_times=triggers / rate,
        bold=bold.to_numpy(dtype=np.float32), regions=np.array(bold.columns, dtype=str))
    return {"scan": scan, "subject": scan.split("-")[0], "rate_hz": rate,
            "eeg_seconds": round(data.shape[1] / rate, 1), "n_triggers": len(triggers),
            "trigger_spacing_s": round(spacing, 4), "n_volumes": len(bold), "aligned": aligned}


def equal_area_bands(mean_log_spectrum, freqs):
    """Band edges (Hz) that split the area under the mean log spectrum into N_BANDS."""
    area = mean_log_spectrum - mean_log_spectrum.min()
    cumulative = np.cumsum(area) / area.sum()
    cuts = np.searchsorted(cumulative, np.arange(1, N_BANDS) / N_BANDS)
    edges = np.concatenate([[0], cuts + 1, [len(freqs)]])
    return [[float(freqs[a]), float(freqs[b - 1])] for a, b in zip(edges[:-1], edges[1:])]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, spectra = [], []
    for set_path in sorted(glob.glob(os.path.join(DATA_DIR, "EEG_set", "*_eeg.set"))):
        row = prepare_scan(set_path)
        rows.append(row)
        saved = np.load(os.path.join(OUT_DIR, f"{row['scan']}.npz"))
        pz = list(saved["channels"]).index("Pz")
        spectra.append(np.log(saved["power"][pz]).mean(axis=0))
        print(f"{row['scan']}  EEG {row['eeg_seconds']} s  triggers {row['n_triggers']}"
              f"  volumes {row['n_volumes']}  aligned {row['aligned']}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(HERE, "results", "scans.csv"), index=False)
    bands = equal_area_bands(np.mean(spectra, axis=0), saved["freqs"])
    with open(os.path.join(OUT_DIR, "bands.json"), "w") as handle:
        json.dump(bands, handle)
    print(f"\n{len(table)} scans, {int(table['aligned'].sum())} with triggers matching the fMRI rows")
    print("bands (Hz):", ", ".join(f"{a:g}-{b:g}" for a, b in bands))


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    main()
