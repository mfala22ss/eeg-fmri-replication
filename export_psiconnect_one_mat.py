"""Export one PsiConnect person (baseline rest) to .mat for psiconnect_one_grid.m.

EEG: Pz voltage of the baseline rest segment, as recorded (reference FCz, no cleaning), 500 Hz, about 300 s.
fMRI: the four default mode node series (mPFC, PCC, LIPC, RIPC) from 08-envelope-connectivity, TR 0.91 s,
504 volumes. EEG and fMRI were recorded on DIFFERENT occasions, so they share no clock.

Also prints, for checking the MATLAB output, the mean % share of each band over the whole rest segment,
using the same spectrogram steps as the .m file (1 s Hann windows every 0.5 s, mean removed, 1-45 Hz).

Run: ../.venv/bin/python -u export_psiconnect_one_mat.py [sub-PC002]
Writes ../EFP-Confounds/results/psiconnect_<subject>.mat
Status: TESTED 2026-10-04 (sub-PC002).
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.io import savemat

import efp_apply_psiconnect as psi
from efp_prepare import band_power

SUBJECT = sys.argv[1] if len(sys.argv) > 1 else "sub-PC002"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "EFP-Confounds", "results", f"psiconnect_{SUBJECT}.mat")
BANDS = np.load("/path/to/datasets/neurobolt/derived/common_fingerprint.npz")["bands"].astype(float)
NODES = ["mPFC", "PCC", "LIPC", "RIPC"]


def main():
    v, rate = psi.read_rest_channel(SUBJECT, "Pz")
    fmri = np.load(psi.FMRI_NPZ)[SUBJECT].astype(float)
    tr = float(pd.read_csv(psi.FMRI_INFO).set_index("subject").loc[SUBJECT, "t_r"])
    times, freqs, power = band_power(v[None, :], rate)
    bp = np.column_stack([power[0][:, (freqs >= lo) & (freqs <= hi)].sum(1) for lo, hi in BANDS])
    share = 100 * bp / bp.sum(1, keepdims=True)
    print(f"{SUBJECT}: EEG {len(v) / rate:.1f} s at {rate:g} Hz, {len(times)} windows; fMRI {fmri.shape[0]} volumes, TR {tr} s")
    print("whole-segment mean % share:", "  ".join(f"{lo:g}-{hi:g}: {s:.1f}" for (lo, hi), s in zip(BANDS, share.mean(0))))
    savemat(OUT, {"subject": SUBJECT, "voltage_uV": v, "fs": float(rate), "bands": BANDS,
                  "fmri": fmri, "fmri_TR": tr, "nodes": np.array(NODES, dtype=object)}, do_compression=True)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
