"""Does the fingerprint work on people it was not trained on?

The first analysis (efp_model.py) fitted one model per scan. Here one common
model is trained on all scans except one person's, then asked to predict that
person's fMRI from their EEG. Every person is left out in turn. This is the
test with a true answer to score against, because NeuroBOLT recorded EEG and
fMRI together.

It also trains the common fingerprint on everyone and saves it, so it can be
applied to EEG from another dataset (efp_apply_psiconnect.py).

Primary test (fixed before looking at results):
    common fingerprint -> 'Cingulate cortex posterior' in the left-out person.
    Group mean of the correlation, against a time-shift null.

Run:  ../.venv/bin/python efp_transfer.py

Status: UNTESTED (written 2026-10-01, not yet run).
"""

import os

import numpy as np
import pandas as pd

from efp_model import (ALPHAS, DATA_DIR, MIN_SHIFT_VOLUMES, N_SURROGATES, OUT_DIR, PRIMARY, SEED,
                       build_design, by_subject, column_correlation, ridge_path, target_columns)

N_INNER_GROUPS = 4


def zscore(x):
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)


def load_scans():
    """Return {scan: (features, targets)} z-scored within scan, target names, a design."""
    scans = pd.read_csv(os.path.join(OUT_DIR, "scans.csv"))
    loaded, names, design = {}, None, None
    for scan in scans[scans["aligned"]]["scan"]:
        design = build_design(scan)
        names, columns = target_columns(design["regions"])
        loaded[scan] = (zscore(design["efp"]),
                        zscore(design["bold"][:, columns].astype(np.float64)))
    return loaded, names, design


def stack(loaded, scans):
    return (np.vstack([loaded[s][0] for s in scans]), np.vstack([loaded[s][1] for s in scans]))


def choose_alpha(loaded, subjects):
    """Alpha index per target, by leaving groups of people out inside the training set."""
    errors = 0
    for group in np.array_split(np.array(sorted(subjects)), N_INNER_GROUPS):
        inside = [s for s in loaded if s.split("-")[0] in group]
        outside = [s for s in loaded if s.split("-")[0] in subjects and s not in inside]
        x_fit, y_fit = stack(loaded, outside)
        x_val, y_val = stack(loaded, inside)
        errors = errors + ((ridge_path(x_fit, y_fit, x_val) - y_val[None]) ** 2).mean(axis=1)
    return errors.argmin(axis=0)


def predict(loaded, train_subjects, x_new):
    """Predictions for x_new (time x targets) from a model trained on train_subjects."""
    choice = choose_alpha(loaded, train_subjects)
    train = [s for s in loaded if s.split("-")[0] in train_subjects]
    path = ridge_path(*stack(loaded, train), x_new)
    return path[choice, :, np.arange(len(choice))].T


def leave_one_person_out(loaded, names, rng):
    subjects = sorted({s.split("-")[0] for s in loaded})
    rows, nulls = [], []
    for held_out in subjects:
        others = [s for s in subjects if s != held_out]
        for scan in [s for s in loaded if s.split("-")[0] == held_out]:
            x, y = loaded[scan]
            predicted = predict(loaded, others, x)
            real = column_correlation(predicted, y)
            shifts = rng.integers(MIN_SHIFT_VOLUMES, len(y) - MIN_SHIFT_VOLUMES, N_SURROGATES)
            null = np.array([column_correlation(predicted, np.roll(y, int(s), axis=0))
                             for s in shifts])
            row = {"scan": scan, "subject": held_out}
            row.update({name: real[k] for k, name in enumerate(names)})
            rows.append(row)
            nulls.append(null)
            print(f"{scan}  left-out prediction of {PRIMARY}: r = {real[0]:+.3f}", flush=True)
    return pd.DataFrame(rows), np.array(nulls)


def report(table, nulls, names):
    subjects = table["subject"].to_numpy()
    rows = []
    for k, name in enumerate(names):
        observed = by_subject(table[name], subjects).mean()
        surrogate = np.array([by_subject(nulls[:, s, k], subjects).mean()
                              for s in range(N_SURROGATES)])
        p = (np.sum(surrogate >= observed) + 1) / (N_SURROGATES + 1)
        positive = int((table[name] > 0).sum())
        label = "PRIMARY " if name == PRIMARY else "control "
        rows.append({"test": f"{label}common fingerprint, left-out person -> {name}",
                     "mean_r": round(observed, 3), "p": round(float(p), 4),
                     "scans_with_positive_r": f"{positive}/{len(table)}"})
    return pd.DataFrame(rows)


def save_common_model(loaded, names, design):
    """Train on everyone and save the weights for use on other EEG."""
    subjects = sorted({s.split("-")[0] for s in loaded})
    choice = choose_alpha(loaded, subjects)
    x, y = stack(loaded, list(loaded))
    weights = []
    for k in range(len(names)):
        gram = x.T @ x + ALPHAS[choice[k]] * np.eye(x.shape[1])
        weights.append(np.linalg.solve(gram, x.T @ y[:, k]))
    path = os.path.join(DATA_DIR, "common_fingerprint.npz")
    np.savez(path, weights=np.array(weights), targets=np.array(names),
             bands=np.array(design["bands"]), n_lags=design["n_lags"], step=design["step"])
    print(f"\ncommon fingerprint (trained on all {len(subjects)} people) saved to {path}")


def main():
    rng = np.random.default_rng(SEED)
    loaded, names, design = load_scans()
    table, nulls = leave_one_person_out(loaded, names, rng)
    table.to_csv(os.path.join(OUT_DIR, "transfer_scans.csv"), index=False)
    summary = report(table, nulls, names)
    summary.to_csv(os.path.join(OUT_DIR, "transfer_results.csv"), index=False)
    print(f"\nsubjects: {table['subject'].nunique()}   scans: {len(table)}")
    print(summary.to_string(index=False))
    own = pd.read_csv(os.path.join(OUT_DIR, "efp_scans.csv"))
    print(f"\nfor comparison, each scan's own model scored a mean of "
          f"{by_subject(own[f'efp | {PRIMARY}'], own['subject'].to_numpy()).mean():.3f} "
          f"on {PRIMARY}")
    save_common_model(loaded, names, design)


if __name__ == "__main__":
    main()
