"""EEG fingerprint of posterior cingulate fMRI activity, NeuroBOLT rest data.

Time-resolved, as in Meir-Hasson et al. 2014 (doi 10.1016/j.neuroimage.2013.11.004;
method details from Meir-Hasson et al. 2016, doi 10.1371/journal.pone.0154968):
band power at one electrode (Pz) over the preceding 12 s predicts a region's
fMRI signal, by ridge regression, scored on held-out time within each scan.

Primary test (fixed before looking at results):
    Pz fingerprint -> 'Cingulate cortex posterior'. Group mean of the held-out
    correlation, against a null made by shifting the fMRI signal in time.
Baselines and control regions are printed and labelled.

Run:  ../.venv/bin/python efp_model.py

Status: UNTESTED (written 2026-10-01, not yet run).
"""

import json
import os

import numpy as np
import pandas as pd

DATA_DIR = "/path/to/datasets/neurobolt/derived"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results")

ELECTRODE = "Pz"
PRIMARY = "Cingulate cortex posterior"
CONTROLS = ["global signal clean", "Calcarine cortex posterior", "Heschl"]   # matched by prefix
T_R = 2.1
WINDOW_S = 1.0                   # length of one band-power window, as in efp_prepare.py
HISTORY_S = 12.0                # Meir-Hasson et al. 2016: 12 s of EEG per prediction
FIXED_DELAY_S = (4.0, 8.0)       # the single pre-defined delay used by the baselines
ROBUST_LIMIT = 4.0               # band power clipped at this many robust SDs
N_OUTER, N_INNER = 5, 4
PURGE_VOLUMES = 10               # 21 s kept out of training on each side of held-out time
ALPHAS = np.logspace(-1, 5, 13)
MIN_SHIFT_VOLUMES = 30           # surrogate shifts are at least 63 s
N_SURROGATES = 100
N_SIGN_FLIPS = 10000
SEED = 20261001


def band_series(power, freqs, bands):
    """Log band power over time (time x bands), clipped at ROBUST_LIMIT robust SDs."""
    columns = [power[:, (freqs >= a) & (freqs <= b)].sum(axis=1) for a, b in bands]
    x = np.log(np.column_stack(columns))
    centre = np.median(x, axis=0)
    spread = 1.4826 * np.median(np.abs(x - centre), axis=0) + 1e-12
    return np.clip(x, centre - ROBUST_LIMIT * spread, centre + ROBUST_LIMIT * spread)


def window_index(window_times, sample_times, seconds_before):
    """Index of the last window centred at or before each (sample time - seconds_before)."""
    return np.searchsorted(window_times, sample_times - seconds_before, side="right") - 1


def build_design(scan):
    """Return a dict of feature matrices and targets for the volumes with full history."""
    with open(os.path.join(DATA_DIR, "bands.json")) as handle:
        bands = json.load(handle)
    data = np.load(os.path.join(DATA_DIR, f"{scan}.npz"))
    channels = list(data["channels"])
    series = band_series(data["power"][channels.index(ELECTRODE)], data["freqs"], bands)
    step = float(np.median(np.diff(data["window_times"])))
    n_lags = int(round(HISTORY_S / step))
    sample_times = data["trigger_times"] + T_R / 2
    last = window_index(data["window_times"], sample_times, 0.0)
    keep = last >= n_lags - 1
    lags = last[keep, None] - np.arange(n_lags)[None, :]
    near = window_index(data["window_times"], sample_times[keep], FIXED_DELAY_S[0])
    far = window_index(data["window_times"], sample_times[keep], FIXED_DELAY_S[1])
    fixed = np.array([series[max(f, 0):n + 1].mean(axis=0) for f, n in zip(far, near)])
    ratio = np.array([data["theta_alpha"][:, max(f, 0):n + 1].mean(axis=1)
                      for f, n in zip(far, near)])
    regions = [str(r) for r in data["regions"]]
    centres, half = data["window_times"], WINDOW_S / 2
    spans = {"image": np.flatnonzero(keep) + 1,                       # 1-based image number
             "now_from": centres[last[keep]] - half, "now_to": centres[last[keep]] + half,
             "earlier_from": centres[np.maximum(far, 0)] - half, "earlier_to": centres[near] + half}
    return {"efp": series[lags].reshape(keep.sum(), -1), "fixed": fixed, "ratio": ratio,
            "spans": spans,
            "bold": data["bold"][keep], "regions": regions, "times": sample_times[keep],
            "bands": bands, "n_lags": n_lags, "step": step}


def blocks(n, k):
    edges = np.linspace(0, n, k + 1).astype(int)
    return [np.arange(a, b) for a, b in zip(edges[:-1], edges[1:])]


def purge(train, test):
    """Drop training points within PURGE_VOLUMES of the held-out block."""
    return train[(train < test[0] - PURGE_VOLUMES) | (train > test[-1] + PURGE_VOLUMES)]


def ridge_path(x_train, y_train, x_test):
    """Predictions for every alpha: array (alphas, test points, targets)."""
    mean, scale = x_train.mean(axis=0), x_train.std(axis=0) + 1e-12
    y_mean = y_train.mean(axis=0)
    u, s, vt = np.linalg.svd((x_train - mean) / scale, full_matrices=False)
    projected = u.T @ (y_train - y_mean)
    scores = ((x_test - mean) / scale) @ vt.T
    shrink = s[None, :] / (s[None, :] ** 2 + ALPHAS[:, None])
    return np.einsum("tk,ak,kc->atc", scores, shrink, projected) + y_mean


def column_correlation(a, b):
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    return (a * b).sum(axis=0) / (np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0)) + 1e-12)


def best_alpha(x, y, train):
    """Inner loop: index of the alpha with the lowest held-out error, per target column."""
    errors = np.zeros((len(ALPHAS), y.shape[1]))
    for chunk in np.array_split(train, N_INNER):
        fit = purge(train, chunk)
        errors += ((ridge_path(x[fit], y[fit], x[chunk]) - y[chunk][None]) ** 2).mean(axis=1)
    return errors.argmin(axis=0)


def cv_ridge(x, y):
    """Mean held-out correlation per target column (Fisher-averaged over outer folds)."""
    everything, z = np.arange(len(y)), []
    for test in blocks(len(y), N_OUTER):
        train = purge(everything, test)
        choice = best_alpha(x, y, train)
        path = ridge_path(x[train], y[train], x[test])
        predicted = path[choice, :, np.arange(y.shape[1])].T
        z.append(np.arctanh(np.clip(column_correlation(predicted, y[test]), -0.999, 0.999)))
    return np.tanh(np.mean(z, axis=0))


def cv_best_single(candidates, y):
    """Baseline: best single candidate chosen on the training part, then a straight line."""
    everything, z = np.arange(len(y)), []
    for test in blocks(len(y), N_OUTER):
        train = purge(everything, test)
        r = [abs(np.corrcoef(candidates[train, k], y[train])[0, 1])
             for k in range(candidates.shape[1])]
        best = int(np.argmax(r))
        slope, intercept = np.polyfit(candidates[train, best], y[train], 1)
        z.append(np.arctanh(np.clip(np.corrcoef(slope * candidates[test, best] + intercept,
                                                y[test])[0, 1], -0.999, 0.999)))
    return float(np.tanh(np.mean(z)))


def target_columns(regions):
    names = [PRIMARY] + [next(r for r in regions if r.startswith(c)) for c in CONTROLS]
    return names, [regions.index(n) for n in names]


def analyse_scan(scan, rng):
    """Return (row of held-out correlations, surrogate matrix, fingerprint weights)."""
    design = build_design(scan)
    names, columns = target_columns(design["regions"])
    y = design["bold"][:, columns].astype(np.float64)
    shifts = rng.integers(MIN_SHIFT_VOLUMES, len(y) - MIN_SHIFT_VOLUMES, N_SURROGATES)
    shifted = np.column_stack([np.roll(y, int(s), axis=0) for s in shifts])
    real = cv_ridge(design["efp"], y)
    null = cv_ridge(design["efp"], shifted).reshape(N_SURROGATES, len(names))
    row = {"scan": scan, "subject": scan.split("-")[0], "n_volumes": len(y)}
    for k, name in enumerate(names):
        row[f"efp | {name}"] = real[k]
        row[f"null95 | {name}"] = float(np.quantile(null[:, k], 0.95))
    row[f"fixed-delay 10 bands | {PRIMARY}"] = cv_ridge(design["fixed"], y[:, :1])[0]
    row[f"theta/alpha best electrode | {PRIMARY}"] = cv_best_single(design["ratio"], y[:, 0])
    alpha = ALPHAS[best_alpha(design["efp"], y[:, :1], np.arange(len(y)))[0]]
    x = design["efp"]
    xs = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)
    beta = np.linalg.solve(xs.T @ xs + alpha * np.eye(xs.shape[1]), xs.T @ (y[:, 0] - y[:, 0].mean()))
    return row, null, beta.reshape(design["n_lags"], len(design["bands"])), names, design


def by_subject(values, subjects):
    return pd.Series(values).groupby(pd.Series(subjects).to_numpy()).mean().to_numpy()


def sign_flip_p(differences, rng):
    """Two-sided paired test across subjects by random sign flips."""
    observed = abs(differences.mean())
    flips = rng.choice([-1.0, 1.0], size=(N_SIGN_FLIPS, len(differences)))
    return float((np.sum(np.abs((flips * differences).mean(axis=1)) >= observed) + 1)
                 / (N_SIGN_FLIPS + 1))


def group_report(table, nulls, names, rng):
    subjects = table["subject"].to_numpy()
    rows = []
    for k, name in enumerate(names):
        observed = by_subject(table[f"efp | {name}"], subjects).mean()
        surrogate = np.array([by_subject(nulls[:, s, k], subjects).mean()
                              for s in range(N_SURROGATES)])
        p = (np.sum(surrogate >= observed) + 1) / (N_SURROGATES + 1)
        above = int((table[f"efp | {name}"] > table[f"null95 | {name}"]).sum())
        label = "PRIMARY " if name == PRIMARY else "control "
        rows.append({"test": f"{label}fingerprint -> {name}", "mean_r": round(observed, 3),
                     "p": round(float(p), 4), "scans_above_own_null": f"{above}/{len(table)}"})
    efp = by_subject(table[f"efp | {PRIMARY}"], subjects)
    for baseline in (f"fixed-delay 10 bands | {PRIMARY}", f"theta/alpha best electrode | {PRIMARY}"):
        other = by_subject(table[baseline], subjects)
        rows.append({"test": f"baseline {baseline.split(' | ')[0]} (p: fingerprint vs baseline)",
                     "mean_r": round(other.mean(), 3), "p": round(sign_flip_p(efp - other, rng), 4),
                     "scans_above_own_null": ""})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    scans = pd.read_csv(os.path.join(OUT_DIR, "scans.csv"))
    usable = scans[scans["aligned"]]["scan"].to_list()
    print(f"{len(usable)} of {len(scans)} scans have triggers matching the fMRI rows")
    rows, nulls, weights = [], [], []
    for scan in usable:
        row, null, beta, names, design = analyse_scan(scan, rng)
        rows.append(row)
        nulls.append(null)
        weights.append(beta)
        print(f"{scan}  volumes {row['n_volumes']}  fingerprint r = {row[f'efp | {PRIMARY}']:+.3f}"
              f"  (own null 95% = {row[f'null95 | {PRIMARY}']:.3f})", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "efp_scans.csv"), index=False)
    report = group_report(table, np.array(nulls), names, rng)
    report.to_csv(os.path.join(OUT_DIR, "efp_results.csv"), index=False)
    print(f"\nsubjects: {table['subject'].nunique()}   scans: {len(table)}")
    print(report.to_string(index=False))
    delays = [f"{design['step'] * k:g}s" for k in range(design["n_lags"])]
    bands = [f"{a:g}-{b:g}Hz" for a, b in design["bands"]]
    fingerprint = pd.DataFrame(np.mean(weights, axis=0).T, index=bands, columns=delays)
    fingerprint.round(4).to_csv(os.path.join(OUT_DIR, "efp_fingerprint.csv"))
    print("\nmean fingerprint weights saved to results/efp_fingerprint.csv "
          "(rows: bands, columns: seconds before the fMRI sample)")


if __name__ == "__main__":
    main()
