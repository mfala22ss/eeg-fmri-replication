"""The learned EEG-to-BOLD relationship written as a function of frequency and time.

Two forms of the same thing:

kernel(f, tau)           the learned weight for an EEG rhythm at frequency f (Hz),
                         tau seconds before the fMRI sample. Exact: read straight
                         from the saved weights.
kernel_compact(f, tau)   the same surface approximated as a(f) * g(tau):
                         one band profile times one time curve, with the time
                         curve written as a difference of two gamma densities
                         (the form SPM uses for its haemodynamic response).

bold_estimate(z, target) applies the exact kernel to band power over time:
                         estimate(t) = sum over bands and delays of
                                       kernel(band, delay) * z(band, t - delay)

Measured on 2026-10-01 from common_fingerprint.npz: the a(f) * g(tau) form holds
68.5% of the weight surface for the whole-brain signal and 72.7% for the
posterior cingulate. The time curve is cut off at 12 s while still falling, so
the gamma parameters describe 0 to 12 s only and must not be extrapolated.

Status: UNTESTED as a module (written 2026-10-01). The numbers in GAMMA_FIT
were computed once and copied here.
"""

import os

import numpy as np
from scipy.stats import gamma

MODEL_PATH = "/path/to/datasets/neurobolt/derived/common_fingerprint.npz"

# amplitude, shape, scale of the early gamma; then the same for the late one
GAMMA_FIT = {
    "global signal clean": (0.382, 1.55, 6.14, 0.878, 3.85, 3.48),
    "Cingulate cortex posterior": (0.156, 1.02, 10.00, 0.368, 5.90, 2.24),
}


def load(target):
    """Return (weights as delays x bands, band edges in Hz, seconds between delays)."""
    model = np.load(MODEL_PATH)
    row = [str(t) for t in model["targets"]].index(target)
    n_lags = int(model["n_lags"])
    return model["weights"][row].reshape(n_lags, -1), model["bands"], float(model["step"])


def band_of(f, bands):
    """Index of the band containing frequency f, or None outside 1 to 45 Hz."""
    for index, (low, high) in enumerate(bands):
        if low - 0.5 <= f < high + 0.5:
            return index
    return None


def kernel(f, tau, target="global signal clean"):
    """Exact learned weight for frequency f (Hz) at tau seconds before the fMRI sample."""
    weights, bands, step = load(target)
    band, delay = band_of(f, bands), int(round(tau / step))
    if band is None or not 0 <= delay < len(weights):
        return 0.0
    return float(weights[delay, band])


def profiles(target):
    """Band profile a and time profile g from the first singular component."""
    weights, bands, step = load(target)
    u, s, vt = np.linalg.svd(weights, full_matrices=False)
    g, a = u[:, 0] * s[0], vt[0]
    if g[np.argmax(np.abs(g))] > 0:          # sign convention: the late lobe is negative
        g, a = -g, -a
    return a, g, bands, step


def time_curve(tau, target="global signal clean"):
    """g(tau): difference of two gamma densities, valid for 0 <= tau < 12 s."""
    amp1, shape1, scale1, amp2, shape2, scale2 = GAMMA_FIT[target]
    tau = np.asarray(tau, dtype=float)
    curve = (amp1 * gamma.pdf(tau + 1e-9, shape1, scale=scale1)
             - amp2 * gamma.pdf(tau + 1e-9, shape2, scale=scale2))
    return np.where((tau >= 0) & (tau < 12), curve, 0.0)


def kernel_compact(f, tau, target="global signal clean"):
    """Approximate weight a(f) * g(tau)."""
    a, _, bands, _ = profiles(target)
    band = band_of(f, bands)
    return 0.0 if band is None else float(a[band] * time_curve(tau, target))


def bold_estimate(z, target="global signal clean"):
    """Apply the exact kernel.

    z is band power over time, shape (time steps, 10 bands), one row every 0.5 s,
    already z-scored within the recording. Returns one estimate per time step
    from the first step that has 12 s of history.
    """
    weights, _, _ = load(target)
    n_lags = len(weights)
    return np.array([np.sum(weights * z[t - np.arange(n_lags)])
                     for t in range(n_lags - 1, len(z))])


if __name__ == "__main__":
    for name in GAMMA_FIT:
        print(name)
        for f in (4, 11, 17, 21):
            row = "  ".join(f"{kernel(f, tau, name) * 1000:+6.1f}" for tau in (0, 2, 4, 6, 8, 10))
            print(f"  {f:>2} Hz, weight x1000 at 0,2,4,6,8,10 s before:  {row}")
