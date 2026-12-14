"""Check _estimate_et_latency with synthetic data of known latency."""

import numpy as np

from mne_bids_pipeline.steps.preprocessing._05b_sync_eyelink import (
    _estimate_et_latency,
    _interp_nans,
)

rng = np.random.default_rng(42)
sfreq = 500.0
n = int(300 * sfreq)  # 5 minutes

# gaze: fixations with jumps (saccades) every 0.2-0.6 s
gaze = np.zeros(n)
pos, t = 0.0, 0
while t < n:
    dur = int(rng.uniform(0.2, 0.6) * sfreq)
    gaze[t : t + dur] = pos
    pos = rng.uniform(-400, 400)
    t += dur

# HEOG follows the gaze 56 ms later, inverted, other scale, with noise
true_latency = 0.056
shift = round(true_latency * sfreq)
heog = np.empty(n)
heog[shift:] = -0.05 * gaze[:-shift]
heog[:shift] = heog[shift]
heog += rng.normal(0, 5, n)

# blinks: NaN gaps in the gaze signal, bridged by interpolation
gaze_nan = gaze.copy()
for start in rng.integers(0, n - 100, 50):
    gaze_nan[start : start + 100] = np.nan
gaze_clean = _interp_nans(gaze_nan[np.newaxis])[0]

lat, r = _estimate_et_latency(heog, gaze_clean, sfreq)
print(f"estimated: {lat * 1000:.1f} ms (true {true_latency * 1000:.0f} ms), r = {r:.2f}")
assert abs(lat - true_latency) <= 2 / sfreq, "latency estimate is off"

# negative control: unrelated signals must give a low correlation
lat0, r0 = _estimate_et_latency(rng.normal(size=n), gaze_clean, sfreq)
print(f"unrelated: {lat0 * 1000:.1f} ms, r = {r0:.2f}")
assert r0 < 0.05, "correlation of unrelated signals too high"

print("All checks passed.")