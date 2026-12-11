"""Numerical sanity checks on a `run_simulation` result (no LLM involved)."""
from __future__ import annotations

import math

# (low, high) plausible ranges for an adult closed-loop model; outside means the run is suspect.
RANGES = {
    "systolic_bp_mmHg": (40, 300),
    "diastolic_bp_mmHg": (10, 200),
    "mean_arterial_bp_mmHg": (20, 250),
    "edv_mL": (30, 400),
    "esv_mL": (5, 350),
    "stroke_volume_mL": (5, 200),
    "ejection_fraction_pct": (5, 90),
    "cardiac_output_L_min": (0.5, 20),
}
MAX_BEAT_DRIFT_MMHG = 5.0  # first vs last arterial pressure of the final beat (periodic steady state)


def validate_result(result: dict) -> list[str]:
    """Return a list of problems; an empty list means the result passed."""
    issues: list[str] = []
    metrics = result.get("metrics", {})
    for name, (lo, hi) in RANGES.items():
        v = metrics.get(name)
        if v is None or not math.isfinite(v):
            issues.append(f"{name} is missing or not finite")
        elif not lo <= v <= hi:
            issues.append(f"{name}={v:.1f} outside plausible range [{lo}, {hi}]")
    if not issues:
        if metrics["diastolic_bp_mmHg"] >= metrics["systolic_bp_mmHg"]:
            issues.append("diastolic pressure >= systolic pressure")
        if metrics["esv_mL"] >= metrics["edv_mL"]:
            issues.append("ESV >= EDV")
    wave = result.get("waveforms", {})
    for key in ("time", "p_LV", "V_LV", "p_AR_SYS"):
        arr = wave.get(key)
        if arr is None or len(arr) < 10 or not all(math.isfinite(x) for x in arr):
            issues.append(f"waveform '{key}' is missing, too short or contains NaN/inf")
    if not issues:
        drift = abs(float(wave["p_AR_SYS"][-1]) - float(wave["p_AR_SYS"][0]))
        if drift > MAX_BEAT_DRIFT_MMHG:
            issues.append(f"not at periodic steady state (beat drift {drift:.1f} mmHg)")
    return issues
