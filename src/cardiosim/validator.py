"""Numerical and physical sanity checks on a `run_simulation` result (no LLM involved).

Four groups of checks, each returning plain-language issues for a clinician-engineer:

1. Ranges: every headline metric is finite and inside a plausible adult range (`RANGES`).
2. Consistency: systolic > diastolic pressure, EDV > ESV, waveforms present and finite.
3. Periodic steady state: the final beat closes on itself and repeats the beat before it.
4. Physics (only if the result carries the "physics" block): blood-volume conservation, flow
   balance across the left heart, and valve behaviour.

`validate_result` returns an empty list when the result can be trusted.
"""
from __future__ import annotations

import math

import numpy as np

# (low, high) plausible ranges for an adult closed-loop model; outside means the run is suspect.
# The new entries (pulse pressure onwards) bracket the extremes seen in the solver benchmark
# (every parameter at its schema limit, 48/75/180 bpm: PP 5.3-120 mmHg, peak LV pressure
# 74-256 mmHg, peak aortic flow 360-2023 mL/s, stroke work 0.28-1.40 J) with margin.
# Only one benchmark scenario leaves RANGES: systemic arterial resistance x4 at 180 bpm settles
# at a diastolic pressure of 238 mmHg, which is rightly reported as implausible.
RANGES = {
    "systolic_bp_mmHg": (40, 300),
    "diastolic_bp_mmHg": (10, 200),
    "mean_arterial_bp_mmHg": (20, 250),
    "edv_mL": (30, 400),
    "esv_mL": (5, 350),
    "stroke_volume_mL": (5, 200),
    "ejection_fraction_pct": (5, 90),
    "cardiac_output_L_min": (0.5, 20),
    "pulse_pressure_mmHg": (2, 160),
    "peak_lv_pressure_mmHg": (40, 320),
    "peak_aortic_flow_mL_s": (50, 3000),
    "stroke_work_J": (0.02, 4.0),
    "heart_rate_bpm": (30, 220),
}
# ------------------------------------------------------------------- periodic steady state
# Calibrated against a settled reference (forward Euler 0.25 ms, 80 s) for 51 hard scenarios x
# 5 solver settings x 5 run lengths (1260 runs). The error of a run is dominated by how far it is
# from steady state, not by the solver: at equal length Euler 1 ms, Euler 0.5 ms, BDF and LSODA
# agree within ~0.3 %. A beat-to-beat MAP check alone is not enough: with 1 mmHg it accepted
# runs whose cardiac output was 24 % off (systemic venous resistance x4 still draining the
# venous pool, MAP changing only 0.27 mmHg per beat). LV volume closure catches that.
MAX_BEAT_DRIFT_MMHG = 5.0  # first vs last arterial pressure of the final beat
MAX_BEAT_TO_BEAT_MAP_MMHG = 0.5  # mean arterial pressure, last beat vs the beat before it
# |V_LV(end) - V_LV(start)| of the final beat as a fraction of stroke volume; settled runs sit
# at <= 0.1 %, venous R x4 after 10 beats at 2.4 %. With both limits, every accepted benchmark
# run (1013 of 1260, any solver) is within 1.8 % of the settled reference for MAP, PP, SV, EF and
# CO and within 2.5 % for stroke work. The price is caution: 100 of the 247 rejected runs were
# already within 1 % (mostly 48 bpm runs, which the ladder then simply runs longer).
MAX_LV_VOLUME_CLOSURE = 0.002

# ------------------------------------------------------------------------------ physics checks
# The closed loop exchanges no blood with the outside, so the stressed volume (four chambers +
# C x p of the four vascular compartments) is a linear invariant that forward Euler, BDF and
# LSODA all preserve to round-off: measured drift <= 5e-11 mL in all 1260 benchmark runs. 1 mL
# (0.06 % of the ~1618 mL stressed volume, far below any clinically meaningful change) can only
# be crossed by a genuine leak: a bookkeeping bug, an external flow, or a diverged run.
MAX_BLOOD_VOLUME_DRIFT_ML = 1.0
# Over one steady beat the mean aortic-valve flow equals SV x HR, and the LV takes in through the
# mitral valve what it ejects. Measured in validated runs, |mean Q_AV / CO - 1|: median 0.16 %,
# max 0.2 % (Euler) and 1.9 % (BDF); |mean Q_MV / mean Q_AV - 1|: median 0.36 %, max 0.54 %
# (Euler) and 2.5 % (BDF). Over all 1260 runs, settled or not: max 2.5 % and 2.9 %. BDF is
# looser because the engine records valve flows from the solver's last internal evaluation,
# not at the output time. The limits sit above every measured value, so they fire only on a
# real inconsistency (bookkeeping bug, corrupted result, broken valve law).
MAX_AORTIC_FLOW_VS_CO = 0.03      # relative
MAX_MITRAL_VS_AORTIC_FLOW = 0.04  # relative
# The aortic valve is a diode, so arterial pressure cannot peak above the LV pressure driving
# it. Measured: systolic pressure is always 0.48-7.2 mmHg below peak LV pressure.
MAX_AORTIC_OVER_LV_MMHG = 1.0
# The closed valve (Rmax = 75006 mmHg s/mL) leaks at most 250 mmHg / Rmax = 0.003 mL/s; measured
# max 0.0031 mL/s. More than 1 mL/s backwards means the valve law was violated.
MAX_AORTIC_BACKFLOW_ML_S = 1.0


def _finite(x) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(x)


def _all_finite(arr) -> bool:
    return all(math.isfinite(x) for x in arr)


def _range_and_consistency(metrics: dict, check_ranges: bool = True) -> list[str]:
    issues: list[str] = []
    for name, (lo, hi) in RANGES.items():
        v = metrics.get(name)
        if v is None or not math.isfinite(v):
            issues.append(f"{name} is missing or not finite")
        elif check_ranges and not lo <= v <= hi:
            issues.append(f"{name}={v:.1f} outside plausible range [{lo}, {hi}]")
    if not issues:
        if metrics["diastolic_bp_mmHg"] >= metrics["systolic_bp_mmHg"]:
            issues.append("diastolic pressure >= systolic pressure")
        if metrics["esv_mL"] >= metrics["edv_mL"]:
            issues.append("ESV >= EDV")
    return issues


def _steady_state(result: dict, metrics: dict, wave: dict) -> list[str]:
    issues: list[str] = []
    drift = abs(float(wave["p_AR_SYS"][-1]) - float(wave["p_AR_SYS"][0]))
    if drift > MAX_BEAT_DRIFT_MMHG:
        issues.append(f"not at periodic steady state (beat drift {drift:.1f} mmHg)")
    prev_map = result.get("steady_state", {}).get("prev_beat_map_mmHg")
    if _finite(prev_map):
        change = abs(metrics["mean_arterial_bp_mmHg"] - prev_map)
        if change > MAX_BEAT_TO_BEAT_MAP_MMHG:
            issues.append(f"not at periodic steady state (mean pressure changed {change:.2f} "
                          "mmHg between the last two beats)")
    closure = _lv_volume_closure(result, metrics, wave)
    if closure is not None and closure > MAX_LV_VOLUME_CLOSURE:
        issues.append(f"not at periodic steady state (LV volume at the end of the final beat "
                      f"differs from its start by {100 * closure:.2f}% of stroke volume, limit "
                      f"{100 * MAX_LV_VOLUME_CLOSURE:g}%); the circulation is still shifting "
                      "blood between compartments, so pressures and flows have not settled")
    return issues


def _lv_volume_closure(result: dict, metrics: dict, wave: dict) -> float | None:
    """|V_LV(end) - V_LV(one cycle earlier)| / stroke volume for the final beat.

    The engine integrates whole cycles of len(arange(0, 1/HR, dt)) steps, which is slightly
    longer than 1/HR when dt does not divide it (e.g. 180 bpm at 1 ms: 334 vs 333.3 steps),
    while the waveform window spans 1/HR. The start value is therefore extrapolated back by
    the difference (always under one output step) to compare the same cardiac phase.
    """
    v, t = wave.get("V_LV"), wave.get("time")
    sv = metrics.get("stroke_volume_mL")
    if v is None or t is None or len(v) < 3 or len(t) != len(v) or not _finite(sv) or sv <= 0:
        return None
    v, t = np.asarray(v, dtype=float), np.asarray(t, dtype=float)
    start = v[0]
    hr = result.get("params", {}).get("HR_Hz") or metrics.get("heart_rate_bpm", 0) / 60
    dt = result.get("steady_state", {}).get("dt")
    step = t[1] - t[0]
    if _finite(hr) and hr > 0 and _finite(dt) and dt > 0 and step > 0:
        shift = len(np.arange(0, 1 / hr, dt)) * dt - (t[-1] - t[0])
        if 0 < shift <= 1.5 * step:
            start = v[0] - (v[1] - v[0]) / step * shift
    return abs(float(v[-1] - start)) / sv


def _physics(physics: dict, metrics: dict, wave: dict) -> list[str]:
    issues: list[str] = []
    drift = physics.get("blood_volume_drift_mL")
    if drift is not None:
        if not _finite(drift):
            issues.append("blood volume could not be tracked: the solver diverged (NaN/inf)")
        elif abs(drift) > MAX_BLOOD_VOLUME_DRIFT_ML:
            issues.append(f"blood volume not conserved: total stressed volume drifted "
                          f"{abs(drift):.2f} mL during the run (limit {MAX_BLOOD_VOLUME_DRIFT_ML:g}"
                          " mL); a closed circulation must neither gain nor lose blood")

    co = metrics.get("cardiac_output_L_min")
    q_av = physics.get("mean_aortic_valve_flow_L_min")
    q_mv = physics.get("mean_mitral_valve_flow_L_min")
    if _finite(co) and co > 0 and _finite(q_av):
        rel = abs(q_av - co) / co
        if rel > MAX_AORTIC_FLOW_VS_CO:
            issues.append(f"flow balance: mean aortic-valve flow {q_av:.2f} L/min differs from "
                          f"cardiac output (stroke volume x heart rate) {co:.2f} L/min by "
                          f"{100 * rel:.1f}% (limit {100 * MAX_AORTIC_FLOW_VS_CO:g}%); what "
                          "the ventricle ejects must pass through the aortic valve")
    if _finite(q_av) and q_av > 0 and _finite(q_mv):
        rel = abs(q_mv - q_av) / q_av
        if rel > MAX_MITRAL_VS_AORTIC_FLOW:
            issues.append(f"flow balance: mean mitral inflow {q_mv:.2f} L/min and aortic "
                          f"outflow {q_av:.2f} L/min differ by {100 * rel:.1f}% (limit "
                          f"{100 * MAX_MITRAL_VS_AORTIC_FLOW:g}%); over a steady beat the left "
                          "ventricle must fill with as much blood as it ejects")

    p_lv_peak, p_sys = metrics.get("peak_lv_pressure_mmHg"), metrics.get("systolic_bp_mmHg")
    if _finite(p_lv_peak) and _finite(p_sys) and p_sys - p_lv_peak > MAX_AORTIC_OVER_LV_MMHG:
        issues.append(f"valve physics: systolic aortic pressure {p_sys:.1f} mmHg exceeds peak "
                      f"LV pressure {p_lv_peak:.1f} mmHg; blood cannot be ejected against a "
                      "higher pressure, so the aortic-valve model or solver is faulty")
    q = wave.get("Q_AV")
    if q is not None and len(q) and _all_finite(q):
        backflow = -min(float(x) for x in q)
        if backflow > MAX_AORTIC_BACKFLOW_ML_S:
            issues.append(f"valve physics: {backflow:.1f} mL/s flows backwards through the "
                          f"closed aortic valve (limit {MAX_AORTIC_BACKFLOW_ML_S:g} mL/s); the "
                          "model has no aortic regurgitation, so this is a numerical artefact")
    v = wave.get("V_LV")
    if v is not None and len(v) and _all_finite(v) and min(v) <= 0:
        issues.append(f"LV volume fell to {min(v):.1f} mL; a chamber volume cannot be negative")
    return issues


def validate_result(result: dict, check_ranges: bool = True) -> list[str]:
    """Return a list of problems; an empty list means the result passed.

    check_ranges=False skips only the plausible-range bounds (finiteness, consistency, steady
    state and physics are still checked). A result that fails with ranges but passes without
    them is numerically sound but physiologically extreme: a finer solver or more beats will
    not change it, so retry loops should stop there (see `numerically_sound`).
    """
    metrics = result.get("metrics", {})
    issues = _range_and_consistency(metrics, check_ranges)
    wave = result.get("waveforms", {})
    for key in ("time", "p_LV", "V_LV", "p_AR_SYS"):
        arr = wave.get(key)
        if arr is None or len(arr) < 10 or not _all_finite(arr):
            issues.append(f"waveform '{key}' is missing, too short or contains NaN/inf")
    if not issues:
        issues += _steady_state(result, metrics, wave)
    if isinstance(result.get("physics"), dict):  # results without the block skip these checks
        issues += _physics(result["physics"], metrics, wave)
    return issues


def numerically_sound(result: dict) -> bool:
    """True if every check except the plausible-range bounds passes (retrying cannot help)."""
    return not validate_result(result, check_ranges=False)


# Solver ladder for adaptive retries: attempt i uses RETRY_LADDER[i]. `beats_factor` multiplies
# the planner's beat count. CONTRACT (used by workflow.py and sweep.py): a list of dicts with
# keys "method" (a simulation.SOLVERS name), "dt" (seconds) and "beats_factor" (float >= 1).
#
# Benchmark (51 scenarios: baseline + every parameter at its schema lo/hi, at 48/75/180 bpm;
# reference forward Euler 0.25 ms for 80 s; error = worst relative error of MAP, PP, SV, EF, CO,
# stroke work; wall = single core with the engine's per-beat file dump disabled):
#   rung  setting              passes  max err  wall/sim-s  why it is there
#   1     Euler 1 ms   x1        29     1.7 %     0.17      typical run (13/17 at 75 bpm)
#   2     Euler 1 ms   x2        18     0.8 %     0.17      most failures are "not settled"
#                                                           (every 48 bpm run: 7 beats = 8.75 s)
#   3     Euler 0.5 ms x4         3     0.2 %     0.33      systemic venous R >= x3.2 makes Euler
#                                                           1 ms unstable (R/L = 2560 1/s needs
#                                                           dt < 0.78 ms) and settles in ~30 s
#   4     BDF 2 ms     x4         0      -        1.02      last resort, A-stable
#   (1 scenario fails every rung: systemic arterial R x4 at 180 bpm, diastolic 238 mmHg.)
#   Mean 4.2 s, max 16 s per validated scenario; every result the ladder accepts is within
#   1.7 % of the reference (tolerance 2 %).
# Why SciPy is last: the engine restarts solve_ivp at every output step, so BDF 2 ms costs ~3x
# Euler 0.5 ms per simulated second and is less accurate (x4 beats: max err 1.5 %, median 0.4 %
# vs 0.24 % / 0.07 % for Euler 0.5 ms). BDF 4 ms fails validation in 17/51 scenarios (coarse
# sampling, cycle length 0.336 s at 180 bpm); BDF 1 ms costs 2x BDF 2 ms for no gain. The
# "BDF disagrees with Euler" report (CO 3.53 vs 3.16 L/min, venous R x4) was a run-length
# artefact: at equal length they agree within 0.1 % (10 beats: 3.530 vs 3.532), and neither was
# settled (steady state 2.89 L/min), which is what the LV-closure check now catches.
RETRY_LADDER: list[dict] = [
    {"method": "forward_euler", "dt": 1e-3, "beats_factor": 1.0},
    {"method": "forward_euler", "dt": 1e-3, "beats_factor": 2.0},
    {"method": "forward_euler", "dt": 5e-4, "beats_factor": 4.0},
    {"method": "BDF", "dt": 2e-3, "beats_factor": 4.0},
]
