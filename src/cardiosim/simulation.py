"""Thin wrapper around the upstream `circulation` Regazzoni2020 engine.

No solver maths lives here: it sets parameters, calls ``Regazzoni2020.solve`` (forward Euler or
a SciPy ``solve_ivp`` method such as BDF), and extracts the last cardiac cycle, summary metrics
and the data the validator needs for its physics checks.
"""
from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

import numpy as np

from circulation.base import remove_units
from circulation.regazzoni2020 import Regazzoni2020

from .schemas import PARAMETERS

logging.getLogger("circulation").setLevel(logging.WARNING)  # engine logs every beat at INFO

BASELINE_HR_HZ = 1.25  # 75 bpm, the engine default
MIN_DURATION_S = 8.0  # simulate at least this long so faster hearts also settle
TIMING_KEYS = ("tC", "TC", "TR")  # chamber contraction start, contraction and relaxation times
SOLVERS = ("forward_euler", "BDF", "LSODA", "RK45")  # forward Euler or scipy.integrate.solve_ivp
MMHG_ML_TO_J = 133.322e-6  # 1 mmHg x 1 mL in joules
WAVE_KEYS = ("p_LV", "V_LV", "p_AR_SYS", "p_LA", "Q_AV", "Q_MV", "Q_AR_SYS")
COMPARTMENTS = (("SYS", "AR"), ("SYS", "VEN"), ("PUL", "AR"), ("PUL", "VEN"))


class _Engine(Regazzoni2020):
    """Regazzoni2020 without the checkpoint dump: the engine rewrites its whole history to text
    files at the start of every beat, which made long runs quadratic (about half the run time
    of a 10-beat simulation). Results are returned in memory, so nothing is lost."""

    def save_state(self):
        pass


def cycle_dt(heart_rate_hz: float, dt: float) -> float:
    """Largest step <= ~dt that divides one cardiac cycle into a whole number of steps.

    The engine builds each beat as np.arange(0, 1/HR, dt), so a dt that does not divide 1/HR
    stretches every beat (0.334 s instead of 0.333 s at 180 bpm, ~0.8 % error in the metrics).
    The tiny 1e-9 stretch keeps floating-point round-off from adding a step.
    """
    period = 1.0 / heart_rate_hz
    return period / max(1, round(period / dt)) * (1 + 1e-9)


def beats_for(heart_rate_hz: float | None) -> int:
    """Number of beats that covers at least MIN_DURATION_S at this heart rate."""
    return math.ceil(MIN_DURATION_S * (heart_rate_hz or BASELINE_HR_HZ))


def build_parameters(changes: dict[str, float] | None = None,
                     heart_rate_hz: float | None = None) -> dict:
    """Default Regazzoni 2020 parameters (unitless) with factors and heart rate applied."""
    params = remove_units(Regazzoni2020.default_parameters())
    for name, factor in (changes or {}).items():
        if name not in PARAMETERS:
            raise ValueError(f"Unknown parameter '{name}'. Options: {list(PARAMETERS)}")
        node = params
        *parents, leaf = PARAMETERS[name].path
        for key in parents:
            node = node[key]
        node[leaf] *= float(factor)
    if heart_rate_hz is not None:
        # Activation times are given in seconds for 75 bpm; scale them with the cycle length,
        # otherwise a faster heart would contract for longer than one cycle and never fill.
        ratio = float(params["HR"]) / float(heart_rate_hz)
        params["HR"] = float(heart_rate_hz)
        for chamber in params["chambers"].values():
            for key in TIMING_KEYS:
                chamber[key] *= ratio
    return params


def total_blood_volume(history: dict, params: dict) -> np.ndarray:
    """Stressed blood volume over time: four chambers plus C x p in the four compartments.

    The closed loop exchanges no blood with the outside, so this must stay constant.
    """
    total = sum(np.asarray(history[f"V_{c}"]) for c in ("LA", "LV", "RA", "RV"))
    for side, kind in COMPARTMENTS:
        total = total + params["circulation"][side][f"C_{kind}"] * np.asarray(
            history[f"p_{kind}_{side}"])
    return total


def run_simulation(
    changes: dict[str, float] | None = None,
    heart_rate_hz: float | None = None,
    num_beats: int | None = None,
    dt: float = 1e-3,
    method: str = "forward_euler",
) -> dict:
    """Run the closed-loop model and return the final beat's waveforms, metrics and checks data.

    changes: parameter -> factor relative to baseline, keys from `schemas.PARAMETERS`,
        e.g. {"systemic_arterial_resistance": 1.5, "lv_contractility": 0.7}.
    method: "forward_euler" (fast, explicit) or a SciPy solve_ivp method ("BDF", "LSODA", "RK45").
        With a SciPy method `dt` is the output step; the solver chooses its own internal steps.
    num_beats: defaults to enough beats for MIN_DURATION_S of simulated time.
    """
    if method not in SOLVERS:
        raise ValueError(f"Unknown solver '{method}'. Options: {SOLVERS}")
    params = build_parameters(changes, heart_rate_hz)
    hr = float(params["HR"])
    num_beats = num_beats or beats_for(hr)

    # The engine always writes its full history as text files; keep them out of the working
    # directory so concurrent runs never share or overwrite files.
    step = cycle_dt(hr, dt)
    with tempfile.TemporaryDirectory(prefix="cardiosim-") as tmp:
        history = _Engine(parameters=params, outdir=Path(tmp)).solve(
            num_beats=num_beats, dt=step, method=method)

    t = np.asarray(history["time"])
    beat = 1.0 / hr
    mask = t >= t[-1] - beat  # last cardiac cycle (closest to periodic steady state)
    prev = (t >= t[-1] - 2 * beat) & ~mask
    p_ar = np.asarray(history["p_AR_SYS"])
    wave = {"time": t[mask] - t[mask][0]}
    wave.update({k: np.asarray(history[k])[mask] for k in WAVE_KEYS})
    volume = total_blood_volume(history, params)
    finite = np.isfinite(volume)
    return {
        "waveforms": wave,
        "metrics": compute_metrics(wave, hr),
        "steady_state": {
            "prev_beat_map_mmHg": float(np.mean(p_ar[prev])) if prev.any() else float("nan"),
            "num_beats": num_beats, "dt": step, "requested_dt": dt, "method": method},
        "physics": {
            # Drift of total blood volume over the whole run (mL); NaN if the run blew up.
            "blood_volume_mL": float(volume[0]),
            "blood_volume_drift_mL": (float(np.ptp(volume)) if finite.all() else float("nan")),
            # Mean flows over the final beat (L/min); at steady state each equals cardiac output.
            "mean_aortic_valve_flow_L_min": float(np.mean(wave["Q_AV"]) * 60 / 1000),
            "mean_mitral_valve_flow_L_min": float(np.mean(wave["Q_MV"]) * 60 / 1000),
        },
        "params": {"changes": dict(changes or {}), "HR_Hz": hr},
    }


def compute_metrics(wave: dict, hr_hz: float) -> dict:
    edv, esv = float(np.max(wave["V_LV"])), float(np.min(wave["V_LV"]))
    sv = edv - esv
    v, p = np.asarray(wave["V_LV"]), np.asarray(wave["p_LV"])
    # Stroke work = area of the pressure-volume loop (shoelace formula), in joules.
    work = 0.5 * abs(float(np.dot(v, np.roll(p, -1)) - np.dot(p, np.roll(v, -1)))) * MMHG_ML_TO_J
    return {
        "systolic_bp_mmHg": float(np.max(wave["p_AR_SYS"])),
        "diastolic_bp_mmHg": float(np.min(wave["p_AR_SYS"])),
        "mean_arterial_bp_mmHg": float(np.mean(wave["p_AR_SYS"])),
        "pulse_pressure_mmHg": float(np.max(wave["p_AR_SYS"]) - np.min(wave["p_AR_SYS"])),
        "peak_lv_pressure_mmHg": float(np.max(wave["p_LV"])),
        "edv_mL": edv,
        "esv_mL": esv,
        "stroke_volume_mL": sv,
        "ejection_fraction_pct": 100.0 * sv / edv if edv > 0 else float("nan"),
        "cardiac_output_L_min": sv * hr_hz * 60.0 / 1000.0,
        "heart_rate_bpm": hr_hz * 60.0,
        "peak_aortic_flow_mL_s": float(np.max(wave["Q_AV"])),
        "stroke_work_J": work,
    }
