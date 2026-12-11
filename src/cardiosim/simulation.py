"""Thin wrapper around the upstream `circulation` Regazzoni2020 engine.

No solver maths lives here: it only sets parameters, calls ``Regazzoni2020.solve``
and extracts the last cardiac cycle plus summary metrics from the real output.
"""
from __future__ import annotations

import logging

import numpy as np

from circulation.base import remove_units
from circulation.regazzoni2020 import Regazzoni2020

logging.getLogger("circulation").setLevel(logging.WARNING)  # engine logs every beat at INFO

# Resistances the user may scale (factor relative to baseline).
RESISTANCE_PARAMS = {
    "systemic_arterial": ("SYS", "R_AR"),
    "systemic_venous": ("SYS", "R_VEN"),
    "pulmonary_arterial": ("PUL", "R_AR"),
    "pulmonary_venous": ("PUL", "R_VEN"),
}


def run_simulation(
    resistance_scale: dict[str, float] | None = None,
    heart_rate_hz: float | None = None,
    num_beats: int = 10,
    dt: float = 1e-3,
) -> dict:
    """Run the closed-loop model and return the final beat's waveforms + metrics.

    resistance_scale: e.g. {"systemic_arterial": 1.5} multiplies baseline R by 1.5.
    """
    params = remove_units(Regazzoni2020.default_parameters())
    for name, factor in (resistance_scale or {}).items():
        if name not in RESISTANCE_PARAMS:
            raise ValueError(f"Unknown resistance '{name}'. Options: {list(RESISTANCE_PARAMS)}")
        loop, key = RESISTANCE_PARAMS[name]
        params["circulation"][loop][key] *= float(factor)
    if heart_rate_hz is not None:
        params["HR"] = float(heart_rate_hz)

    model = Regazzoni2020(parameters=params)
    history = model.solve(num_beats=num_beats, dt=dt)

    t = np.asarray(history["time"])
    beat = 1.0 / float(params["HR"])
    mask = t >= t[-1] - beat  # last cardiac cycle (closest to periodic steady state)
    wave = {
        "time": t[mask] - t[mask][0],
        "p_LV": np.asarray(history["p_LV"])[mask],
        "V_LV": np.asarray(history["V_LV"])[mask],
        "p_AR_SYS": np.asarray(history["p_AR_SYS"])[mask],
    }
    return {"waveforms": wave, "metrics": compute_metrics(wave, params["HR"]),
            "params": {"resistance_scale": dict(resistance_scale or {}), "HR_Hz": params["HR"]}}


def compute_metrics(wave: dict, hr_hz: float) -> dict:
    edv, esv = float(np.max(wave["V_LV"])), float(np.min(wave["V_LV"]))
    sv = edv - esv
    return {
        "systolic_bp_mmHg": float(np.max(wave["p_AR_SYS"])),
        "diastolic_bp_mmHg": float(np.min(wave["p_AR_SYS"])),
        "mean_arterial_bp_mmHg": float(np.mean(wave["p_AR_SYS"])),
        "peak_lv_pressure_mmHg": float(np.max(wave["p_LV"])),
        "edv_mL": edv,
        "esv_mL": esv,
        "stroke_volume_mL": sv,
        "ejection_fraction_pct": 100.0 * sv / edv if edv > 0 else float("nan"),
        "cardiac_output_L_min": sv * hr_hz * 60.0 / 1000.0,
        "heart_rate_bpm": hr_hz * 60.0,
    }
