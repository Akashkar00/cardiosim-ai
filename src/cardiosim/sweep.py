"""Parameter sweeps for haemodynamic sensitivity analysis.

CONTRACT (used by workflow.py and the dashboard):

    run_sweep(parameter, factors, heart_rate_hz=None) -> {
        "parameter": str, "factors": [float, ...],
        "baseline": metrics dict of the unmodified model,
        "runs": [{"factor": float, "metrics": dict | None, "issues": [str], "attempts": int,
                  "method": str, "dt": float}, ...],          # one per factor, same order
        "sensitivity": {metric: float},   # normalised elasticity d ln(metric) / d ln(factor) at 1
    }

How it runs
-----------
Every point (the baseline, each factor, and the two sensitivity probes at 0.9 and 1.1) is an
independent simulation, validated on its own and retried down `validator.RETRY_LADDER`. Points
run in parallel in a `ProcessPoolExecutor` (spawn start method, so it is safe on macOS and inside
threaded hosts such as Streamlit) with at most min(MAX_WORKERS, os.cpu_count()) processes. If the
pool cannot start or dies (some sandboxes forbid subprocesses or semaphores) the points run
serially in this process; the result is identical, only slower. Identical factors (for example a
factor of exactly 1.0 and the baseline) are simulated once.

Sensitivity
-----------
For each metric m in SENSITIVITY_METRICS the normalised elasticity at the baseline is the central
difference of ln(m) between the factors 0.9 and 1.1:

    S = (ln m(1.1) - ln m(0.9)) / (ln 1.1 - ln 0.9)

so S = 0.5 means "+1 % in the parameter gives about +0.5 % in the metric". The two probes are
forced onto the same retry-ladder rung so that a solver change between them cannot masquerade as
sensitivity. A metric is left out of "sensitivity" if a probe failed validation or the metric is
not positive (the logarithm is undefined).
"""
from __future__ import annotations

import logging
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from .simulation import beats_for, run_simulation
from .validator import RETRY_LADDER, numerically_sound, validate_result

logger = logging.getLogger(__name__)

SENSITIVITY_METRICS = ("mean_arterial_bp_mmHg", "pulse_pressure_mmHg", "stroke_volume_mL",
                       "ejection_fraction_pct", "cardiac_output_L_min", "stroke_work_J")
SENSITIVITY_PROBES = (0.9, 1.1)  # factors of the central difference around the baseline
MAX_WORKERS = 4  # each worker holds one simulation; also capped by os.cpu_count()


def _validated_run(changes: dict[str, float], heart_rate_hz: float | None,
                   first_rung: int = 0) -> dict:
    """Run one scenario down the retry ladder (from `first_rung`) until it validates.

    Stops early if a run fails only the plausible-range bounds while being numerically sound.
    """
    beats = beats_for(heart_rate_hz)
    issues: list[str] = ["no solver settings to try"]
    attempts = 0
    rung = min(first_rung, len(RETRY_LADDER) - 1)
    step = RETRY_LADDER[rung]
    for rung in range(first_rung, len(RETRY_LADDER)):
        step = RETRY_LADDER[rung]
        attempts += 1
        try:
            res = run_simulation(changes, heart_rate_hz,
                                 num_beats=max(1, round(beats * step["beats_factor"])),
                                 dt=step["dt"], method=step["method"])
            issues = validate_result(res)
        except Exception as exc:  # noqa: BLE001 - any solver failure is a retryable issue
            res, issues = None, [f"simulation raised {type(exc).__name__}: {exc}"]
        if not issues:
            return {"metrics": res["metrics"], "issues": [], "attempts": attempts,
                    "method": step["method"], "dt": step["dt"], "rung": rung}
        if res is not None and numerically_sound(res):
            # Settled, conservative and consistent, only outside the plausible ranges: the
            # physiology is extreme, not the numerics, so further rungs would give the same
            # answer (systemic arterial R x4 at 180 bpm: 2.7 s instead of 128 s).
            break
    return {"metrics": None, "issues": issues, "attempts": attempts, "method": step["method"],
            "dt": step["dt"], "rung": rung}


def _point_worker(task: tuple[str, float, float | None, int]) -> dict:
    """Top-level (hence picklable under spawn) worker: one validated sweep point."""
    parameter, factor, heart_rate_hz, first_rung = task
    changes = {} if factor == 1.0 else {parameter: factor}
    return _validated_run(changes, heart_rate_hz, first_rung)


def _run_points(tasks: list[tuple]) -> list[dict]:
    """Run tasks in a process pool, falling back to serial execution if the pool is unusable."""
    workers = min(MAX_WORKERS, os.cpu_count() or 1, len(tasks))
    if workers > 1:
        try:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                return list(pool.map(_point_worker, tasks))
        except (OSError, NotImplementedError, BrokenProcessPool) as exc:
            logger.warning("process pool unavailable (%s); running the sweep serially", exc)
    return [_point_worker(t) for t in tasks]


def _elasticity(lo: dict | None, hi: dict | None) -> dict[str, float]:
    if not lo or not hi:
        return {}
    a, b = SENSITIVITY_PROBES
    out = {}
    for name in SENSITIVITY_METRICS:
        m_lo, m_hi = lo.get(name), hi.get(name)
        if m_lo is None or m_hi is None or not (m_lo > 0 and m_hi > 0):
            continue
        out[name] = (math.log(m_hi) - math.log(m_lo)) / (math.log(b) - math.log(a))
    return out


def run_sweep(parameter: str, factors: list[float], heart_rate_hz: float | None = None) -> dict:
    """Run `parameter` at each factor plus the baseline and sensitivity probes, in parallel."""
    factors = [float(f) for f in factors]
    unique = list(dict.fromkeys([1.0, *SENSITIVITY_PROBES, *factors]))
    done = dict(zip(unique, _run_points([(parameter, f, heart_rate_hz, 0) for f in unique])))

    lo_f, hi_f = SENSITIVITY_PROBES
    probes = {lo_f: done[lo_f], hi_f: done[hi_f]}
    if all(p["metrics"] for p in probes.values()) and probes[lo_f]["rung"] != probes[hi_f]["rung"]:
        # Re-run the probe that settled on the earlier rung at the other probe's rung.
        early, late = sorted(probes, key=lambda f: probes[f]["rung"])
        again = _point_worker((parameter, early, heart_rate_hz, probes[late]["rung"]))
        if again["metrics"]:
            probes[early] = again

    runs = [{"factor": f, **{k: v for k, v in done[f].items() if k != "rung"}} for f in factors]
    return {"parameter": parameter, "factors": factors, "baseline": done[1.0]["metrics"],
            "runs": runs,
            "sensitivity": _elasticity(probes[lo_f]["metrics"], probes[hi_f]["metrics"])}
