import pytest

from cardiosim import sweep
from cardiosim.sweep import SENSITIVITY_METRICS, run_sweep

RUN_KEYS = {"factor", "metrics", "issues", "attempts", "method", "dt"}


@pytest.fixture(scope="module")
def compliance():
    return run_sweep("systemic_arterial_compliance", [0.5, 1.0, 2.0])


def test_contract_shape(compliance):
    out = compliance
    assert set(out) == {"parameter", "factors", "baseline", "runs", "sensitivity"}
    assert out["parameter"] == "systemic_arterial_compliance"
    assert out["factors"] == [0.5, 1.0, 2.0]
    assert [r["factor"] for r in out["runs"]] == out["factors"]
    for r in out["runs"]:
        assert set(r) == RUN_KEYS
        assert r["issues"] == [] and r["attempts"] == 1 and r["metrics"] is not None
    # factor 1.0 is the baseline itself and is simulated only once
    assert out["runs"][1]["metrics"] == out["baseline"]
    assert set(out["sensitivity"]) == set(SENSITIVITY_METRICS)


def test_pulse_pressure_falls_as_compliance_rises(compliance):
    pp = [r["metrics"]["pulse_pressure_mmHg"] for r in compliance["runs"]]
    assert pp[0] > pp[1] > pp[2]
    assert compliance["sensitivity"]["pulse_pressure_mmHg"] < 0


def test_resistance_raises_mean_pressure():
    out = run_sweep("systemic_arterial_resistance", [1.0])
    assert out["sensitivity"]["mean_arterial_bp_mmHg"] > 0


def test_contractility_raises_stroke_volume():
    out = run_sweep("lv_contractility", [1.0])
    assert out["sensitivity"]["stroke_volume_mL"] > 0
    assert out["sensitivity"]["stroke_work_J"] > 0


def test_elasticity_is_central_log_difference():
    lo = {name: 1.0 for name in SENSITIVITY_METRICS}
    hi = {name: (1.1 / 0.9) ** 2 for name in SENSITIVITY_METRICS}  # metric ~ factor^2
    hi["stroke_work_J"] = -1.0  # a non-positive value has no logarithm and is left out
    s = sweep._elasticity(lo, hi)
    assert s["cardiac_output_L_min"] == pytest.approx(2.0)
    assert "stroke_work_J" not in s
    assert sweep._elasticity(None, hi) == {}


def test_later_rung_reports_attempts_and_serial_fallback(monkeypatch):
    """Forward Euler at 4 ms is unstable for this model (venous R/L ~ 640 1/s needs dt < 3.1 ms),
    so every point fails rung 1 and passes rung 2. The process pool is made unavailable to
    exercise the serial fallback (and so the patched ladder reaches the workers)."""
    def no_pool(*args, **kwargs):
        raise OSError("process pools are not allowed here")

    monkeypatch.setattr(sweep, "ProcessPoolExecutor", no_pool)
    monkeypatch.setattr(sweep, "RETRY_LADDER", [
        {"method": "forward_euler", "dt": 4e-3, "beats_factor": 1.0},
        {"method": "forward_euler", "dt": 1e-3, "beats_factor": 1.0},
    ])
    out = run_sweep("lv_contractility", [1.0])
    run = out["runs"][0]
    assert run["attempts"] == 2 and run["issues"] == [] and run["dt"] == 1e-3
    assert out["sensitivity"]["stroke_volume_mL"] > 0


def test_failed_point_reports_issues(monkeypatch):
    monkeypatch.setattr(sweep, "MAX_WORKERS", 1)
    monkeypatch.setattr(sweep, "RETRY_LADDER", [
        {"method": "forward_euler", "dt": 4e-3, "beats_factor": 1.0}])
    res = sweep._validated_run({}, None)
    assert res["metrics"] is None and res["issues"] and res["attempts"] == 1


def test_physiologically_extreme_point_is_not_retried(monkeypatch):
    """A settled, conservative run that is only outside RANGES cannot be fixed by a finer
    solver, so the ladder stops after the first attempt instead of burning every rung."""
    from cardiosim import validator

    monkeypatch.setitem(validator.RANGES, "diastolic_bp_mmHg", (10, 50))
    res = sweep._validated_run({}, None)
    assert res["attempts"] == 1 and res["metrics"] is None
    assert any("diastolic_bp_mmHg" in i for i in res["issues"])
