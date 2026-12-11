import numpy as np
import pytest

from cardiosim.simulation import beats_for, run_simulation


@pytest.fixture(scope="module")
def baseline():
    return run_simulation(num_beats=5)


def run(changes: dict, beats: int = 5) -> dict:
    return run_simulation(changes, num_beats=beats)


def test_baseline_outputs_are_physiological(baseline):
    m = baseline["metrics"]
    assert np.isfinite(list(m.values())).all()
    assert 80 < m["systolic_bp_mmHg"] < 160
    assert m["diastolic_bp_mmHg"] < m["systolic_bp_mmHg"]
    assert 0.3 < m["ejection_fraction_pct"] / 100 < 0.8
    assert 25 < m["pulse_pressure_mmHg"] < 60
    assert 0.5 < m["stroke_work_J"] < 1.5


def test_higher_arterial_resistance_raises_pressure(baseline):
    high = run({"systemic_arterial_resistance": 1.5})
    assert high["metrics"]["mean_arterial_bp_mmHg"] > baseline["metrics"]["mean_arterial_bp_mmHg"]


def test_halving_arterial_compliance_widens_pulse_pressure(baseline):
    stiff = run({"systemic_arterial_compliance": 0.5})
    assert stiff["metrics"]["pulse_pressure_mmHg"] > 1.2 * baseline["metrics"][
        "pulse_pressure_mmHg"]


def test_weaker_lv_lowers_stroke_volume_and_work(baseline):
    weak = run({"lv_contractility": 0.6})
    m, b = weak["metrics"], baseline["metrics"]
    assert m["stroke_volume_mL"] < b["stroke_volume_mL"]
    assert m["stroke_work_J"] < b["stroke_work_J"]
    assert m["ejection_fraction_pct"] < b["ejection_fraction_pct"]


def test_mean_aortic_flow_equals_cardiac_output(baseline):
    phys, co = baseline["physics"], baseline["metrics"]["cardiac_output_L_min"]
    assert phys["mean_aortic_valve_flow_L_min"] == pytest.approx(co, rel=0.01)
    assert phys["mean_mitral_valve_flow_L_min"] == pytest.approx(co, rel=0.02)
    assert abs(phys["blood_volume_drift_mL"]) < 1e-6


def test_unknown_parameter_rejected():
    with pytest.raises(ValueError):
        run_simulation({"systemic_arterial": 2.0})
    with pytest.raises(ValueError):
        run_simulation({"nonsense": 2.0})


def test_unknown_solver_rejected():
    with pytest.raises(ValueError):
        run_simulation(method="euler_maruyama")


def test_faster_heart_rate_stays_physiological(baseline):
    """Activation times scale with the cycle, so 120 bpm still fills and ejects."""
    fast = run_simulation(heart_rate_hz=2.0)
    m, b = fast["metrics"], baseline["metrics"]
    assert m["heart_rate_bpm"] == pytest.approx(120)
    assert m["stroke_volume_mL"] < b["stroke_volume_mL"]
    assert m["cardiac_output_L_min"] > 0.9 * b["cardiac_output_L_min"]
    assert 80 < m["systolic_bp_mmHg"] < 180


def test_default_beats_cover_eight_seconds():
    assert beats_for(None) == 10
    assert beats_for(2.5) == 20


def test_no_files_written_to_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_simulation(num_beats=1)
    assert list(tmp_path.iterdir()) == []
