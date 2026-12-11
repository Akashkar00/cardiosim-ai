import copy

import numpy as np
import pytest

from cardiosim import validator
from cardiosim.simulation import SOLVERS, run_simulation
from cardiosim.validator import RETRY_LADDER, validate_result


@pytest.fixture(scope="module")
def good():
    return run_simulation(num_beats=10)


def flagged(result: dict, text: str) -> bool:
    return any(text in issue for issue in validate_result(result))


def test_real_baseline_passes(good):
    assert validate_result(good) == []


def test_old_result_shape_without_physics_still_validates(good):
    old = copy.deepcopy(good)
    del old["physics"]
    assert validate_result(old) == []


def test_nan_metric_is_flagged(good):
    bad = copy.deepcopy(good)
    bad["metrics"]["systolic_bp_mmHg"] = float("nan")
    assert flagged(bad, "systolic_bp_mmHg")


def test_out_of_range_is_flagged(good):
    bad = copy.deepcopy(good)
    bad["metrics"]["ejection_fraction_pct"] = 99.0
    assert flagged(bad, "ejection_fraction_pct")


@pytest.mark.parametrize("name", ["pulse_pressure_mmHg", "peak_aortic_flow_mL_s",
                                  "stroke_work_J"])
def test_new_metrics_have_ranges(good, name):
    bad = copy.deepcopy(good)
    bad["metrics"][name] = 1e6
    assert flagged(bad, name)


def test_inverted_pressures_flagged(good):
    bad = copy.deepcopy(good)
    bad["metrics"]["diastolic_bp_mmHg"], bad["metrics"]["systolic_bp_mmHg"] = 110.0, 80.0
    assert flagged(bad, "diastolic")


def test_non_steady_state_flagged(good):
    bad = copy.deepcopy(good)
    bad["waveforms"]["p_AR_SYS"] = np.linspace(60, 120, len(bad["waveforms"]["time"]))
    assert flagged(bad, "steady state")


def test_beat_to_beat_change_flagged(good):
    bad = copy.deepcopy(good)
    bad["steady_state"]["prev_beat_map_mmHg"] = bad["metrics"]["mean_arterial_bp_mmHg"] + 3.0
    assert flagged(bad, "between the last two beats")


# ------------------------------------------------------------------------------ physics checks
def test_blood_volume_leak_flagged(good):
    bad = copy.deepcopy(good)
    bad["physics"]["blood_volume_drift_mL"] = 25.0
    assert flagged(bad, "blood volume not conserved")


def test_diverged_blood_volume_flagged(good):
    bad = copy.deepcopy(good)
    bad["physics"]["blood_volume_drift_mL"] = float("nan")
    assert flagged(bad, "diverged")


def test_aortic_flow_vs_cardiac_output_flagged(good):
    bad = copy.deepcopy(good)
    bad["physics"]["mean_aortic_valve_flow_L_min"] *= 1.2
    assert flagged(bad, "differs from cardiac output")


def test_mitral_vs_aortic_imbalance_flagged(good):
    bad = copy.deepcopy(good)
    bad["physics"]["mean_mitral_valve_flow_L_min"] *= 0.8
    assert flagged(bad, "fill with as much blood as it ejects")


def test_aortic_pressure_above_lv_pressure_flagged(good):
    bad = copy.deepcopy(good)
    bad["metrics"]["systolic_bp_mmHg"] = bad["metrics"]["peak_lv_pressure_mmHg"] + 10
    assert flagged(bad, "exceeds peak LV pressure")


def test_aortic_backflow_flagged(good):
    bad = copy.deepcopy(good)
    bad["waveforms"]["Q_AV"] = np.asarray(bad["waveforms"]["Q_AV"]) - 50.0
    assert flagged(bad, "backwards through the closed aortic valve")


def test_negative_lv_volume_flagged(good):
    bad = copy.deepcopy(good)
    bad["waveforms"]["V_LV"] = np.asarray(bad["waveforms"]["V_LV"]) - 200.0
    assert flagged(bad, "cannot be negative")


def test_physics_thresholds_are_named_and_positive():
    for name in ("MAX_BLOOD_VOLUME_DRIFT_ML", "MAX_AORTIC_FLOW_VS_CO",
                 "MAX_MITRAL_VS_AORTIC_FLOW", "MAX_AORTIC_OVER_LV_MMHG",
                 "MAX_AORTIC_BACKFLOW_ML_S"):
        assert getattr(validator, name) > 0


def test_retry_ladder_contract():
    assert RETRY_LADDER[0] == {"method": "forward_euler", "dt": 1e-3, "beats_factor": 1.0}
    for step in RETRY_LADDER:
        assert set(step) == {"method", "dt", "beats_factor"}
        assert step["method"] in SOLVERS and step["dt"] > 0 and step["beats_factor"] >= 1


def test_numerically_sound_separates_physiology_from_numerics(good):
    extreme = copy.deepcopy(good)
    extreme["metrics"]["stroke_work_J"] = 10.0  # implausible, but the run itself is sound
    assert validate_result(extreme) and validator.numerically_sound(extreme)
    unsettled = copy.deepcopy(good)
    unsettled["steady_state"]["prev_beat_map_mmHg"] += 3.0
    assert not validator.numerically_sound(unsettled)


def test_unsettled_lv_volume_flagged(good):
    bad = copy.deepcopy(good)
    v = np.asarray(bad["waveforms"]["V_LV"], dtype=float)
    bad["waveforms"]["V_LV"] = v + np.linspace(0, 0.01 * bad["metrics"]["stroke_volume_mL"],
                                               len(v))
    assert flagged(bad, "LV volume at the end of the final beat")


def test_lv_closure_at_fast_heart_rate():
    """At 180 bpm a 1 ms step does not divide the cycle; simulation.cycle_dt shortens it so every
    beat spans exactly 1/HR, and a settled run closes its LV volume loop."""
    res = run_simulation(heart_rate_hz=3.0)
    n = round((1 / 3.0) / res["steady_state"]["dt"])
    assert abs(n * res["steady_state"]["dt"] - 1 / 3.0) < 1e-9
    closure = validator._lv_volume_closure(res, res["metrics"], res["waveforms"])
    assert closure < validator.MAX_LV_VOLUME_CLOSURE
    assert validate_result(res) == []
