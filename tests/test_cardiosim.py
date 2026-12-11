import numpy as np
import pytest

from cardiosim.simulation import run_simulation


@pytest.fixture(scope="module")
def baseline():
    return run_simulation(num_beats=5)


def test_baseline_outputs_are_physiological(baseline):
    m = baseline["metrics"]
    assert np.isfinite(list(m.values())).all()
    assert 80 < m["systolic_bp_mmHg"] < 160
    assert m["diastolic_bp_mmHg"] < m["systolic_bp_mmHg"]
    assert 0.3 < m["ejection_fraction_pct"] / 100 < 0.8


def test_higher_arterial_resistance_raises_pressure(baseline):
    high = run_simulation({"systemic_arterial": 1.5}, num_beats=5)
    assert high["metrics"]["mean_arterial_bp_mmHg"] > baseline["metrics"]["mean_arterial_bp_mmHg"]


def test_unknown_resistance_rejected():
    with pytest.raises(ValueError):
        run_simulation({"nonsense": 2.0})
