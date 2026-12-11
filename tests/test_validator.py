import copy

import numpy as np
import pytest

from cardiosim.simulation import run_simulation
from cardiosim.validator import validate_result


@pytest.fixture(scope="module")
def good():
    return run_simulation(num_beats=10)


def test_real_baseline_passes(good):
    assert validate_result(good) == []


def test_nan_metric_is_flagged(good):
    bad = copy.deepcopy(good)
    bad["metrics"]["systolic_bp_mmHg"] = float("nan")
    assert any("systolic_bp_mmHg" in i for i in validate_result(bad))


def test_out_of_range_is_flagged(good):
    bad = copy.deepcopy(good)
    bad["metrics"]["ejection_fraction_pct"] = 99.0
    assert any("ejection_fraction_pct" in i for i in validate_result(bad))


def test_inverted_pressures_flagged(good):
    bad = copy.deepcopy(good)
    bad["metrics"]["diastolic_bp_mmHg"], bad["metrics"]["systolic_bp_mmHg"] = 110.0, 80.0
    assert any("diastolic" in i for i in validate_result(bad))


def test_non_steady_state_flagged(good):
    bad = copy.deepcopy(good)
    bad["waveforms"]["p_AR_SYS"] = np.linspace(60, 120, len(bad["waveforms"]["time"]))
    assert any("steady state" in i for i in validate_result(bad))
