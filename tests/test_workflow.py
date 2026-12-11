import pytest

pytest.importorskip("langgraph")

from cardiosim import workflow  # noqa: E402


@pytest.fixture(autouse=True)
def no_groq(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(workflow, "_groq_client", lambda: None)


def test_regex_planner_parses_increase():
    plan = workflow.sanitize_plan(workflow.regex_plan("Increase systemic vascular resistance by 40%"))
    assert plan["resistance_scale"] == {"systemic_arterial": pytest.approx(1.4)}


def test_regex_planner_parses_decrease():
    plan = workflow.regex_plan("reduce pulmonary resistance by 30%")
    assert plan["resistance_scale"] == {"pulmonary_arterial": pytest.approx(0.7)}


def test_sanitize_clamps_and_drops_unknown():
    plan = workflow.sanitize_plan({"resistance_scale": {"systemic_arterial": 50, "bogus": 2}})
    assert plan["resistance_scale"] == {"systemic_arterial": 4.0}


def test_retry_route_is_bounded():
    assert workflow.route({"issues": ["x"], "attempt": 1}) == "retry"
    assert workflow.route({"issues": ["x"], "attempt": workflow.MAX_RETRIES + 1}) == "analyst"
    assert workflow.route({"issues": [], "attempt": 1}) == "analyst"


def test_end_to_end_with_real_simulation():
    out = workflow.run_workflow("Increase systemic vascular resistance by 50%")
    assert out["issues"] == []
    comp = out["comparison"]
    assert comp["mean_arterial_bp_mmHg"]["delta"] > 0
    assert out["analysis_source"] == "template"
    assert comp["systolic_bp_mmHg"]["baseline"] == out["baseline"]["metrics"]["systolic_bp_mmHg"]
