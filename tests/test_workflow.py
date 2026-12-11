"""Workflow: regex planner, plan sanitising, grounding check, Claude paths (fake client) and
end-to-end runs through the real simulation (no API key, no network)."""
import copy
import math
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")
from anthropic.types.beta import BetaMessage  # noqa: E402

from cardiosim import llm, workflow  # noqa: E402
from cardiosim.schemas import (PARAMETERS, Change, CompareRequest, ScenarioPlan,  # noqa: E402
                               SweepRequest)


@pytest.fixture(autouse=True)
def no_claude(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("CARDIOSIM_LLM", "0")
    monkeypatch.setattr(llm, "_load_env", lambda: None)


# ----------------------------------------------------------------------------- regex planner
@pytest.mark.parametrize("query, changes, bpm", [
    ("Increase systemic vascular resistance by 40%", {"systemic_arterial_resistance": 1.4}, None),
    ("double the afterload", {"systemic_arterial_resistance": 2.0}, None),
    ("reduce systemic venous resistance by 30%", {"systemic_venous_resistance": 0.7}, None),
    ("reduce pulmonary resistance by 30%", {"pulmonary_arterial_resistance": 0.7}, None),
    ("pulmonary hypertension", {"pulmonary_arterial_resistance": 1.5}, None),
    ("pulmonary venous resistance doubled", {"pulmonary_venous_resistance": 2.0}, None),
    ("stiff arteries", {"systemic_arterial_compliance": 0.5}, None),
    ("increase arterial compliance by 20%", {"systemic_arterial_compliance": 1.2}, None),
    ("pulmonary arterial compliance halved", {"pulmonary_arterial_compliance": 0.5}, None),
    ("heart failure", {"lv_contractility": 0.5}, None),
    ("reduce LV contractility to 60%", {"lv_contractility": 0.6}, None),
    ("positive inotrope", {"lv_contractility": 1.5}, None),
    ("RV contractility reduced by 40%", {"rv_contractility": 0.6}, None),
    ("right heart failure", {"rv_contractility": 0.5}, None),
    ("Increase heart rate to 120 bpm", {}, 120),
    ("Increase heart rate by 20%", {}, 90),
    ("tachycardia", {}, 120),
    ("bradycardia", {}, 50),
    ("raise pulse to 100 and reduce pulmonary arterial resistance by 20%",
     {"pulmonary_arterial_resistance": 0.8}, 100),
    ("heart failure at 110 bpm", {"lv_contractility": 0.5}, 110),
    ("what is the weather", {}, None),
])
def test_regex_planner_compare(query, changes, bpm):
    plan = workflow.regex_plan(query)
    assert plan.kind == "compare" and plan.source == "regex"
    assert plan.changes == pytest.approx(changes)
    if bpm is None:
        assert plan.heart_rate_hz is None
    else:
        assert plan.heart_rate_hz * 60 == pytest.approx(bpm)


def test_regex_planner_reaches_every_parameter():
    queries = ["raise SVR 50%", "raise systemic venous resistance 50%", "raise PVR 50%",
               "raise pulmonary venous resistance 50%", "stiff arteries",
               "stiff pulmonary arteries", "heart failure", "right heart failure"]
    found = {name for q in queries for name in workflow.regex_plan(q).changes}
    assert found == set(PARAMETERS)


@pytest.mark.parametrize("query, parameter, factors, bpm", [
    ("sweep systemic arterial resistance from 0.5 to 2",
     "systemic_arterial_resistance", [0.5, 0.875, 1.25, 1.625, 2.0], None),
    ("sweep lv contractility from 0.8 to 1.2 in 3 steps", "lv_contractility", [0.8, 1.0, 1.2],
     None),
    ("sensitivity of cardiac output to arterial compliance",
     "systemic_arterial_compliance", [0.5, 0.875, 1.25, 1.625, 2.0], None),
    ("vary pulmonary vascular resistance between 50% and 150% at 100 bpm",
     "pulmonary_arterial_resistance", [0.5, 0.75, 1.0, 1.25, 1.5], 100),
    ("sweep rv contractility 0.5-3x with 4 points", "rv_contractility", [0.5, 1.0, 1.5, 2.0],
     None),  # 3x is clamped to the 2.0 maximum
])
def test_regex_planner_sweep(query, parameter, factors, bpm):
    plan = workflow.regex_plan(query)
    assert plan.kind == "sweep" and plan.sweep.parameter == parameter
    assert plan.sweep.factors == pytest.approx(factors)
    assert (plan.heart_rate_hz and plan.heart_rate_hz * 60) == (pytest.approx(bpm) if bpm
                                                                 else None)


def test_regex_rationale_says_why():
    plan = workflow.regex_plan("tachycardia", "no ANTHROPIC_API_KEY")
    assert plan.rationale.startswith("regex planner (no ANTHROPIC_API_KEY)")


def test_query_is_cleaned_and_truncated():
    assert workflow.clean_query("  a\x00b\n " + "x" * 600) == ("a b\n " + "x" * 600)[:500]
    assert workflow.MAX_QUERY_CHARS == 500


# ----------------------------------------------------------------------------- sanitising
def test_plan_clamps_and_ignores_bad_values():
    req = CompareRequest(changes=[Change(parameter="systemic_arterial_resistance", factor=50),
                                  Change(parameter="lv_contractility", factor=-2)],
                         heart_rate_bpm=999, rationale="r" * 400)
    plan = ScenarioPlan.from_request(req, source="claude")
    assert plan.changes == {"systemic_arterial_resistance": 4.0}
    assert plan.heart_rate_hz == pytest.approx(3.0)
    assert len(plan.rationale) == 300 and len(plan.notes) == 3


def test_sweep_plan_clamps_steps_and_range():
    req = SweepRequest(parameter="systemic_arterial_compliance", start=2.0, stop=0.0, steps=1,
                       heart_rate_bpm=None, rationale="")
    plan = ScenarioPlan.from_request(req, source="regex")
    assert plan.sweep.factors == pytest.approx([0.25, 1.125, 2.0])


# ----------------------------------------------------------------------------- grounding
COMP = {"mean_arterial_bp_mmHg": {"baseline": 99.94, "modified": 122.93, "delta": 22.99,
                                  "pct_change": 23.0}}
PLAN = ScenarioPlan(kind="compare", changes={"systemic_arterial_resistance": 1.5})
ALLOWED = workflow.allowed_numbers(workflow.compare_payload(PLAN, COMP))


def test_number_check_accepts_rounded_values():
    text = ("Raising resistance by 50% (x1.5) raised mean pressure from 99.9 to 122.9 mmHg "
            "(+23%) at 75 bpm.")
    assert workflow.unsupported_numbers(text, ALLOWED) == []


def test_number_check_rejects_invented_values():
    text = "Mean pressure rose to 135 mmHg and stroke volume fell 12.4%."
    assert workflow.unsupported_numbers(text, ALLOWED) == ["135", "12.4"]


def test_sweep_payload_has_table_and_sensitivities():
    sweep = {"parameter": "lv_contractility", "factors": [0.5, 2.0],
             "baseline": {k: 50.0 for k in workflow.SWEEP_TABLE_METRICS},
             "runs": [{"factor": 0.5, "metrics": {k: 40.0 for k in workflow.SWEEP_TABLE_METRICS}},
                      {"factor": 2.0, "metrics": None, "issues": ["x"]}],
             "sensitivity": {}}
    plan = ScenarioPlan(kind="sweep", sweep={"parameter": "lv_contractility",
                                             "factors": [0.5, 2.0]})
    payload = workflow.sweep_payload(plan, sweep)
    assert payload["table"][0]["pct_vs_baseline"]["stroke_volume_mL"] == -20.0
    assert payload["table"][1]["metrics"] is None
    assert payload["sensitivity"]["stroke_volume_mL"] == pytest.approx(
        round(math.log(50 / 40) / math.log(2), 3))
    assert "Failed validation" in workflow.template_sweep(plan, sweep)


# ----------------------------------------------------------------------------- Claude paths
def message(content, stop_reason="end_turn", stop_details=None):
    return BetaMessage.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "stop_details": stop_details, "usage": {"input_tokens": 1, "output_tokens": 1}})


PLAN_CALL = message([{"type": "tool_use", "id": "toolu_1", "name": "compare_scenario",
                      "input": {"changes": [{"parameter": "systemic_arterial_resistance",
                                             "factor": 1.5}],
                                "heart_rate_bpm": None, "rationale": "SVR +50%"}}],
                    stop_reason="tool_use")
GOOD_SUMMARY = message([{"type": "text", "text": "Systemic arterial resistance was raised 50%. "
                         "This is a lumped-parameter model, not patient data."}])


class FakeClient:
    """Answers planner requests (they carry tools) and summary requests separately."""

    def __init__(self, plan_response, summary_response=GOOD_SUMMARY):
        self.plan_response, self.summary_response = plan_response, summary_response
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.plan_response if "tools" in kwargs else self.summary_response


@pytest.fixture(scope="module")
def svr_runs():
    """One real baseline and SVR x1.5 run, reused by the Claude-path tests to save time."""
    return (workflow._baseline(10, 1e-3, "forward_euler"),
            workflow.run_simulation({"systemic_arterial_resistance": 1.5}))


def run_with(monkeypatch, svr_runs, fake, query="Increase systemic vascular resistance by 50%"):
    baseline, modified = svr_runs
    monkeypatch.setattr(workflow, "_baseline", lambda **kw: copy.deepcopy(baseline))
    monkeypatch.setattr(workflow, "run_simulation", lambda *a, **kw: copy.deepcopy(modified))
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    return workflow.run_workflow(query)


def test_claude_plan_and_grounded_summary_used(monkeypatch, svr_runs):
    out = run_with(monkeypatch, svr_runs, FakeClient(PLAN_CALL), query="make the arteries tighter")
    assert out["plan"]["source"] == "claude"
    assert out["plan"]["changes"] == {"systemic_arterial_resistance": 1.5}
    assert out["analysis_source"] == "claude"
    assert out["analysis"].startswith("Systemic arterial resistance was raised 50%")


@pytest.mark.parametrize("plan_response, reason", [
    (message([{"type": "text", "text": "Sure, SVR up 50%."}]), "no tool call"),
    (message([], stop_reason="refusal"), "refusal"),
    (message([{"type": "tool_use", "id": "t", "name": "compare_scenario",
               "input": {"changes": "lots", "heart_rate_bpm": None, "rationale": ""}}],
             stop_reason="tool_use"), "invalid tool input"),
])
def test_claude_plan_failure_falls_back_to_regex(monkeypatch, svr_runs, plan_response, reason):
    out = run_with(monkeypatch, svr_runs, FakeClient(plan_response))
    assert out["plan"]["source"] == "regex"
    assert out["plan"]["changes"] == {"systemic_arterial_resistance": pytest.approx(1.5)}
    assert f"Claude planner failed: {reason}" in out["plan"]["rationale"]
    assert out["issues"] == []


def test_summary_with_invented_number_is_rejected(monkeypatch, svr_runs):
    bad = message([{"type": "text", "text": "Mean arterial pressure rose to 187.3 mmHg."}])
    out = run_with(monkeypatch, svr_runs, FakeClient(PLAN_CALL, bad))
    assert out["analysis_source"].startswith("template (Claude summary rejected")
    assert "187.3" in out["analysis_source"] and "187.3" not in out["analysis"]
    assert out["analysis"].startswith("Modification: systemic arterial resistance x1.50")


def test_summary_refusal_falls_back_to_template(monkeypatch, svr_runs):
    out = run_with(monkeypatch, svr_runs, FakeClient(PLAN_CALL, message([], stop_reason="refusal")))
    assert out["analysis_source"] == "template (Claude failed: refusal)"


# ----------------------------------------------------------------------------- end to end
COMMON_KEYS = {"query", "kind", "plan", "issues", "history", "analysis", "analysis_source"}


def test_end_to_end_compare_without_key():
    out = workflow.run_workflow("Increase systemic vascular resistance by 50%")
    assert set(out) == COMMON_KEYS | {"baseline", "modified", "comparison"}
    assert out["kind"] == "compare" and out["issues"] == []
    assert out["plan"]["source"] == "regex" and out["analysis_source"] == "template"
    comp = out["comparison"]
    assert set(comp) == set(out["modified"]["metrics"])
    assert set(comp["stroke_volume_mL"]) == {"baseline", "modified", "delta", "pct_change"}
    assert comp["mean_arterial_bp_mmHg"]["delta"] > 0
    assert comp["systolic_bp_mmHg"]["baseline"] == out["baseline"]["metrics"]["systolic_bp_mmHg"]
    (h,) = out["history"]
    assert h == {"attempt": 1, "issues": [], "num_beats": 10, "dt": 1e-3,
                 "method": "forward_euler"}


def test_end_to_end_small_sweep():
    out = workflow.run_workflow("sweep lv contractility from 0.8 to 1.2 in 3 steps")
    assert set(out) == COMMON_KEYS | {"sweep"}
    assert out["kind"] == "sweep" and out["history"] == [] and out["issues"] == []
    sweep = out["sweep"]
    assert sweep["parameter"] == "lv_contractility" and len(sweep["runs"]) == 3
    sv = [r["metrics"]["stroke_volume_mL"] for r in sweep["runs"]]
    assert sv == sorted(sv)  # stronger contraction ejects more
    assert out["analysis_source"] == "template"
    assert "Elasticity at baseline" in out["analysis"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the first, unstable attempt overflows
def test_retry_recovers_unstable_time_step():
    """Systemic venous resistance x4 blows up at dt=1 ms; the next ladder rung recovers it."""
    out = workflow.run_workflow("Increase systemic venous resistance 4x")
    assert out["issues"] == [] and out["analysis_source"] == "template"
    assert len(out["history"]) >= 2 and out["history"][0]["issues"]
    assert out["history"][-1]["issues"] == []
    assert [h["attempt"] for h in out["history"]] == list(range(1, len(out["history"]) + 1))
