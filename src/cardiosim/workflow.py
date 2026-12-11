"""LangGraph workflow: Planner -> Simulator -> Validator (retry) -> Analyst.

The LLM (Groq) only parses the request and phrases the summary. All numbers come from the
real simulation; without a GROQ_API_KEY a deterministic regex planner / template analyst is used
and the output says so (`plan["source"]`, `analysis_source`).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .simulation import RESISTANCE_PARAMS, run_simulation
from .validator import validate_result

MAX_RETRIES = 2
MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
SCALE_LIMITS = (0.2, 4.0)
HR_LIMITS = (0.8, 3.0)  # Hz


class State(TypedDict, total=False):
    query: str
    plan: dict
    baseline: dict
    modified: dict
    attempt: int
    num_beats: int
    dt: float
    issues: list[str]
    sim_error: str
    history: list[dict]
    comparison: dict
    analysis: str
    analysis_source: str


# ----------------------------------------------------------------------------- LLM helpers
def _groq_client():
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    from groq import Groq

    return Groq(api_key=key)


def _chat(client, system: str, user: str, json_mode: bool = False) -> str:
    kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **kwargs,
    )
    return r.choices[0].message.content


PLANNER_PROMPT = (
    "Extract simulation parameters from the user's request. Reply with JSON only: "
    '{"resistance_scale": {<name>: <factor>}, "heart_rate_hz": <number or null>, "rationale": "<short>"}. '
    f"Allowed names: {list(RESISTANCE_PARAMS)}. A factor is relative to baseline "
    "(+50% -> 1.5, halve -> 0.5). Use an empty object if no resistance change is requested."
)


def regex_plan(query: str) -> dict:
    """Deterministic fallback planner (no LLM)."""
    q = query.lower()
    name = "systemic_arterial"
    if "pulmon" in q:
        name = "pulmonary_arterial"
    elif "venous" in q or "venou" in q:
        name = "systemic_venous"
    factor = None
    if m := re.search(r"(\d+(?:\.\d+)?)\s*%", q):
        pct = float(m.group(1)) / 100
        down = re.search(r"decreas|reduc|lower|drop|vasodilat|fall", q)
        factor = 1 - pct if down else 1 + pct
    elif m := re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times|fold)", q):
        factor = float(m.group(1))
    elif "doubl" in q:
        factor = 2.0
    elif "halv" in q:
        factor = 0.5
    elif re.search(r"hypertens|vasoconstrict|increas|rais|higher", q):
        factor = 1.5
    elif re.search(r"vasodilat|decreas|reduc|lower", q):
        factor = 0.7
    hr = None
    if m := re.search(r"(\d+(?:\.\d+)?)\s*bpm", q):
        hr = float(m.group(1)) / 60
    return {"resistance_scale": {name: factor} if factor else {}, "heart_rate_hz": hr,
            "rationale": "regex fallback (no Groq key)", "source": "regex"}


def sanitize_plan(plan: dict) -> dict:
    scale = {}
    for k, v in (plan.get("resistance_scale") or {}).items():
        if k in RESISTANCE_PARAMS and isinstance(v, (int, float)):
            scale[k] = min(max(float(v), SCALE_LIMITS[0]), SCALE_LIMITS[1])
    hr = plan.get("heart_rate_hz")
    hr = min(max(float(hr), HR_LIMITS[0]), HR_LIMITS[1]) if isinstance(hr, (int, float)) else None
    return {"resistance_scale": scale, "heart_rate_hz": hr,
            "rationale": str(plan.get("rationale", "")), "source": plan.get("source", "groq")}


# ----------------------------------------------------------------------------- nodes
def planner(state: State) -> State:
    plan = None
    client = _groq_client()
    if client is not None:
        try:
            plan = {**json.loads(_chat(client, PLANNER_PROMPT, state["query"], json_mode=True)),
                    "source": "groq"}
        except Exception as exc:  # network/JSON failure -> fall back, never crash
            plan = {**regex_plan(state["query"]), "rationale": f"regex fallback (Groq failed: {exc})"}
    return {"plan": sanitize_plan(plan or regex_plan(state["query"])),
            "attempt": 0, "num_beats": 10, "dt": 1e-3, "history": []}


def simulator(state: State) -> State:
    plan, kw = state["plan"], {"num_beats": state["num_beats"], "dt": state["dt"]}
    try:
        return {"sim_error": "",
                "baseline": run_simulation(**kw),
                "modified": run_simulation(plan["resistance_scale"], plan["heart_rate_hz"], **kw)}
    except Exception as exc:
        return {"sim_error": f"simulation raised {type(exc).__name__}: {exc}"}


def validator(state: State) -> State:
    issues = [state["sim_error"]] if state.get("sim_error") else []
    if not issues:
        for label in ("baseline", "modified"):
            issues += [f"{label}: {i}" for i in validate_result(state[label])]
    history = state.get("history", []) + [{"attempt": state.get("attempt", 0), "issues": issues,
                                            "num_beats": state["num_beats"], "dt": state["dt"]}]
    # Prepare a more careful retry: more beats to settle, smaller time step.
    return {"issues": issues, "history": history, "attempt": state.get("attempt", 0) + 1,
            "num_beats": state["num_beats"] + 5, "dt": state["dt"] / 2}


def route(state: State) -> str:
    return "retry" if state["issues"] and state["attempt"] <= MAX_RETRIES else "analyst"


METRIC_LABELS = ["systolic_bp_mmHg", "diastolic_bp_mmHg", "mean_arterial_bp_mmHg",
                 "peak_lv_pressure_mmHg", "edv_mL", "esv_mL", "stroke_volume_mL",
                 "ejection_fraction_pct", "cardiac_output_L_min", "heart_rate_bpm"]


def build_comparison(baseline: dict, modified: dict) -> dict:
    out = {}
    for k in METRIC_LABELS:
        b, m = baseline["metrics"][k], modified["metrics"][k]
        out[k] = {"baseline": b, "modified": m, "delta": m - b,
                  "pct_change": 100 * (m - b) / b if b else float("nan")}
    return out


def template_summary(plan: dict, comp: dict) -> str:
    c = comp
    changes = ", ".join(f"{k.replace('_', ' ')} x{v:.2f}" for k, v in plan["resistance_scale"].items())
    head = f"Modification: {changes or 'none'}" + (
        f", heart rate {plan['heart_rate_hz'] * 60:.0f} bpm" if plan["heart_rate_hz"] else "") + "."
    return (f"{head} Mean arterial pressure went from {c['mean_arterial_bp_mmHg']['baseline']:.1f} to "
            f"{c['mean_arterial_bp_mmHg']['modified']:.1f} mmHg "
            f"({c['mean_arterial_bp_mmHg']['pct_change']:+.1f}%), systolic from "
            f"{c['systolic_bp_mmHg']['baseline']:.1f} to {c['systolic_bp_mmHg']['modified']:.1f} mmHg. "
            f"Stroke volume changed {c['stroke_volume_mL']['pct_change']:+.1f}%, ejection fraction "
            f"{c['ejection_fraction_pct']['baseline']:.1f}% -> {c['ejection_fraction_pct']['modified']:.1f}%, "
            f"cardiac output {c['cardiac_output_L_min']['baseline']:.2f} -> "
            f"{c['cardiac_output_L_min']['modified']:.2f} L/min. "
            "Results are from a lumped-parameter model, not patient data.")


def analyst(state: State) -> State:
    if state["issues"]:
        return {"comparison": {}, "analysis": "Simulation failed validation after retries: "
                + "; ".join(state["issues"]), "analysis_source": "none"}
    comp = build_comparison(state["baseline"], state["modified"])
    summary, source = template_summary(state["plan"], comp), "template"
    client = _groq_client()
    if client is not None:
        try:
            summary = _chat(client,
                            "You are a cardiovascular physiologist. Write a 4-6 sentence summary comparing "
                            "baseline vs modified simulation. Use ONLY the numbers given; invent none. "
                            "State that it is a lumped-parameter model, not patient data.",
                            json.dumps({"plan": state["plan"], "comparison": comp}))
            source = "groq"
        except Exception:
            pass
    return {"comparison": comp, "analysis": summary, "analysis_source": source}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("planner", planner), ("simulator", simulator),
                     ("validator", validator), ("analyst", analyst)]:
        g.add_node(name, fn)
    g.set_entry_point("planner")
    g.add_edge("planner", "simulator")
    g.add_edge("simulator", "validator")
    g.add_conditional_edges("validator", route, {"retry": "simulator", "analyst": "analyst"})
    g.add_edge("analyst", END)
    return g.compile()


def run_workflow(query: str) -> dict:
    return build_graph().invoke({"query": query})
