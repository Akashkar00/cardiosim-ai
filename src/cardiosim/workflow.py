"""LangGraph workflow of specialised agents.

    planner --compare--> simulation_agent -> validation_agent --retry--> simulation_agent
       |                                              `--done--> analyst -> END
       `----sweep----> sweep_agent ------------------------------> analyst -> END

* planner: Claude (one strict tool call, `llm.plan_with_claude`), else a deterministic regex
  planner. Both produce a `CompareRequest` / `SweepRequest` and go through
  `ScenarioPlan.from_request`, which drops unknown parameters and clamps every value.
* simulation_agent: baseline + modified run on the current `RETRY_LADDER` rung.
* validation_agent: `validate_result` on both runs; loops back with the next rung while issues
  remain and rungs remain.
* sweep_agent: `run_sweep` (which validates and retries each factor itself).
* analyst: comparison table or per-factor sweep table with sensitivities, a template summary
  always, and Claude's summary only if every number in it is found in the data it was given.

All numbers come from the simulation; Claude only interprets the request and phrases the
explanation, and the output says which path was used (`plan["source"]`, `analysis_source`).
"""
from __future__ import annotations

import copy
import math
import re
from functools import lru_cache
from typing import Iterable, TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm
from .schemas import PARAMETERS, CompareRequest, ScenarioPlan, SweepRequest
from .simulation import BASELINE_HR_HZ, beats_for, run_simulation
from .sweep import run_sweep
from .validator import RETRY_LADDER, numerically_sound, validate_result

MAX_QUERY_CHARS = 500
BASELINE_BPM = BASELINE_HR_HZ * 60
TACHYCARDIA_BPM, BRADYCARDIA_BPM = 120.0, 50.0
DEFAULT_SWEEP = (0.5, 2.0, 5)  # start, stop, steps when the request gives no range
SENSITIVITY_METRICS = ("mean_arterial_bp_mmHg", "pulse_pressure_mmHg", "stroke_volume_mL",
                       "ejection_fraction_pct", "cardiac_output_L_min", "stroke_work_J")
SWEEP_TABLE_METRICS = ("systolic_bp_mmHg", "diastolic_bp_mmHg") + SENSITIVITY_METRICS


class State(TypedDict, total=False):
    query: str
    plan: ScenarioPlan
    attempt: int              # index of the next RETRY_LADDER rung
    run: dict                 # num_beats, dt, method of the latest compare attempt
    baseline: dict | None
    modified: dict | None
    sim_errors: list[str]
    issues: list[str]
    final: bool               # issues are range-only: retrying cannot help
    history: list[dict]
    sweep: dict | None
    comparison: dict
    analysis: str
    analysis_source: str


# ----------------------------------------------------------------------------- regex planner
NUM = r"(\d+(?:\.\d+)?)"
HR_WORDS = r"heart\s*rate|\bhr\b|pulse(?!\s*pressure)|\bbpm\b|tachycard|bradycard"
DECREASE = (r"decreas|reduc|lower|drop|fall|cut|weak|impair|depress|\bless\b|loss|diminish"
            r"|\blow\b|slow")
INCREASE = r"increas|rais|higher|\bhigh\b|boost|enhanc|strong|\bmore\b|elevat|fast"
SWEEP_WORDS = r"\bsweep|sensitiv|\bvary|\bvarying|\bvariation|dose.?response|range of|over a range"
CLAUSE_SPLIT = (r"\band\b|[,;]|\bthen\b|\bwhile\b|\bat\b(?=\s+\d)"
                r"|\bwith\b(?=\s+(?:a\s+|an\s+)?(?:heart|hr\b|pulse))")


def _factor(text: str) -> float | None:
    """Relative change in one clause: '+40%' -> 1.4, 'to 60%' -> 0.6, 'halve' -> 0.5."""
    m = (re.search(rf"\bto\s+{NUM}\s*%", text)
         or re.search(rf"{NUM}\s*%\s*of\s+(?:baseline|normal|control)", text))
    if m:
        return float(m.group(1)) / 100
    if m := re.search(rf"{NUM}\s*%", text):
        pct = float(m.group(1)) / 100
        return 1 - pct if re.search(DECREASE, text) else 1 + pct
    m = (re.search(rf"(?:\bx|×|factor of)\s*{NUM}", text)
         or re.search(rf"{NUM}\s*(?:x\b|×|times|-?fold)", text))
    if m:
        f = float(m.group(1))
        return 1 / f if f > 1 and re.search(DECREASE, text) else f
    if "doubl" in text:
        return 2.0
    if "tripl" in text:
        return 3.0
    if re.search(r"halv|by half|in half", text):
        return 0.5
    if re.search(r"hypertens|vasoconstrict", text) or re.search(INCREASE, text):
        return 1.5
    if "vasodilat" in text or re.search(DECREASE, text):
        return 0.7
    return None


def _parameter(text: str) -> str | None:
    """Which of the 8 model parameters a clause is about, or None."""
    pulmonary = bool(re.search(r"pulmon|\blung|\bpvr\b", text))
    right = bool(re.search(r"\brv\b|right ventric|right heart|right-sided", text))
    if re.search(r"contracti|inotrop|elastance|heart failure|systolic dysfunction|cardiomyopath"
                 r"|\bhf\b", text):
        return "rv_contractility" if right else "lv_contractility"
    if re.search(r"complian|stiff|distensib|elastic", text):
        return "pulmonary_arterial_compliance" if pulmonary else "systemic_arterial_compliance"
    if re.search(r"resist|\bsvr\b|\bpvr\b|vascular|afterload|vasoconstrict|vasodilat|hypertens",
                 text):
        venous = bool(re.search(r"venou|\bvein", text))
        side = "pulmonary" if pulmonary else "systemic"
        return f"{side}_{'venous' if venous else 'arterial'}_resistance"
    return None


def _parameter_factor(name: str, text: str) -> float | None:
    f = _factor(text)
    if PARAMETERS[name].group == "compliance" and "stiff" in text:
        return 0.5 if f is None else 1 / f  # stiffness is the inverse of compliance
    if f is None and PARAMETERS[name].group == "contractility":
        if re.search(r"heart failure|dysfunction|cardiomyopath|negative inotrop|\bhf\b", text):
            return 0.5
        if "inotrop" in text:
            return 1.5
    return f


def _heart_rate(clause: str) -> float | None:
    if m := re.search(rf"{NUM}\s*(?:bpm|beats)", clause):
        return float(m.group(1))
    if re.search(r"%|\d\s*(?:x\b|×|times|fold)|doubl|halv", clause):
        return BASELINE_BPM * _factor(clause)
    if m := re.search(rf"\b(?:to|at|of)\s+{NUM}\b", clause):
        return float(m.group(1))
    if "tachycard" in clause:
        return TACHYCARDIA_BPM
    if "bradycard" in clause:
        return BRADYCARDIA_BPM
    if (f := _factor(clause)) is not None:
        return BASELINE_BPM * f
    return None


def _sweep_request(text: str) -> SweepRequest | None:
    if not re.search(SWEEP_WORDS, text) or (name := _parameter(text)) is None:
        return None
    spec = PARAMETERS[name]
    start, stop = max(spec.lo, DEFAULT_SWEEP[0]), min(spec.hi, DEFAULT_SWEEP[1])
    steps = DEFAULT_SWEEP[2]
    unit = r"\s*(%|x\b|×)?"
    m = (re.search(rf"(?:from|between)\s+{NUM}{unit}\s*(?:to|and|-|–)\s*{NUM}{unit}", text)
         or re.search(rf"{NUM}{unit}\s*(?:-|–)\s*{NUM}{unit}", text))
    if m:
        start, stop = float(m.group(1)), float(m.group(3))
        if "%" in (m.group(2), m.group(4)):
            start, stop = start / 100, stop / 100
    if m := re.search(r"(\d+)\s*(?:steps|points|values|levels|factors|runs)", text):
        steps = int(m.group(1))
    bpm = float(m.group(1)) if (m := re.search(rf"{NUM}\s*bpm", text)) else None
    return SweepRequest(parameter=name, start=start, stop=stop, steps=steps, heart_rate_bpm=bpm,
                        rationale=f"sweep {name} from {start:g} to {stop:g} in {steps} steps")


def _compare_request(text: str) -> CompareRequest:
    changes: dict[str, float] = {}
    bpm = None
    notes = []
    for clause in re.split(CLAUSE_SPLIT, text):
        if not clause.strip():
            continue
        if re.search(HR_WORDS, clause):
            if (value := _heart_rate(clause)) is not None:
                bpm = value
                notes.append(f"heart rate {bpm:.0f} bpm")
        elif (name := _parameter(clause)) and (f := _parameter_factor(name, clause)) is not None:
            changes[name] = f
            notes.append(f"{name} x{f:.2f}")
    return CompareRequest(changes=[{"parameter": k, "factor": v} for k, v in changes.items()],
                          heart_rate_bpm=bpm, rationale=", ".join(notes) or "no change recognised")


def regex_request(query: str) -> CompareRequest | SweepRequest:
    """Deterministic planner (no LLM): the same tool arguments Claude would produce."""
    text = query.lower()
    return _sweep_request(text) or _compare_request(text)


def regex_plan(query: str, why: str = "") -> ScenarioPlan:
    request = regex_request(query)
    request.rationale = f"regex planner{f' ({why})' if why else ''}: {request.rationale}"
    return ScenarioPlan.from_request(request, source="regex")


def clean_query(query: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", str(query or ""))
    return text.strip()[:MAX_QUERY_CHARS]


# ----------------------------------------------------------------------------- agents
def planner(state: State) -> State:
    query = clean_query(state["query"])
    client = llm.get_client()
    if client is None:
        plan = regex_plan(query, llm.disabled_reason())
    else:
        try:
            plan = llm.plan_with_claude(query, client=client)
        except llm.LLMError as exc:
            plan = regex_plan(query, f"Claude planner failed: {exc}")
        except Exception as exc:  # never let an unexpected client bug crash the workflow
            plan = regex_plan(query, f"Claude planner failed: {type(exc).__name__}")
    return {"plan": plan, "attempt": 0, "history": [], "issues": []}


def route_plan(state: State) -> str:
    return state["plan"].kind


@lru_cache(maxsize=8)
def _cached_baseline(num_beats: int, dt: float, method: str) -> dict:
    return run_simulation({}, None, num_beats=num_beats, dt=dt, method=method)


def _baseline(num_beats: int, dt: float, method: str) -> dict:
    """The unmodified model is the same for every query: run it once per numerical setting."""
    return copy.deepcopy(_cached_baseline(num_beats, dt, method))


def simulation_agent(state: State) -> State:
    plan, attempt = state["plan"], state.get("attempt", 0)
    step = RETRY_LADDER[attempt]
    beats = beats_for(max(BASELINE_HR_HZ, plan.heart_rate_hz or 0.0))
    run = {"num_beats": math.ceil(beats * step["beats_factor"]), "dt": step["dt"],
           "method": step["method"]}
    out: State = {"run": run, "baseline": None, "modified": None, "sim_errors": []}
    jobs = (("baseline", lambda: _baseline(**run)),
            ("modified", lambda: run_simulation(dict(plan.changes), plan.heart_rate_hz, **run)))
    for label, job in jobs:
        try:
            out[label] = job()
        except Exception as exc:  # a solver failure is a retryable issue, not a crash
            out["sim_errors"].append(f"{label}: simulation raised {type(exc).__name__}: {exc}")
    return out


def validation_agent(state: State) -> State:
    issues = list(state.get("sim_errors", []))
    for label in ("baseline", "modified"):
        if (result := state.get(label)) is not None:
            issues += [f"{label}: {i}" for i in validate_result(result)]
    attempt = state.get("attempt", 0) + 1
    history = [*state.get("history", []), {"attempt": attempt, "issues": issues, **state["run"]}]
    # Only plausible-range bounds failed: the numbers are trustworthy but physiologically
    # extreme, and a finer solver or more beats would not change them, so stop retrying.
    results = [state.get(k) for k in ("baseline", "modified")]
    final = bool(issues) and not state.get("sim_errors") and all(
        r is not None and numerically_sound(r) for r in results)
    return {"issues": issues, "history": history, "attempt": attempt, "final": final}


def route_validation(state: State) -> str:
    if not state["issues"] or state.get("final") or state["attempt"] >= len(RETRY_LADDER):
        return "analyst"
    return "retry"


def sweep_agent(state: State) -> State:
    sw = state["plan"].sweep
    try:
        result = run_sweep(sw.parameter, list(sw.factors), state["plan"].heart_rate_hz)
    except Exception as exc:
        return {"sweep": None, "issues": [f"sweep raised {type(exc).__name__}: {exc}"]}
    issues = [] if result.get("baseline") else ["baseline run failed validation"]
    for r in result.get("runs", []):
        if r.get("metrics") is None:
            issues.append(f"factor {r['factor']:g}: " + "; ".join(r.get("issues") or ["failed"]))
    return {"sweep": result, "issues": issues}


# ----------------------------------------------------------------------------- analysis
def _round(x):
    return round(x, 3) if isinstance(x, (int, float)) and math.isfinite(x) else None


def _pct(new: float, old: float) -> float:
    return 100 * (new - old) / old if old else float("nan")


def build_comparison(baseline: dict, modified: dict) -> dict:
    """{metric: {baseline, modified, delta, pct_change}} for every simulation metric."""
    out = {}
    for k, m in modified["metrics"].items():
        b = baseline["metrics"][k]
        out[k] = {"baseline": b, "modified": m, "delta": m - b, "pct_change": _pct(m, b)}
    return out


def sensitivities(sweep: dict) -> dict:
    """Elasticity d ln(metric) / d ln(factor) around factor 1, from the nearest valid runs.

    Uses the sweep's own `sensitivity` when it provides one.
    """
    if sweep.get("sensitivity"):
        return dict(sweep["sensitivity"])
    base = sweep.get("baseline")
    if not base:
        return {}
    pts = [(r["factor"], r["metrics"]) for r in sweep.get("runs", [])
           if r.get("metrics") and r["factor"] > 0 and r["factor"] != 1.0]
    lo = max((p for p in pts if p[0] < 1), key=lambda p: p[0], default=(1.0, base))
    hi = min((p for p in pts if p[0] > 1), key=lambda p: p[0], default=(1.0, base))
    if lo[0] == hi[0]:
        return {}
    out = {}
    for k in SENSITIVITY_METRICS:
        a, b = lo[1].get(k), hi[1].get(k)
        if a and b and a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b):
            out[k] = math.log(b / a) / math.log(hi[0] / lo[0])
    return out


def compare_payload(plan: ScenarioPlan, comparison: dict) -> dict:
    """Everything the analyst may quote for a comparison (rounded)."""
    return {
        "kind": "compare",
        "changes": {PARAMETERS[k].label: {"factor": v, "change_pct": _round((v - 1) * 100)}
                    for k, v in plan.changes.items()},
        "baseline_heart_rate_bpm": BASELINE_BPM,
        "comparison": {k: {f: _round(x) for f, x in row.items()} for k, row in comparison.items()},
        "notes": plan.notes,
    }


def sweep_payload(plan: ScenarioPlan, sweep: dict) -> dict:
    """Per-factor table plus sensitivities for a sweep (rounded)."""
    base = sweep.get("baseline") or {}
    rows = []
    for r in sweep.get("runs", []):
        m = r.get("metrics")
        rows.append({
            "factor": _round(r["factor"]),
            "change_pct": _round((r["factor"] - 1) * 100),
            "metrics": {k: _round(m.get(k)) for k in SWEEP_TABLE_METRICS} if m else None,
            "pct_vs_baseline": ({k: _round(_pct(m[k], base[k])) for k in SWEEP_TABLE_METRICS
                                 if k in m and base.get(k)} if m and base else None),
        })
    return {
        "kind": "sweep",
        "parameter": PARAMETERS[sweep["parameter"]].label,
        "heart_rate_bpm": _round(plan.heart_rate_hz * 60) if plan.heart_rate_hz else BASELINE_BPM,
        "baseline": {k: _round(base.get(k)) for k in SWEEP_TABLE_METRICS} if base else None,
        "table": rows,
        "sensitivity": {k: _round(v) for k, v in sensitivities(sweep).items()},
        "notes": plan.notes,
    }


def _numbers(node) -> list[float]:
    if isinstance(node, bool) or node is None:
        return []
    if isinstance(node, (int, float)):
        return [abs(float(node))] if math.isfinite(node) else []
    if isinstance(node, dict):
        return [x for v in node.values() for x in _numbers(v)]
    if isinstance(node, (list, tuple)):
        return [x for v in node for x in _numbers(v)]
    return []


def allowed_numbers(payload: dict) -> list[float]:
    """Every number in the analyst payload (absolute values) plus the 75 bpm baseline."""
    return _numbers(payload) + [BASELINE_BPM]


def unsupported_numbers(text: str, allowed: Iterable[float]) -> list[str]:
    """Numbers in `text` that match no allowed value at the precision they are written with."""
    allowed = list(allowed)
    bad = []
    for tok in re.findall(r"\d+(?:\.\d+)?", text):
        x = float(tok)
        decimals = len(tok.split(".")[1]) if "." in tok else 0
        if x <= 10 and decimals == 0:
            continue  # small counts such as "two beats" or "4 chambers"
        tol = 10 ** -decimals  # one unit in the last written digit
        if not any(abs(a - x) <= tol for a in allowed):
            bad.append(tok)
    return bad


def template_compare(plan: ScenarioPlan, comp: dict) -> str:
    parts = [f"{_label(k)} x{v:.2f}" for k, v in plan.changes.items()]
    if plan.heart_rate_hz:
        parts.append(f"heart rate {plan.heart_rate_hz * 60:.0f} bpm")
    mp, sp = comp["mean_arterial_bp_mmHg"], comp["systolic_bp_mmHg"]
    sv, ef = comp["stroke_volume_mL"], comp["ejection_fraction_pct"]
    co = comp["cardiac_output_L_min"]
    return (f"Modification: {', '.join(parts) or 'none'}. Mean arterial pressure went from "
            f"{mp['baseline']:.1f} to {mp['modified']:.1f} mmHg ({mp['pct_change']:+.1f}%), "
            f"systolic from {sp['baseline']:.1f} to {sp['modified']:.1f} mmHg. "
            f"Stroke volume changed {sv['pct_change']:+.1f}%, ejection fraction "
            f"{ef['baseline']:.1f}% -> {ef['modified']:.1f}%, cardiac output "
            f"{co['baseline']:.2f} -> {co['modified']:.2f} L/min. "
            "Results are from a lumped-parameter model, not patient data.")


SWEEP_TEXT = {"mean_arterial_bp_mmHg": ("mean arterial pressure", "mmHg", 1),
              "stroke_volume_mL": ("stroke volume", "mL", 1),
              "cardiac_output_L_min": ("cardiac output", "L/min", 2),
              "ejection_fraction_pct": ("ejection fraction", "%", 1)}
SENS_SHORT = {"mean_arterial_bp_mmHg": "MAP", "pulse_pressure_mmHg": "pulse pressure",
              "stroke_volume_mL": "SV", "ejection_fraction_pct": "EF",
              "cardiac_output_L_min": "CO", "stroke_work_J": "stroke work"}


def _label(name: str) -> str:
    """Parameter label for mid-sentence use: 'systemic arterial resistance', 'LV contractility'."""
    label = PARAMETERS[name].label
    return label if label.split()[0].isupper() else label[0].lower() + label[1:]


def template_sweep(plan: ScenarioPlan, sweep: dict) -> str:
    label = _label(sweep["parameter"])
    ok = [r for r in sweep["runs"] if r.get("metrics")]
    hr = f" at {plan.heart_rate_hz * 60:.0f} bpm" if plan.heart_rate_hz else ""
    parts = [f"Swept {label} from x{sweep['factors'][0]:.2f} to x{sweep['factors'][-1]:.2f} "
             f"({len(sweep['factors'])} runs){hr}."]
    if ok:
        first, last = ok[0], ok[-1]
        ranges = [f"{name} {first['metrics'][k]:.{d}f} -> {last['metrics'][k]:.{d}f} {unit}"
                  for k, (name, unit, d) in SWEEP_TEXT.items()]
        parts.append(f"From x{first['factor']:.2f} to x{last['factor']:.2f}: "
                     + "; ".join(ranges) + ".")
    if sens := sensitivities(sweep):
        parts.append("Elasticity at baseline (d ln metric / d ln factor): "
                     + ", ".join(f"{SENS_SHORT.get(k, k)} {v:+.2f}" for k, v in sens.items())
                     + ".")
    if failed := [r["factor"] for r in sweep["runs"] if not r.get("metrics")]:
        parts.append("Failed validation after retries at factors "
                     + ", ".join(f"x{f:.2f}" for f in failed) + ".")
    parts.append("Results are from a lumped-parameter model, not patient data.")
    return " ".join(parts)


def _llm_summary(template: str, payload: dict) -> tuple[str, str]:
    """Claude's summary if available and grounded, else the template with the reason."""
    client = llm.get_client()
    if client is None:
        return template, "template"
    try:
        text = llm.summarize(payload, client=client)
    except llm.LLMError as exc:
        return template, f"template (Claude failed: {exc})"
    except Exception as exc:  # never let an unexpected client bug crash the workflow
        return template, f"template (Claude failed: {type(exc).__name__})"
    if bad := unsupported_numbers(text, allowed_numbers(payload)):
        return template, ("template (Claude summary rejected: unsupported numbers "
                          f"{', '.join(bad[:5])})")
    return text, "claude"


def analyst(state: State) -> State:
    plan, issues = state["plan"], state.get("issues", [])
    if plan.kind == "sweep":
        sweep = state.get("sweep")
        runs_ok = bool(sweep) and any(r.get("metrics") for r in sweep.get("runs", []))
        if not runs_ok or not sweep.get("baseline"):
            return {"analysis": "Sweep failed validation after retries: " + "; ".join(issues),
                    "analysis_source": "none"}
        analysis, source = _llm_summary(template_sweep(plan, sweep), sweep_payload(plan, sweep))
        return {"analysis": analysis, "analysis_source": source}
    if issues:
        return {"comparison": {}, "analysis": "Simulation failed validation after retries: "
                + "; ".join(issues), "analysis_source": "none"}
    comp = build_comparison(state["baseline"], state["modified"])
    analysis, source = _llm_summary(template_compare(plan, comp), compare_payload(plan, comp))
    return {"comparison": comp, "analysis": analysis, "analysis_source": source}


# ----------------------------------------------------------------------------- graph
def build_graph():
    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("simulation_agent", simulation_agent)
    g.add_node("validation_agent", validation_agent)
    g.add_node("sweep_agent", sweep_agent)
    g.add_node("analyst", analyst)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_plan,
                            {"compare": "simulation_agent", "sweep": "sweep_agent"})
    g.add_edge("simulation_agent", "validation_agent")
    g.add_conditional_edges("validation_agent", route_validation,
                            {"retry": "simulation_agent", "analyst": "analyst"})
    g.add_edge("sweep_agent", "analyst")
    g.add_edge("analyst", END)
    return g.compile()


_GRAPH = None


def get_graph():
    """The compiled graph, built once per process."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def run_workflow(query: str) -> dict:
    """Run the agent graph and return the output contract the dashboard codes against.

    common: query, kind ("compare" | "sweep"), plan (ScenarioPlan.model_dump()), issues,
        history ([{attempt, issues, num_beats, dt, method}], empty for sweeps), analysis,
        analysis_source ("claude" | "template" | "template (<reason>)" | "none").
    compare adds: baseline, modified (run_simulation results), comparison
        ({metric: {baseline, modified, delta, pct_change}}).
    sweep adds: sweep (the run_sweep result, unchanged).
    """
    query = clean_query(query)
    s = get_graph().invoke({"query": query})
    plan: ScenarioPlan = s["plan"]
    out = {"query": query, "kind": plan.kind, "plan": plan.model_dump(),
           "issues": s.get("issues", []), "history": s.get("history", []),
           "analysis": s["analysis"], "analysis_source": s["analysis_source"]}
    if plan.kind == "compare":
        out.update(baseline=s.get("baseline"), modified=s.get("modified"),
                   comparison=s.get("comparison", {}))
    else:
        out["sweep"] = s.get("sweep")
    return out
