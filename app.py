"""CardioSim AI dashboard. Run: PYTHONPATH=src streamlit run app.py"""
from collections import Counter

import pandas as pd
import streamlit as st

from cardiosim import sweep as sweeps
from cardiosim.schemas import HR_LIMITS_BPM, PARAMETERS, SWEEP_STEPS
from cardiosim.simulation import BASELINE_HR_HZ
from cardiosim.ui import charts, theme

# The workflow and the Claude client are optional at import time: the Sensitivity form and the
# explainer page keep working (and say so) if either cannot be loaded.
try:
    from cardiosim import workflow
except Exception as exc:  # noqa: BLE001 - surface any import failure in the UI instead
    workflow, WORKFLOW_ERROR = None, f"{type(exc).__name__}: {exc}"
else:
    WORKFLOW_ERROR = ""
try:
    from cardiosim import llm

    LLM = llm.status()
except Exception:  # noqa: BLE001
    LLM = {"enabled": False, "model": "", "provider": "Anthropic"}
MAX_QUERY_CHARS = getattr(workflow, "MAX_QUERY_CHARS", 500)
CLAUDE_ON = bool(LLM.get("enabled"))

st.set_page_config(page_title="CardioSim AI", page_icon="🫀", layout="wide",
                   initial_sidebar_state="collapsed")
theme.inject_css()

PAGES = [("Scenario Lab", "lab", ":material/science:"),
         ("Run History", "history", ":material/history:"),
         ("Sensitivity", "sensitivity", ":material/tune:"),
         ("How it works", "method", ":material/account_tree:")]
EXAMPLES = [
    ("SVR +50%", "Increase systemic vascular resistance by 50%"),
    ("Stiff arteries", "Reduce systemic arterial compliance by 50%"),
    ("Heart failure", "Reduce LV contractility by 40%"),
    ("Tachycardia 120 bpm", "Increase heart rate to 120 bpm"),
    ("Vasodilation", "Reduce systemic vascular resistance by 30%"),
    ("Pulmonary hypertension", "Double pulmonary arterial resistance"),
    ("Venous obstruction", "Increase systemic venous resistance 4x"),
    ("Combined", "Raise pulse to 100 and reduce pulmonary arterial resistance by 20%"),
]
KPIS = [  # key, label, unit, format, icon, accent, accent background (two rows of four)
    ("mean_arterial_bp_mmHg", "Mean arterial pressure", "mmHg", "{:.1f}", "gauge",
     theme.ROSE, theme.ROSE_50),
    ("systolic_bp_mmHg", "Systolic / diastolic", "mmHg", "{:.0f}", "heart",
     theme.ROSE, theme.ROSE_50),
    ("pulse_pressure_mmHg", "Pulse pressure", "mmHg", "{:.1f}", "wave", theme.ROSE, theme.ROSE_50),
    ("heart_rate_bpm", "Heart rate", "bpm", "{:.0f}", "pulse", theme.VIOLET, theme.VIOLET_50),
    ("stroke_volume_mL", "Stroke volume", "mL", "{:.1f}", "drop", theme.TEAL, theme.TEAL_50),
    ("ejection_fraction_pct", "Ejection fraction", "%", "{:.1f}", "pie", theme.TEAL, theme.TEAL_50),
    ("cardiac_output_L_min", "Cardiac output", "L/min", "{:.2f}", "flow",
     theme.VIOLET, theme.VIOLET_50),
    ("stroke_work_J", "Stroke work", "J", "{:.2f}", "bolt", theme.VIOLET, theme.VIOLET_50),
]
ROW_LABELS = {  # comparison-table order; value format
    "systolic_bp_mmHg": ("Systolic pressure (mmHg)", ".1f"),
    "diastolic_bp_mmHg": ("Diastolic pressure (mmHg)", ".1f"),
    "mean_arterial_bp_mmHg": ("Mean arterial pressure (mmHg)", ".1f"),
    "pulse_pressure_mmHg": ("Pulse pressure (mmHg)", ".1f"),
    "peak_lv_pressure_mmHg": ("Peak LV pressure (mmHg)", ".1f"),
    "edv_mL": ("End-diastolic volume (mL)", ".1f"),
    "esv_mL": ("End-systolic volume (mL)", ".1f"),
    "stroke_volume_mL": ("Stroke volume (mL)", ".1f"),
    "ejection_fraction_pct": ("Ejection fraction (%)", ".1f"),
    "cardiac_output_L_min": ("Cardiac output (L/min)", ".2f"),
    "heart_rate_bpm": ("Heart rate (bpm)", ".0f"),
    "peak_aortic_flow_mL_s": ("Peak aortic flow (mL/s)", ".0f"),
    "stroke_work_J": ("Stroke work (J)", ".3f"),
}
HISTORY_COLS = (("mean_arterial_bp_mmHg", ".1f"), ("pulse_pressure_mmHg", ".1f"),
                ("stroke_volume_mL", ".1f"), ("ejection_fraction_pct", ".1f"),
                ("cardiac_output_L_min", ".2f"), ("heart_rate_bpm", ".0f"))
SWEEP_COLS = (("mean_arterial_bp_mmHg", "MAP (mmHg)", ".1f"),
              ("pulse_pressure_mmHg", "PP (mmHg)", ".1f"),
              ("stroke_volume_mL", "SV (mL)", ".1f"),
              ("ejection_fraction_pct", "EF (%)", ".1f"),
              ("cardiac_output_L_min", "CO (L/min)", ".2f"),
              ("stroke_work_J", "Stroke work (J)", ".3f"))
GROUP_ORDER = ("resistance", "compliance", "contractility")
PARAM_NAMES = sorted(PARAMETERS, key=lambda n: GROUP_ORDER.index(PARAMETERS[n].group))
SECONDS_PER_RUN = (1.5, 3.0)  # forward Euler on a laptop CPU; retries take longer
MAX_HISTORY = 10

state = st.session_state
state.setdefault("page", "lab")
state.setdefault("runs", [])


def go(page: str) -> None:
    state["page"] = page
    state.pop("error", None)


def use_example(text: str) -> None:
    state["query"] = text


def clear_history() -> None:
    state["runs"] = []


# ---------------------------------------------------------------------------------------- top bar
with st.container(key="cs_topbar", horizontal=True, vertical_alignment="center", gap=None):
    theme.html_block(f'<div class="cs-brand">{theme.LOGO_SVG}<div><div class="cs-brand-name">'
                     'CardioSim <span>AI</span></div><div class="cs-brand-sub">'
                     'Closed-loop circulation lab</div></div></div>')
    with st.container(key="cs_nav", horizontal=True, vertical_alignment="center", gap=None):
        for label, page, ic in PAGES:
            st.button(label, key=f"cs_nav_{page}", icon=ic, on_click=go, args=(page,),
                      type="primary" if state["page"] == page else "tertiary")
    theme.html_block(f'<span class="cs-pill cs-ai{"" if CLAUDE_ON else " off"}"><i></i>'
                     f'{"Claude planner on" if CLAUDE_ON else "Claude planner off"}</span>'
                     '<span class="cs-pill"><i></i>Engine ready</span>')


# ---------------------------------------------------------------------------------------- helpers
def ai_label() -> str:
    if CLAUDE_ON:
        return f"Claude · {LLM.get('model') or 'planner'}"
    return "Claude off · regex planner"


def solver_label(method: str | None, dt: float | None) -> str:
    if not method:
        return "solver n/a"
    if method == "forward_euler":
        return f"forward Euler {dt * 1000:g} ms" if dt else "forward Euler"
    return f"SciPy {method}"


def source_label(plan: dict) -> str:
    return {"claude": "Claude", "regex": "Regex parser", "form": "Sweep form"}.get(
        plan.get("source"), str(plan.get("source") or "planner"))


def plan_changes(plan: dict) -> list[str]:
    out = [f"{charts.param_label(k)} ×{v:.2f}" for k, v in (plan.get("changes") or {}).items()]
    if plan.get("heart_rate_hz"):
        out.append(f"heart rate {plan['heart_rate_hz'] * 60:.0f} bpm")
    return out


def sweep_summary(plan: dict) -> str:
    sw = plan.get("sweep") or {}
    f = sw.get("factors") or []
    if not f:
        return "no sweep recognised"
    return (f"{charts.param_label(sw.get('parameter', ''))} ×{min(f):.2f} to ×{max(f):.2f}, "
            f"{len(f)} step{'s' if len(f) != 1 else ''}")


def plan_view(plan: dict) -> None:
    """Plan strip: parameter labels with ×factor, heart rate, and planner notes as warnings."""
    if plan.get("kind") == "sweep":
        chips = [theme.badge(sweep_summary(plan), "teal")]
        if plan.get("heart_rate_hz"):
            chips.append(theme.badge(f"heart rate {plan['heart_rate_hz'] * 60:.0f} bpm", "rose"))
    else:
        chips = [theme.badge(c, "rose") for c in plan_changes(plan)]
    if not chips:
        chips = [theme.badge("no change recognised", "muted")]
    chips += [theme.badge(n, "warn") for n in plan.get("notes") or []]
    theme.html_block(theme.plan_card("Plan", source_label(plan), chips, plan.get("rationale", "")))


def analyst_step(out: dict, passed: bool) -> str:
    src = str(out.get("analysis_source") or "none")
    if src == "claude":
        title, note = "Claude summary", "numbers checked against the simulation"
    elif src.startswith("template"):
        title = "Template summary"
        note = src[len("template"):].strip(" ()") or "written from the simulated numbers"
    else:
        title, note = "No summary", "numbers only" if passed else "nothing to summarise"
    return theme.step("Analyst", title, note, "spark", "ok" if passed else "fail")


def compare_pipeline(out: dict) -> None:
    plan, hist = out["plan"], out.get("history") or []
    last, retries, passed = (hist[-1] if hist else {}), max(len(hist) - 1, 0), not out["issues"]
    if retries:
        val_title = f"{'Passed' if passed else 'Failed'} after {retries} " \
                    f"retr{'y' if retries == 1 else 'ies'}"
    else:
        val_title = "Passed first time" if passed else "Failed"
    val_note = ("Ranges, steady state and physics checks passed" if passed
                else "; ".join(out["issues"])[:160])
    sim_note = (f"{last.get('num_beats', '?')} beats · "
                f"{solver_label(last.get('method'), last.get('dt'))}" if last else "not run")
    theme.html_block(theme.steps(
        theme.step("Planner", source_label(plan), ", ".join(plan_changes(plan))
                   or "no change recognised", "plan", "ok"),
        theme.step("Simulator", "Baseline + modified", sim_note, "cpu",
                   "ok" if passed else "fail"),
        theme.step("Validator", val_title, val_note, "shield",
                   "fail" if not passed else ("warn" if retries else "ok")),
        analyst_step(out, passed),
    ))


def sweep_pipeline(out: dict) -> None:
    runs = out["sweep"]["runs"]
    ok = [r for r in runs if r.get("metrics")]
    retried = sum(1 for r in runs if r.get("attempts", 1) > 1)
    solvers = Counter(solver_label(r.get("method"), r.get("dt")) for r in runs)
    sim_note = " · ".join(f"{k} ×{v}" for k, v in solvers.items()) or "no runs"
    v_state = "fail" if not ok else ("warn" if retried or len(ok) < len(runs) else "ok")
    v_note = (f"{retried} run{'s' if retried != 1 else ''} needed retries"
              if retried else "every run passed first time")
    if len(ok) < len(runs):
        v_note = f"{len(runs) - len(ok)} failed, shown as gaps; " + v_note
    theme.html_block(theme.steps(
        theme.step("Planner", source_label(out["plan"]), sweep_summary(out["plan"]), "plan", "ok"),
        theme.step("Simulator", f"{len(runs)} factors + baseline", sim_note, "cpu",
                   "ok" if ok else "fail"),
        theme.step("Validator", f"{len(ok)}/{len(runs)} runs passed", v_note, "shield", v_state),
        analyst_step(out, bool(ok)),
    ))


def metric_row(out: dict, key: str) -> dict | None:
    """Comparison row for `key`, derived from the raw metrics if the workflow did not include it."""
    if key in (out.get("comparison") or {}):
        return out["comparison"][key]
    b = out["baseline"]["metrics"].get(key)
    m = out["modified"]["metrics"].get(key)
    if b is None or m is None:
        return None
    return {"baseline": b, "modified": m, "delta": m - b,
            "pct_change": 100 * (m - b) / b if b else float("nan")}


def kpis(out: dict) -> None:
    cards = []
    for key, label, unit, fmt, ic, accent, bg in KPIS:
        row = metric_row(out, key)
        if row is None:
            continue
        value, base = fmt.format(row["modified"]), fmt.format(row["baseline"])
        dia = metric_row(out, "diastolic_bp_mmHg")
        if key == "systolic_bp_mmHg" and dia:
            value = f"{row['modified']:.0f}/{dia['modified']:.0f}"
            base = f"{row['baseline']:.0f}/{dia['baseline']:.0f}"
        cards.append(theme.kpi(label, value, unit, base, row["pct_change"], row["delta"], ic,
                               accent, bg))
    theme.html_block(theme.kpi_row(*cards, four_columns=True))


def comparison_rows(out: dict) -> list[tuple[str, str, dict]]:
    rows = [(k, *ROW_LABELS[k], metric_row(out, k)) for k in ROW_LABELS]
    return [(label, fmt, r) for _, label, fmt, r in rows if r is not None]


def comparison_table(rows: list[tuple[str, str, dict]]) -> str:
    cells = [[theme.e(label), f"{r['baseline']:{fmt}}", f"{r['modified']:{fmt}}",
              theme.change_cell(r["delta"], r["pct_change"])] for label, fmt, r in rows]
    return theme.table(["Metric", "Baseline", "Modified", "Change"], cells, numeric={1, 2})


def plot(container, fig, key: str) -> None:
    container.plotly_chart(fig, width="stretch", theme=None, config=charts.CONFIG, key=key)


def run_query(query: str) -> dict | None:
    """Call the workflow; on any failure keep the page alive and show what went wrong."""
    state.pop("error", None)
    if workflow is None:
        state["error"] = f"The workflow could not be loaded ({WORKFLOW_ERROR})."
        return None
    try:
        out = workflow.run_workflow(query)
    except Exception as exc:  # noqa: BLE001
        state["error"] = f"The workflow raised {type(exc).__name__}: {exc}"
        return None
    if out.get("kind") == "sweep":
        state["sweep_out"] = out
    else:
        state["out"] = out
        if not out.get("issues"):
            label = ", ".join(plan_changes(out["plan"])) or "no change"
            state["runs"] = (state["runs"] + [{"query": query, "label": label, "out": out}])[
                -MAX_HISTORY:]
    return out


def error_notice() -> None:
    if state.get("error"):
        theme.html_block(theme.notice(state["error"][:400], "danger", "x", "Something went wrong."))


def time_hint(n_runs: int) -> str:
    lo, hi = (n_runs * s for s in SECONDS_PER_RUN)
    return f"about {lo:.0f}–{hi:.0f} s"


# ---------------------------------------------------------------------------------------- pages
def lab_page() -> None:
    theme.html_block(theme.hero(
        "Scenario Lab", "What happens to the heart <em>if…?</em>",
        "Describe a change in plain language. CardioSim plans it, runs a closed-loop simulation of "
        "the heart and circulation at baseline and modified, validates both runs, and explains "
        "the difference.",
        theme.badges(theme.badge("Regazzoni 2020 model", dot=True), theme.badge(ai_label()),
                     theme.badge("CPU · a few seconds per scenario"))))
    if workflow is None:
        theme.html_block(theme.notice(
            f"The scenario workflow is unavailable ({WORKFLOW_ERROR[:200]}). The Sensitivity "
            "page's sweep form still works.", "warn", "shield", "Workflow offline."))

    with st.container(key="cs_scenario"):
        theme.html_block('<div class="cs-eyebrow" style="margin-bottom:.45rem">'
                         'Try a scenario</div>')
        with st.container(key="cs_examples", horizontal=True, gap=None):
            for i, (label, text) in enumerate(EXAMPLES):
                st.button(label, key=f"cs_ex_{i}", help=text, on_click=use_example, args=(text,))
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        query = c1.text_input("Scenario", key="query", max_chars=MAX_QUERY_CHARS,
                              placeholder="e.g. Reduce LV contractility by 40%")
        run = c2.button("Run simulation", type="primary", icon=":material/play_arrow:",
                        disabled=workflow is None or not (query or "").strip(), width="stretch")
    if run:
        with st.spinner("Planning · simulating baseline and modified circulation · validating… "
                        "(usually 3–10 s, longer if a retry switches solver)"):
            res = run_query(query)
        state["lab_last_kind"] = res.get("kind") if res else None
    error_notice()

    if state.get("lab_last_kind") == "sweep" and state.get("sweep_out"):
        sw = state["sweep_out"]
        theme.html_block(theme.section("Pipeline", f"Request: “{sw['query']}”"))
        plan_view(sw["plan"])
        theme.html_block(theme.notice(
            "This request asks for a parameter sweep. Its table, response curves and sensitivity "
            "ranking are on the Sensitivity page.", "muted", "sliders", "Sweep ready."))
        st.button("View sweep on the Sensitivity page", type="primary",
                  icon=":material/arrow_forward:", on_click=go, args=("sensitivity",))
        return

    out = state.get("out")
    if not out:
        theme.html_block(theme.empty_state(
            "Pick a scenario to begin",
            "Results appear here: a pipeline trace, key haemodynamic metrics, pressure-volume "
            "loops, pressure and blood-flow waveforms and a written analysis."))
        return
    compare_view(out)


def compare_view(out: dict) -> None:
    theme.html_block(theme.section("Pipeline", f"Request: “{out['query']}”"))
    plan_view(out["plan"])
    compare_pipeline(out)
    if out["issues"]:
        theme.html_block(theme.notice(
            "The simulation did not pass validation after its retries, so no results are shown. "
            "Try a smaller change.", "danger", "x", "Validation failed."))
        return

    theme.html_block(theme.section("Haemodynamics",
                                   "Modified values; the chip shows the change from baseline"))
    kpis(out)

    theme.html_block(theme.section("Waveforms", "Final simulated beat · hover for values",
                                   theme.legend()))
    loop_col, wave_col = st.columns([1, 1], gap="large")
    with loop_col.container(border=True):
        plot(st, charts.pv_loop(out), "chart_pv")
    with wave_col.container(border=True):
        tab_ao, tab_lv, tab_vol, tab_flow = st.tabs(
            ["Arterial pressure", "LV pressure", "LV volume", "Blood flow"])
        plot(tab_ao, charts.waveform(out, "p_AR_SYS", "Systemic arterial pressure",
                                     "pressure (mmHg)", "mmHg"), "chart_ar")
        plot(tab_lv, charts.waveform(out, "p_LV", "Left ventricular pressure", "pressure (mmHg)",
                                     "mmHg"), "chart_lv")
        plot(tab_vol, charts.waveform(out, "V_LV", "Left ventricular volume", "volume (mL)",
                                      "mL"), "chart_vol")
        plot(tab_flow, charts.blood_flow(out), "chart_flow")

    rows = comparison_rows(out)
    left, right = st.columns([3, 2], gap="large")
    with left:
        theme.html_block(theme.section("Baseline vs modified"))
        theme.html_block(comparison_table(rows))
        df = pd.DataFrame([{"metric": label, **r} for label, _, r in rows]).set_index("metric")
        st.download_button("Download comparison (CSV)",
                           df[["baseline", "modified", "delta", "pct_change"]].round(4)
                           .to_csv().encode(), "cardiosim_comparison.csv", "text/csv",
                           icon=":material/download:")
    with right:
        theme.html_block(theme.section("What it means"))
        theme.html_block(theme.analysis_card(out["analysis"], display_source(out)))
        theme.html_block(theme.notice(
            "Lumped-parameter model with no reflexes or autoregulation: it shows the direct "
            "mechanical effect of a change, not the body's compensation. Not medical advice.",
            "muted", "shield"))
        with st.expander("Validation attempts"):
            st.dataframe(pd.DataFrame([{"attempt": i, "beats": h.get("num_beats"),
                                        "solver": solver_label(h.get("method"), h.get("dt")),
                                        "issues": "; ".join(h.get("issues") or []) or "none"}
                                       for i, h in enumerate(out.get("history") or [], 1)]),
                         hide_index=True, width="stretch")


def display_source(out: dict) -> str:
    src = str(out.get("analysis_source") or "none")
    return "Claude" if src == "claude" else src


def history_page() -> None:
    runs = state["runs"]
    theme.html_block(theme.hero(
        "Run History", "Compare <em>every scenario</em> you ran",
        "Each validated comparison in this browser session is kept here (up to 10), so you can "
        "compare their pressure-volume loops and headline numbers side by side.",
        theme.badges(theme.badge(f"{len(runs)} run{'s' if len(runs) != 1 else ''}", dot=True))))
    if not runs:
        theme.html_block(theme.empty_state(
            "No runs yet", "Run a scenario in the Scenario Lab and it appears here."))
        st.button("Open the Scenario Lab", type="primary", on_click=go, args=("lab",))
        return
    with st.container(border=True):
        plot(st, charts.history_pv(runs), "chart_history")
    first = runs[0]["out"]

    def cell(out: dict, key: str, fmt: str, side: str) -> str:
        row = metric_row(out, key)
        return f"{row[side]:{fmt}}" if row else "—"

    rows = [["—", "<b>Baseline</b>", *(cell(first, k, f, "baseline") for k, f in HISTORY_COLS),
             "—"]]
    for i, r in enumerate(runs, 1):
        rows.append([f"#{i}", theme.e(r["query"]),
                     *(cell(r["out"], k, f, "modified") for k, f in HISTORY_COLS),
                     str(len(r["out"].get("history") or []))])
    theme.html_block(theme.section("All runs"))
    theme.html_block(theme.table(["#", "Scenario", "MAP (mmHg)", "PP (mmHg)", "SV (mL)", "EF (%)",
                                  "CO (L/min)", "HR (bpm)", "Attempts"], rows,
                                 numeric={2, 3, 4, 5, 6, 7, 8}))
    st.button("Clear history", icon=":material/delete:", on_click=clear_history)


def sweep_form() -> None:
    with st.container(key="cs_sweep_form"):
        theme.html_block('<div class="cs-eyebrow" style="margin-bottom:.45rem">'
                         'Sweep one parameter</div>')
        c1, c2 = st.columns([3, 2])
        param = c1.selectbox(
            "Parameter", PARAM_NAMES, key="sw_param",
            format_func=lambda n: f"{PARAMETERS[n].group.title()} · {PARAMETERS[n].label}")
        spec = PARAMETERS[param]
        start, stop = c2.slider(
            "Factor range (× baseline)", spec.lo, spec.hi,
            (max(spec.lo, 0.5), min(spec.hi, 1.5)), step=0.05, format="×%.2f",
            key=f"sw_range_{param}")  # one key per parameter so the bounds always fit
        c3, c4, c5 = st.columns([2, 1, 2], vertical_alignment="bottom")
        steps = c3.slider("Steps", SWEEP_STEPS[0], SWEEP_STEPS[1], 5, key="sw_steps")
        fix_hr = c4.toggle("Fix heart rate", key="sw_fix_hr")
        bpm = c5.slider("Heart rate (bpm)", int(HR_LIMITS_BPM[0]), int(HR_LIMITS_BPM[1]),
                        round(BASELINE_HR_HZ * 60), disabled=not fix_hr, key="sw_hr")
        n_runs = steps + 1
        b1, b2 = st.columns([4, 1], vertical_alignment="center")
        b1.markdown(theme.hint(
            f"{n_runs} validated simulations (baseline + {steps} factors), "
            f"{time_hint(n_runs)} on CPU; runs that need retries or the implicit solver take "
            "longer.") if stop > start else theme.hint("Pick a range wider than zero."),
            unsafe_allow_html=True)
        run = b2.button("Run sweep", type="primary", icon=":material/play_arrow:",
                        disabled=stop <= start, width="stretch", key="sw_run")
    if run:
        factors = [round(start + (stop - start) * i / (steps - 1), 4) for i in range(steps)]
        hr_hz = bpm / 60 if fix_hr else None
        state.pop("error", None)
        with st.spinner(f"Running {n_runs} simulations · {time_hint(n_runs)}…"):
            try:
                result = sweeps.run_sweep(param, factors, hr_hz)
            except Exception as exc:  # noqa: BLE001
                state["error"] = f"The sweep raised {type(exc).__name__}: {exc}"
                return
        state["sweep_out"] = {
            "query": None, "kind": "sweep", "issues": [], "history": [], "analysis": "",
            "analysis_source": "none", "sweep": result,
            "plan": {"kind": "sweep", "changes": {}, "heart_rate_hz": hr_hz,
                     "sweep": {"parameter": param, "factors": factors}, "rationale": "",
                     "source": "form", "notes": []}}
        state["sens_redirect"] = False


def sweep_ask() -> None:
    with st.container(key="cs_sweep_ask"):
        theme.html_block('<div class="cs-eyebrow" style="margin-bottom:.45rem">'
                         'Or ask in plain language</div>')
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        q = c1.text_input("Sweep request", key="sweep_query", max_chars=MAX_QUERY_CHARS,
                          placeholder="e.g. Sweep LV contractility from 0.5 to 1.5")
        run = c2.button("Ask CardioSim", type="primary", icon=":material/auto_awesome:",
                        disabled=workflow is None or not (q or "").strip(), width="stretch",
                        key="sw_ask")
    if run:
        with st.spinner("Planning and running the sweep · usually 10–30 s…"):
            res = run_query(q)
        state["sens_redirect"] = bool(res) and res.get("kind") != "sweep"


def sensitivity_page() -> None:
    theme.html_block(theme.hero(
        "Sensitivity", "Which parameter <em>matters most?</em>",
        "Sweep one model parameter across a range of factors. Each factor is a full, validated "
        "closed-loop simulation; the response curves show every metric's change from baseline "
        "and the elasticities rank how strongly each one depends on the parameter.",
        theme.badges(theme.badge(f"{len(PARAMETERS)} parameters", dot=True),
                     theme.badge(f"{SWEEP_STEPS[0]}–{SWEEP_STEPS[1]} steps"),
                     theme.badge(ai_label()))))
    sweep_form()
    sweep_ask()
    error_notice()
    if state.get("sens_redirect") and state.get("out"):
        theme.html_block(theme.notice(
            "That request describes a single baseline-versus-modified comparison, so it ran as a "
            "scenario. Its results are in the Scenario Lab.", "muted", "sliders",
            "Comparison ready."))
        st.button("View in the Scenario Lab", icon=":material/arrow_forward:", on_click=go,
                  args=("lab",), key="sw_to_lab")
    out = state.get("sweep_out")
    if not out:
        theme.html_block(theme.empty_state(
            "No sweep yet", "Pick a parameter and a range above. Results appear here: a table of "
            "every run, response curves and a sensitivity ranking."))
        return
    sweep_view(out)


def sweep_table(sw: dict) -> str:
    base = sw.get("baseline") or {}
    rows = [["<b>Baseline ×1</b>", *(f"{base[k]:{f}}" if k in base else "—"
                                     for k, _, f in SWEEP_COLS), "—", "—"]]
    for r in sw["runs"]:
        m = r.get("metrics")
        if m:
            vals = [f"{m[k]:{f}}" if k in m else "—" for k, _, f in SWEEP_COLS]
            solver = theme.e(solver_label(r.get("method"), r.get("dt")))
        else:
            vals = ["—"] * len(SWEEP_COLS)
            why = "; ".join(r.get("issues") or ["no result"])
            solver = (f'<span class="cs-fail" title="{theme.e(why)}">failed: '
                      f'{theme.e(why[:70])}</span>')
        rows.append([f"×{r['factor']:.2f}", *vals, str(r.get("attempts", "—")), solver])
    return theme.table(["Factor", *(h for _, h, _ in SWEEP_COLS), "Attempts", "Solver"], rows,
                       numeric={1, 2, 3, 4, 5, 6, 7})


def sweep_view(out: dict) -> None:
    sw = out["sweep"]
    sub = f"Request: “{out['query']}”" if out.get("query") else "From the sweep form"
    theme.html_block(theme.section("Pipeline", sub))
    plan_view(out["plan"])
    sweep_pipeline(out)
    if out.get("issues"):
        theme.html_block(theme.notice("; ".join(out["issues"])[:400], "warn", "shield",
                                      "Workflow issues."))
    theme.html_block(theme.section(f"Sweep of {charts.param_label(sw['parameter'])}",
                                   "Metrics of every run; failed runs are shown as gaps"))
    theme.html_block(sweep_table(sw))
    df = pd.DataFrame([{"factor": r["factor"], **(r.get("metrics") or {}),
                        "attempts": r.get("attempts"), "method": r.get("method"),
                        "dt": r.get("dt"), "issues": "; ".join(r.get("issues") or [])}
                       for r in sw["runs"]])
    st.download_button("Download sweep (CSV)", df.to_csv(index=False).encode(),
                       "cardiosim_sweep.csv", "text/csv", icon=":material/download:",
                       key="sw_csv")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1.container(border=True):
        plot(st, charts.sweep_response(sw), "chart_sweep")
    with c2.container(border=True):
        tornado = charts.sweep_tornado(sw)
        if tornado is None:
            theme.html_block(theme.notice(
                "No elasticities were computed for this sweep (they need valid runs on both "
                "sides of ×1).", "muted", "sliders", "Sensitivity ranking unavailable."))
        else:
            plot(st, tornado, "chart_tornado")
            theme.html_block(theme.hint(
                "Elasticity: the % change in a metric for a 1% change in the parameter, around "
                "baseline. Rose bars rise with the parameter, teal bars fall."))
    if out.get("analysis"):
        theme.html_block(theme.section("What it means"))
        theme.html_block(theme.analysis_card(out["analysis"], display_source(out)))


def method_page() -> None:
    theme.html_block(theme.hero(
        "How it works", "The model computes, <em>the LLM only translates</em>",
        "Every number on screen comes from the simulation. Claude turns your request into a "
        "validated plan and phrases the summary; its summary is shown only if each number in it "
        "matches a simulated value. Without an API key a deterministic parser does the planning.",
        theme.badges(theme.badge("LangGraph workflow"), theme.badge("Physics-aware checks"),
                     theme.badge("Adaptive retries"), theme.badge("Grounded summaries"))))
    theme.html_block(theme.cards(
        theme.info_card(1, "Planner", "Claude reads the request through tool calling: one tool for "
                        "a baseline-versus-modified comparison, one for a parameter sweep, both "
                        "with strict, validated arguments. Without a key, or if the call fails, a "
                        "deterministic parser produces the same plan. Unknown parameters are "
                        "dropped and values are clamped to supported ranges, each adjustment "
                        "shown as a note.", "violet"),
        theme.info_card(2, "Simulator", f"The Regazzoni 2020 closed-loop model (four chambers, "
                        f"four valves, systemic and pulmonary circulation). {len(PARAMETERS)} "
                        "parameters can change, in three groups: resistances, arterial "
                        "compliances and ventricular contractility, plus heart rate. Contraction "
                        "timings scale with heart rate.", "rose"),
        theme.info_card(3, "Validator", "Physics-aware checks on every run: plausible adult "
                        "ranges, periodic steady state, conservation of total blood volume in the "
                        "closed loop, and flow balance across the heart valves. A failed run is "
                        "retried adaptively with more beats and a smaller step, and can switch to "
                        "SciPy's implicit (BDF) solver for stiff cases.", "teal"),
        theme.info_card(4, "Analyst", "Builds the comparison or sweep table and a template "
                        "summary. A Claude summary replaces it only when every number in it "
                        "matches the simulation; otherwise the template is shown and the reason "
                        "is recorded.", "violet"),
    ))
    theme.html_block(theme.section("What you can change"))
    rows = [[theme.e(spec.group.title()), theme.e(spec.label), f"<code>{theme.e(spec.symbol)}"
             "</code>", f"×{spec.lo:g} to ×{spec.hi:g}"]
            for spec in (PARAMETERS[n] for n in PARAM_NAMES)]
    rows.append(["Rhythm", "Heart rate", "<code>HR</code>",
                 f"{HR_LIMITS_BPM[0]:.0f} to {HR_LIMITS_BPM[1]:.0f} bpm"])
    theme.html_block(theme.table(["Group", "Parameter", "Symbol", "Allowed range"], rows,
                                 numeric={3}))
    theme.html_block(theme.section("Validation checks"))
    theme.html_block(theme.table(["Check", "What it means"], [
        ["Finite and plausible", "Each metric is finite and inside a plausible adult range"],
        ["Consistent", "Diastolic below systolic; end-systolic below end-diastolic volume"],
        ["Steady state", "The final beats repeat: arterial pressure has settled from beat to "
         "beat"],
        ["Blood-volume conservation", "Total blood volume in the closed loop stays constant over "
         "the run; drift signals a numerical problem"],
        ["Flow balance", "Mean flow through the aortic and mitral valves agrees with cardiac "
         "output over the final beat"],
        ["Adaptive retries", "On failure: more beats and a smaller time step, then SciPy's "
         "implicit solver; the solver actually used is shown in each pipeline"],
    ]))
    theme.html_block(theme.section("Sensitivity analysis"))
    theme.html_block(theme.notice(
        "A sweep runs one parameter over 3 to 9 factors. Each metric's elasticity, the relative "
        "change in the metric per relative change in the parameter around baseline, ranks which "
        "outputs the parameter controls most.", "muted", "sliders"))
    theme.html_block(theme.section("Baseline model"))
    theme.html_block(theme.notice(
        f"Generic adult at {BASELINE_HR_HZ * 60:.0f} bpm with the published Regazzoni 2020 "
        "parameters. There are no reflexes or autoregulation, so results show the direct "
        "mechanical effect of a change. Research and teaching tool, not medical advice.",
        "muted", "heart"))
    theme.html_block('<div style="color:#64748B;font-size:.85rem;margin-top:.6rem">Engine: '
                     '<a href="https://github.com/ComputationalPhysiology/circulation">'
                     'ComputationalPhysiology/circulation</a> (MIT) · Model: Regazzoni et al., '
                     '<a href="https://arxiv.org/abs/2011.15040">arXiv:2011.15040</a></div>')


{"lab": lab_page, "history": history_page, "sensitivity": sensitivity_page,
 "method": method_page}[state["page"]]()
