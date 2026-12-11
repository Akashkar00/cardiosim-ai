"""Drives the Streamlit dashboard headlessly with streamlit.testing (no browser, no API calls).

Most tests replace `cardiosim.workflow` and `cardiosim.llm` with small fakes that return dicts in
the documented contract shape, built from real `run_simulation` output, so the UI is tested
independently of the planner/LLM work stream. `test_INTEGRATION_real_workflow_compare` (bottom)
uses the real workflow on purpose and fails until that work stream lands.
"""
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

import cardiosim  # noqa: E402
from cardiosim.simulation import run_simulation  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
XSS = '<b>raise</b> heart rate <img src=x onerror="alert(1)">'


# ------------------------------------------------------------------------------- fixtures
def _comparison(base: dict, mod: dict) -> dict:
    return {k: {"baseline": b, "modified": mod[k], "delta": mod[k] - b,
                "pct_change": 100 * (mod[k] - b) / b if b else float("nan")}
            for k, b in base.items()}


@pytest.fixture(scope="module")
def sims():
    """One real baseline and one real modified run (LV contractility x0.6), shared by tests."""
    return run_simulation(), run_simulation({"lv_contractility": 0.6})


def compare_out(query: str, sims) -> dict:
    base, mod = sims
    return {
        "query": query, "kind": "compare",
        "plan": {"kind": "compare", "changes": {"lv_contractility": 0.6}, "heart_rate_hz": None,
                 "sweep": None, "rationale": f"interpreted: {query}", "source": "regex",
                 "notes": [f"note about {query}"]},
        "issues": [],
        "history": [
            {"attempt": 1, "issues": ["modified: not at periodic steady state"],
             "num_beats": 10, "dt": 1e-3, "method": "forward_euler"},
            {"attempt": 2, "issues": [], "num_beats": 20, "dt": 1e-3, "method": "BDF"}],
        "baseline": base, "modified": mod, "comparison": _comparison(base["metrics"],
                                                                      mod["metrics"]),
        "analysis": "Stroke volume fell with lower contractility.",
        "analysis_source": "template",
    }


def sweep_out(query: str, sims) -> dict:
    """A 3-factor sweep: a weaker heart, baseline, and one failed run (shown as a gap)."""
    base, mod = sims
    return {
        "query": query, "kind": "sweep",
        "plan": {"kind": "sweep", "changes": {}, "heart_rate_hz": None,
                 "sweep": {"parameter": "lv_contractility", "factors": [0.6, 1.0, 1.4]},
                 "rationale": "sweep requested", "source": "claude",
                 "notes": ["sweep steps 12 clamped to 9"]},
        "issues": [], "history": [],
        "sweep": {
            "parameter": "lv_contractility", "factors": [0.6, 1.0, 1.4],
            "baseline": base["metrics"],
            "runs": [
                {"factor": 0.6, "metrics": mod["metrics"], "issues": [], "attempts": 1,
                 "method": "forward_euler", "dt": 1e-3},
                {"factor": 1.0, "metrics": base["metrics"], "issues": [], "attempts": 3,
                 "method": "BDF", "dt": 1e-3},
                {"factor": 1.4, "metrics": None, "issues": ["blood volume drifted <x>"],
                 "attempts": 3, "method": "BDF", "dt": 1e-3}],
            "sensitivity": {"stroke_volume_mL": 0.42, "mean_arterial_bp_mmHg": 0.21,
                            "ejection_fraction_pct": 0.55, "stroke_work_J": 0.8,
                            "pulse_pressure_mmHg": -0.05, "cardiac_output_L_min": 0.42}},
        "analysis": "Contractility mostly drives stroke work.", "analysis_source": "claude",
    }


@pytest.fixture
def fake_backend(monkeypatch, sims):
    """Replace workflow and llm with contract-shaped fakes; records every query."""
    calls: list[str] = []

    def run_workflow(query: str) -> dict:
        calls.append(query)
        return sweep_out(query, sims) if "sweep" in query.lower() else compare_out(query, sims)

    wf = types.ModuleType("cardiosim.workflow")
    wf.run_workflow, wf.MAX_QUERY_CHARS = run_workflow, 500
    llm = types.ModuleType("cardiosim.llm")
    llm.status = lambda: {"enabled": False, "model": "claude-test", "provider": "Anthropic"}
    for name, mod in (("workflow", wf), ("llm", llm)):
        monkeypatch.setitem(sys.modules, f"cardiosim.{name}", mod)
        monkeypatch.setattr(cardiosim, name, mod, raising=False)
    return calls


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)


# ------------------------------------------------------------------------------- helpers
def html(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def button(at, label):
    return next(b for b in at.button if b.label == label)


def plotly_specs(at) -> list[str]:
    return [el.proto.spec for el in at.get("plotly_chart")]


def app(timeout: int = 60) -> AppTest:
    return AppTest.from_file(APP, default_timeout=timeout).run()


# ------------------------------------------------------------------------------- tests
def test_every_page_renders(fake_backend):
    at = app()
    assert not at.exception
    page = html(at)
    assert "Pick a scenario to begin" in page and "Claude planner off" in page
    assert [b.label for b in at.button if b.key and b.key.startswith("cs_nav_")] == [
        "Scenario Lab", "Run History", "Sensitivity", "How it works"]
    button(at, "Run History").click().run()
    assert not at.exception and "No runs yet" in html(at)
    button(at, "Sensitivity").click().run()
    assert not at.exception and "No sweep yet" in html(at)
    button(at, "How it works").click().run()
    page = html(at)
    assert not at.exception and "Validation checks" in page
    assert "Blood-volume conservation" in page and "LV contractility" in page


def test_pages_render_when_workflow_cannot_be_imported(monkeypatch):
    monkeypatch.setitem(sys.modules, "cardiosim.workflow", None)  # import raises ImportError
    monkeypatch.delattr(cardiosim, "workflow", raising=False)
    at = app()
    assert not at.exception and "Workflow offline." in html(at)
    assert button(at, "Run simulation").disabled
    for page in ("Run History", "Sensitivity", "How it works"):
        button(at, page).click().run()
        assert not at.exception


def test_compare_example_end_to_end(fake_backend):
    at = app(120)
    button(at, "Heart failure").click().run()
    assert at.text_input(key="query").value == "Reduce LV contractility by 40%"
    button(at, "Run simulation").click().run()
    assert not at.exception
    assert fake_backend == ["Reduce LV contractility by 40%"]
    page = html(at)
    assert "LV contractility (active elastance) ×0.60" in page
    assert "Regex parser" in page and "Passed after 1 retry" in page
    assert "SciPy BDF" in page and "note about Reduce LV contractility" in page
    assert "Pulse pressure" in page and "Stroke work" in page and "cs-kpis-4" in page
    assert "Source: template" in page
    assert [t.label for t in at.tabs] == ["Arterial pressure", "LV pressure", "LV volume",
                                         "Blood flow"]
    specs = plotly_specs(at)
    assert len(specs) == 5 and any("Mitral valve" in s for s in specs)
    assert len(at.session_state["runs"]) == 1

    button(at, "Run History").click().run()
    assert not at.exception and "Reduce LV contractility by 40%" in html(at)
    assert len(plotly_specs(at)) == 1


def test_sensitivity_form_runs_three_step_sweep(fake_backend):
    at = app(180)
    button(at, "Sensitivity").click().run()
    at.selectbox(key="sw_param").set_value("lv_contractility").run()
    at.slider(key="sw_steps").set_value(3).run()
    assert at.slider(key="sw_range_lv_contractility").value == (0.5, 1.5)
    assert "4 validated simulations" in html(at)
    button(at, "Run sweep").click().run()
    assert not at.exception, at.exception
    page = html(at)
    for text in ("Baseline ×1", "×0.50", "×1.00", "×1.50", "forward Euler", "Sweep form",
                 "LV contractility (active elastance) ×0.50 to ×1.50, 3 steps"):
        assert text in page, text
    assert at.session_state["sweep_out"]["sweep"]["factors"] == [0.5, 1.0, 1.5]
    assert len(plotly_specs(at)) >= 1
    assert fake_backend == []  # the form calls sweep.run_sweep directly


def test_sensitivity_free_text_uses_workflow(fake_backend):
    at = app(120)
    button(at, "Sensitivity").click().run()
    at.text_input(key="sweep_query").input("Sweep LV contractility from 0.6 to 1.4").run()
    button(at, "Ask CardioSim").click().run()
    assert not at.exception
    page = html(at)
    assert "Claude" in page and "sweep steps 12 clamped to 9" in page
    assert "2/3 runs passed" in page and "failed: blood volume drifted &lt;x&gt;" in page
    assert "Source: Claude" in page and "Contractility mostly drives stroke work." in page
    specs = plotly_specs(at)
    assert len(specs) == 2 and any("Failed run" in s for s in specs)


def test_lab_sweep_query_points_to_sensitivity(fake_backend):
    at = app(120)
    at.text_input(key="query").input("sweep systemic arterial resistance").run()
    button(at, "Run simulation").click().run()
    assert not at.exception and "Sweep ready." in html(at)
    button(at, "View sweep on the Sensitivity page").click().run()
    assert not at.exception and "2/3 runs passed" in html(at)


def test_user_text_is_escaped(fake_backend):
    at = app(120)
    at.text_input(key="query").input(XSS).run()
    button(at, "Run simulation").click().run()
    assert not at.exception
    page = html(at)
    assert "&lt;b&gt;raise&lt;/b&gt;" in page and "&lt;img src=x" in page
    assert "<b>raise</b>" not in page and "<img src=x" not in page
    button(at, "Run History").click().run()
    page = html(at)
    assert "&lt;img src=x" in page and "<img src=x" not in page
    assert all("<img src=x" not in s for s in plotly_specs(at))


# ------------------------------------------------------------------------------- integration
def test_INTEGRATION_real_workflow_compare():  # noqa: N802 - name is a flag for the integrator
    """INTEGRATION: uses the real cardiosim.workflow / cardiosim.llm (no API key -> regex planner).

    Expected to FAIL while workflow.py / llm.py are being rewritten; it must pass once that work
    stream is merged.
    """
    at = app(180)
    assert "Workflow offline." not in html(at), "cardiosim.workflow failed to import"
    button(at, "Heart failure").click().run()
    button(at, "Run simulation").click().run()
    assert not at.exception, at.exception
    page = html(at)
    assert "Something went wrong." not in page, page[page.find("Something went wrong."):][:400]
    assert "LV contractility (active elastance) ×0.60" in page
    assert "Regex parser" in page
    assert "Blood flow" in [t.label for t in at.tabs]
