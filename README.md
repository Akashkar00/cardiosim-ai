# CardioSim AI

**Agentic cardiovascular scientific simulation: ask "what happens if the arteries stiffen?" or "sweep LV contractility from 0.5 to 1.5", and a LangGraph team of agents plans the experiment with Claude, runs a closed-loop 0D model of the heart and circulation, validates the physics and explains the result.**

![CI](https://github.com/Akashkar00/cardiosim-ai/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/agents-LangGraph-1C3C3C)
![Claude](https://img.shields.io/badge/LLM-Claude%20tool%20calling%20(optional)-D97757)
![SciPy](https://img.shields.io/badge/solvers-Euler%20%2B%20SciPy%20BDF-8CAAE6?logo=scipy&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly-E11D48?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

CardioSim AI turns a plain-language request into a typed experiment plan: either a baseline-versus-modified comparison or a parameter sweep. It runs the Regazzoni 2020 lumped-parameter (0D) model of the four-chamber heart and the systemic and pulmonary circulation. A validation agent checks each run for numerical and physical soundness, and retries a failed run with a finer step, a longer run or SciPy's implicit BDF solver. An analyst then reports the haemodynamic change or the sensitivity of each metric. It runs on a laptop CPU, with no GPU, database or cloud service.

The design rule: **the model computes, the LLM only translates.** Claude, which is optional, picks one of two strict tools and fills in their Pydantic-validated arguments. It also phrases the summary. Every number comes from the simulation, and a Claude summary is shown only if every number in it matches the data it was given.

> Research and teaching tool. Results come from a lumped-parameter model, not patient data, and are not medical advice.

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Validation and adaptive retries](#validation-and-adaptive-retries)
- [Example results](#example-results)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Python API](#python-api)
- [Docker and Cloud Run](#docker-and-cloud-run)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Modelling notes and limitations](#modelling-notes-and-limitations)
- [License and credits](#license-and-credits)

## What it does

| Capability | Details |
|---|---|
| **LLM experiment planning** | Claude (`claude-opus-5-5` by default) gets two strict tools, `compare_scenario` and `sweep_parameter`. Their JSON schemas are generated from Pydantic models. The tool input is validated, then turned into a `ScenarioPlan` that drops unknown parameters and clamps every value. A refusal, an invalid input, no tool call or an API error falls back to a deterministic regex planner, and the output says which path was used. |
| **Modifiable physiology** | 8 parameters in three groups. **Vascular resistance:** systemic or pulmonary, arterial or venous (×0.2 to ×4). **Arterial compliance:** systemic or pulmonary (×0.25 to ×4). **Cardiac contractility:** LV or RV active elastance (×0.3 to ×2). Heart rate can also be set (48 to 180 bpm). |
| **Closed-loop 0D simulation** | Regazzoni 2020: four chambers with time-varying elastance, four valves, and systemic and pulmonary RLC circulation. Solved with forward Euler, or a SciPy `solve_ivp` method (BDF, LSODA, RK45), for at least 8 s of simulated time. |
| **Physics-aware validation** | Plausible ranges, consistency, periodic steady state, blood-volume conservation, flow balance across the left heart and valve behaviour. See [below](#validation-and-adaptive-retries). |
| **Adaptive retries** | A failed run moves up a solver ladder: Euler 1 ms, then twice the beats, then Euler 0.5 ms with four times the beats, then SciPy BDF. Retrying stops early when only the plausible-range bounds fail, since a finer solver cannot change a physiologically extreme answer. |
| **Parameter sweeps** | 3 to 9 factors per sweep, run in parallel worker processes and each validated with the retry ladder. Normalised sensitivities (elasticity `d ln(metric) / d ln(factor)` at baseline) are computed by central difference. |
| **Metrics** | Systolic, diastolic, mean and pulse pressure, peak LV pressure, EDV, ESV, stroke volume, ejection fraction, cardiac output, heart rate, peak aortic flow and stroke work (the area of the PV loop), all from the final beat. |
| **Dashboard** | Streamlit and Plotly, four pages. **Scenario Lab:** pipeline tracker, metric cards, PV loop, arterial pressure, LV pressure and volume, and aortic and mitral **blood flow**, plus a comparison table and a grounded analysis. **Run History:** PV overlay of every run. **Sensitivity:** sweep form or plain-language request, sweep table, response curves and an elasticity ranking. **How it works:** the agents, parameters and checks. |

## Architecture

### Multi-agent workflow

```mermaid
flowchart LR
    U(["Request in plain language"]) --> P["Planner agent<br/>Claude strict tool call<br/>or regex fallback"]
    P --> PLAN["ScenarioPlan (Pydantic)<br/>known parameters, clamped"]
    PLAN -->|"compare"| SIM["Simulation agent<br/>baseline + modified<br/>on the current solver rung"]
    SIM --> VAL{"Validation agent<br/>ranges, steady state,<br/>physics"}
    VAL -->|"issues, rungs left:<br/>finer dt, more beats, BDF"| SIM
    VAL -->|"passed, range-only, or<br/>ladder exhausted"| AN["Analyst agent"]
    PLAN -->|"sweep"| SW["Sweep agent<br/>parallel validated runs<br/>+ elasticities"]
    SW --> AN
    AN --> G{"Every number in<br/>Claude's summary<br/>matches the data?"}
    G -->|"yes"| C["Claude summary"]
    G -->|"no, or Claude off"| T["Template summary<br/>with the reason"]
    C --> D["Streamlit + Plotly dashboard"]
    T --> D
```

The workflow is a LangGraph `StateGraph` (`src/cardiosim/workflow.py`). The route chosen after the planner depends on the plan type. The retry is a conditional edge from the validation agent back to the simulation agent, and it carries the next rung of `RETRY_LADDER`.

### The Claude request

The planner sends one non-streaming `beta.messages.create` call with these settings:
- `model`: `claude-opus-5-5`;
- `output_config={"effort": "low"}`;
- two `strict` tools;
- `tool_choice={"type": "auto", "disable_parallel_tool_use": True}`, because Opus 5.5 rejects forced tool choice;
- a cached system prompt that treats the user text as data;
- the server-side refusal fallback (`fallbacks="default"`).

The client uses a 45 s timeout and one SDK retry. It checks `stop_reason` before reading content, validates the tool input with Pydantic, and catches errors most-specific-first. Any failure falls back to the regex planner, and the reason is recorded in the plan.

### Inside one simulation

```mermaid
flowchart TD
    DEF["Regazzoni 2020 defaults<br/>75 bpm"] --> CH["Apply factors: resistances,<br/>compliances, chamber EA"]
    CH --> HR{"Heart rate changed?"}
    HR -- yes --> TIM["Scale chamber activation<br/>times with the cycle length"]
    HR -- no --> DT
    TIM --> DT["Time step that divides the<br/>cycle exactly"]
    DT --> SOLVE["Solve the closed-loop ODEs<br/>forward Euler or SciPy BDF"]
    SOLVE --> LAST["Final beat: pressures,<br/>volumes, valve flows"]
    SOLVE --> PHY["Whole run: total blood volume,<br/>previous beat's mean pressure"]
    LAST --> MET["Metrics"]
    PHY --> CHK["Physics data for the validator"]
```

## Validation and adaptive retries

Every threshold was set from a benchmark of 1,260 runs: 51 hard scenarios (each parameter at its limit, at 48, 75 and 180 bpm) × 5 solver settings × 5 run lengths. Each run was compared with a forward-Euler 0.25 ms, 80 s reference.

| Check | Rule | Measured |
|---|---|---|
| Plausible ranges | Every metric finite and inside an adult range, e.g. systolic 40 to 300 mmHg, EF 5 to 90% | n/a |
| Consistency | Systolic above diastolic, ESV below EDV, waveforms present and finite | n/a |
| Periodic steady state | Final beat's arterial pressure closes within 5 mmHg; MAP of the last two beats within 0.5 mmHg; LV volume loop closes within 0.2% of stroke volume | catches runs that have not settled (10 beats of venous R ×4 overstate CO by 22%) |
| Blood-volume conservation | Total stressed volume (chambers + C·p) drifts < 1 mL | ≤ 5e-11 mL |
| Flow balance | Mean aortic-valve flow within 3% of SV × HR; mitral within 4% of aortic | Euler ≤ 0.2% / 0.54%, BDF ≤ 1.9% / 2.5% |
| Valve behaviour | Systolic not above peak LV pressure (+1 mmHg); no backflow through the closed aortic valve (< 1 mL/s); no negative LV volume | backflow ≤ 0.003 mL/s |

**Retry ladder.** The "passes" column counts the 51 benchmark scenarios that first pass on that rung.

| Rung | Solver | Passes | Max error vs reference |
|---|---|---|---|
| 1 | Euler 1 ms, ×1 beats | 29 | 1.7% |
| 2 | Euler 1 ms, ×2 beats | 18 | 0.8% |
| 3 | Euler 0.5 ms, ×4 beats | 3 | 0.2% |
| 4 | SciPy BDF 2 ms, ×4 beats | 0 (last resort) | n/a |

Every result the ladder accepts is within 1.8% of the reference. SciPy BDF is A-stable, but it comes last because this engine restarts `solve_ivp` at every output step. That makes it about 3× slower than Euler 0.5 ms for the same simulated time, and less accurate.

## Example results

Default model at 75 bpm. These rows were produced by the workflow with the deterministic planner; every number is model output.

| Scenario | MAP (mmHg) | Pulse pressure (mmHg) | Stroke volume (mL) | EF (%) | CO (L/min) | Attempts |
|---|---|---|---|---|---|---|
| Increase systemic vascular resistance by 50% | 99.9 → 123.0 | 39.0 → 37.1 | 69.9 → 65.1 | 51.0 → 47.5 | 5.24 → 4.88 | 1 |
| Reduce systemic arterial compliance by 50% | 99.9 → 98.5 | 39.0 → 71.4 | 69.9 → 68.8 | 51.0 → 49.7 | 5.24 → 5.16 | 1 |
| Reduce LV contractility by 40% | 99.9 → 91.2 | 39.0 → 35.5 | 69.9 → 63.3 | 51.0 → 44.4 | 5.24 → 4.75 | 1 |
| Increase heart rate to 120 bpm | 99.9 → 101.6 | 39.0 → 26.0 | 69.9 → 44.9 | 51.0 → 40.4 | 5.24 → 5.38 | 1 |
| Double pulmonary arterial resistance | 99.9 → 93.5 | 39.0 → 36.1 | 69.9 → 64.7 | 51.0 → 49.7 | 5.24 → 4.85 | 1 |
| Increase systemic venous resistance 4× | 99.8 → 101.8 | 38.9 → 22.3 | 69.8 → 38.6 | 51.0 → 36.9 | 5.24 → 2.90 | 3 (Euler 0.5 ms) |

These directions match textbook mechanics:
- **Afterload:** a higher afterload raises pressure and lowers stroke volume.
- **Stiff arteries:** they nearly double pulse pressure at almost the same mean pressure.
- **Weaker contractility:** it shifts the PV loop right and lowers stroke volume, EF and stroke work.
- **Venous obstruction:** it starves preload.

The last scenario is unstable with forward Euler at 1 ms. The validation agent catches it, and the run settles on the third rung at the reference cardiac output (2.89 L/min).

**Sweep example:** "sweep LV contractility from 0.5 to 1.5" gives 5 validated runs, with elasticities at baseline of stroke work +0.35, EF +0.23, SV +0.16, CO +0.16 and MAP +0.15.

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Akashkar00/cardiosim-ai.git
cd cardiosim-ai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                   # or: uv pip install -r requirements-dev.txt
cp .env.example .env                                  # optional: add ANTHROPIC_API_KEY
PYTHONPATH=src streamlit run app.py
```

Open http://localhost:8501. Pick an example chip or type a scenario, then press **Run simulation**, or open **Sensitivity** to run a sweep. Without an API key the app still works fully. The top bar shows "Claude planner off", and the plan and analysis are labelled `Regex parser` and `template`.

## Configuration

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Enables the Claude planner and summary. Optional. |
| `ANTHROPIC_MODEL` | Overrides the model (default `claude-opus-5-5`). |
| `CARDIOSIM_LLM` | Set to `0` to turn Claude off even when a key is present. |

Keys go in a local `.env` file, which is git-ignored. Never commit keys or virtual environments.

## Python API

```python
from cardiosim.simulation import run_simulation
from cardiosim.sweep import run_sweep
from cardiosim.workflow import run_workflow

modified = run_simulation({"systemic_arterial_compliance": 0.5, "lv_contractility": 0.8},
                          heart_rate_hz=1.5)                 # stiffer arteries, weaker LV, 90 bpm
print(modified["metrics"]["pulse_pressure_mmHg"], modified["physics"])

sweep = run_sweep("systemic_arterial_resistance", [0.5, 0.75, 1.0, 1.25, 1.5])
print(sweep["sensitivity"])                                  # elasticity of each metric

out = run_workflow("Reduce LV contractility by 40%")         # the full multi-agent pipeline
print(out["plan"], out["history"], out["analysis"])
wave = out["modified"]["waveforms"]          # time, p_LV, V_LV, p_AR_SYS, p_LA, Q_AV, Q_MV, Q_AR_SYS
```

## Docker and Cloud Run

The image installs only the runtime requirements and the app, and runs as a non-root user on `$PORT` (8080):

```bash
docker build -t cardiosim-ai .
docker run -p 8080:8080 --env-file .env cardiosim-ai
```

`.gcloudignore` allowlists the same files, so the app can be deployed as a Cloud Run source deploy:

```bash
gcloud run deploy cardiosim-ai --source . --region asia-south1 --allow-unauthenticated \
  --cpu 2 --memory 2Gi --max-instances 1 --timeout 3600 --session-affinity
```

The session-affinity and timeout flags keep Streamlit's WebSocket session on one instance, and 2 CPUs let sweeps run in parallel. To use Claude there, store the key in Secret Manager and add `--set-secrets ANTHROPIC_API_KEY=<secret>:latest`.

## Testing

```bash
pytest          # 124 tests, no API calls; pytest config adds src/ to the path
ruff check .
```

| Area | What is tested |
|---|---|
| Engine | Regazzoni steady state, the Bestel activation and pressure models, initial conditions, Zenker and Windkessel models |
| Simulation | Physiological baseline; direction of every parameter group (afterload, compliance on pulse pressure, contractility on SV and stroke work); mean aortic flow ≈ CO; exact cycle time step; no files in the working directory |
| Validator | A real run passes; each range, steady-state and physics check flags a corrupted result |
| Sweeps | Contract shape, monotonic pulse pressure across a compliance sweep, sensitivity signs, later-rung recovery |
| Claude layer | Strict tool schemas; with a fake client: plan used, text instead of a tool call, refusal, invalid tool input, grounded summary accepted, invented number rejected |
| Workflow | Regex planner for all 8 parameters, heart rate and sweeps; clamping; end-to-end compare and sweep; retry recovery for venous R ×4 |
| Dashboard | Streamlit `AppTest`: every page renders; pages still render if the workflow can't be imported; an example runs end to end with the blood-flow tab; the sweep form; HTML escaping |

GitHub Actions runs lint and tests on Python 3.11, 3.12 and 3.13, and builds the Docker image.

## Project layout

```
app.py                    Streamlit dashboard (Scenario Lab, Run History, Sensitivity, How it works)
src/cardiosim/            application layer
  schemas.py              Pydantic tool inputs, parameter registry, ScenarioPlan
  simulation.py           parameter changes, engine call, final-beat metrics, physics data
  validator.py            range, steady-state and physics checks; RETRY_LADDER
  sweep.py                parallel validated sweeps and elasticities
  llm.py                  Claude tool-calling planner and grounded summary
  workflow.py             LangGraph agents: planner, simulation, validation, sweep, analyst
  ui/theme.py             design tokens, scoped CSS and escaped HTML helpers
  ui/charts.py            Plotly charts in the dashboard palette
.streamlit/config.toml    light theme matching ui/theme.py
src/circulation/          simulation engine (vendored from ComputationalPhysiology/circulation)
tests/                    pytest suite, including headless dashboard tests
Dockerfile                runtime image (Python 3.11 slim, non-root)
.github/workflows/ci.yml  lint, tests on 3.11 to 3.13, Docker build
```

## Modelling notes and limitations

- **Lumped-parameter model:** there is no spatial anatomy, and parameters are the published Regazzoni 2020 defaults for a generic adult. It is not fitted to any patient.
- **No reflexes:** there is no baroreflex or autonomic control, so a change shows its direct mechanical effect, not the body's compensation. Contractility changes only when you change it.
- **Heart rate:** chamber activation times scale in proportion to the cycle length. Real hearts shorten diastole more than systole, so very high rates are approximate.
- **Final beat only:** metrics describe the last beat after the run has settled. Transients are not reported.
- **Sensitivities are local:** an elasticity describes the slope around baseline. The sweep curves show the non-linear range.
- **Planner coverage:** the regex fallback understands one change per clause ("... and ..."). Complex phrasing needs Claude, and its output is still validated and clamped.
- **Extreme scenarios:** a run can fail every rung, e.g. systemic arterial R ×4 at 180 bpm, where diastolic pressure is 238 mmHg. The dashboard then shows the issues instead of results.

## License and credits

MIT, see [LICENSE](LICENSE). The simulation engine in `src/circulation/` comes from [ComputationalPhysiology/circulation](https://github.com/ComputationalPhysiology/circulation) by Henrik Finsberg (MIT). Model: F. Regazzoni, M. Salvador, P. C. Africa, M. Fedele, L. Dede', A. Quarteroni, "A cardiac electromechanics model coupled with a lumped parameters model for closed-loop blood circulation. Part I: model derivation", [arXiv:2011.15040](https://arxiv.org/abs/2011.15040) (2020).
