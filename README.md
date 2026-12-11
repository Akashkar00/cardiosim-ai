# CardioSim AI — Agentic Cardiovascular Simulation Platform

CardioSim AI is a lightweight platform for running closed-loop cardiovascular simulations and comparing
a baseline against modified physiology (for example, raised systemic vascular resistance).
It runs on a laptop (CPU only, no GPU, no Docker, no database).

## Status

| Component | State |
|-----------|-------|
| Simulation wrapper (`src/cardiosim/simulation.py`) | Working, tested |
| Numerical validator (`src/cardiosim/validator.py`) | Working, tested (8 tests passing together with the simulation tests) |
| LangGraph workflow with Groq planner (`src/cardiosim/workflow.py`) | Implemented, **not yet executed or verified** |
| Streamlit dashboard (`app.py`) | Implemented, **not yet executed or verified** |

## Architecture

```mermaid
flowchart LR
    U[Natural-language request] --> P[Planner<br/>Groq LLM or regex fallback]
    P -->|resistance_scale, heart rate| S[Simulator<br/>circulation Regazzoni2020 engine]
    S --> V{Validator<br/>finite, ranges, steady state}
    V -- issues, retries left --> S
    V -- pass or retries exhausted --> A[Analyst<br/>comparison + summary]
    A --> D[Streamlit dashboard<br/>PV loops, pressure, baseline vs modified]
```

Workflow: [`src/cardiosim/workflow.py`](src/cardiosim/workflow.py) (LangGraph). The LLM only extracts parameters and
phrases the summary; every number comes from the simulation. Without `GROQ_API_KEY` a deterministic regex planner
and template summary are used, and the dashboard labels which one ran.

## Features

- Baseline closed-loop simulation (Regazzoni 2020 model, forward Euler, 1 ms step, about 2 s for 10 beats on a laptop).
- Scale systemic/pulmonary arterial/venous resistance and heart rate.
- Metrics computed from the final simulated beat: systolic/diastolic/mean arterial pressure, peak LV pressure,
  EDV, ESV, stroke volume, ejection fraction, cardiac output.
- Waveforms for pressure–volume loops and arterial pressure.
- Natural-language scenarios, *not yet verified* ("increase systemic vascular resistance by 50%") via a LangGraph workflow with
  validation and bounded retry (more beats, smaller time step).
- Streamlit dashboard, *not yet verified*: PV loops, arterial pressure, baseline-vs-modified table, analysis text.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src        # or: pip install -e .
cp .env.example .env         # optional: add GROQ_API_KEY (free key at console.groq.com)
```

Dashboard (not yet verified): `PYTHONPATH=src streamlit run app.py`

## Usage

```python
from cardiosim.simulation import run_simulation

baseline = run_simulation()
modified = run_simulation({"systemic_arterial": 1.5})   # +50% systemic arterial resistance

for key in baseline["metrics"]:
    print(f"{key:26s} {baseline['metrics'][key]:8.1f} -> {modified['metrics'][key]:8.1f}")

wave = modified["waveforms"]          # time, V_LV, p_LV, p_AR_SYS arrays
```

## Tests

```bash
PYTHONPATH=src pytest
```

## Secrets

API keys go in a local `.env` file, which is git-ignored. Never commit keys or virtual environments.

## License

MIT, see [LICENSE](LICENSE). Simulation engine: [circulation](https://github.com/ComputationalPhysiology/circulation) (MIT).
