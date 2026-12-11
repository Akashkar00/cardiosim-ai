"""CardioSim AI dashboard. Run: PYTHONPATH=src streamlit run app.py"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cardiosim.workflow import run_workflow

st.set_page_config(page_title="CardioSim AI", layout="wide")
st.title("CardioSim AI — Agentic Cardiovascular Simulation")
st.caption("Natural language -> Planner (Groq) -> real closed-loop simulation -> Validator -> Analyst. "
           "Simulation engine: ComputationalPhysiology/circulation (MIT).")

query = st.text_input("Describe the scenario",
                      "Increase systemic vascular resistance by 50%")
if st.button("Run simulation", type="primary"):
    with st.spinner("Running planner, simulation (about 5-15 s), validator, analyst..."):
        st.session_state["out"] = run_workflow(query)

out = st.session_state.get("out")
if out:
    plan = out["plan"]
    st.subheader("Plan")
    st.json({"resistance_scale": plan["resistance_scale"], "heart_rate_hz": plan["heart_rate_hz"],
             "planner": plan["source"], "rationale": plan["rationale"]})
    attempts = len(out["history"])
    if out["issues"]:
        st.error("Validation failed after retries: " + "; ".join(out["issues"]))
    else:
        st.success(f"Validation passed ({attempts} attempt{'s' if attempts > 1 else ''}).")
        b, m = out["baseline"]["waveforms"], out["modified"]["waveforms"]
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots()
        ax.plot(b["V_LV"], b["p_LV"], label="baseline")
        ax.plot(m["V_LV"], m["p_LV"], label="modified")
        ax.set(xlabel="LV volume [mL]", ylabel="LV pressure [mmHg]", title="Pressure-volume loop")
        ax.legend()
        c1.pyplot(fig)
        fig, ax = plt.subplots()
        ax.plot(b["time"], b["p_AR_SYS"], label="baseline")
        ax.plot(m["time"], m["p_AR_SYS"], label="modified")
        ax.set(xlabel="time [s]", ylabel="arterial pressure [mmHg]", title="Systemic arterial pressure")
        ax.legend()
        c2.pyplot(fig)
        st.subheader("Baseline vs modified")
        df = pd.DataFrame(out["comparison"]).T[["baseline", "modified", "delta", "pct_change"]]
        st.dataframe(df.round(2))
        st.subheader(f"Analysis ({out['analysis_source']})")
        st.write(out["analysis"])
