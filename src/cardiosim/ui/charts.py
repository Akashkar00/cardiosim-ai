"""Interactive Plotly charts in the dashboard palette (baseline teal, modified rose).

Every function returns a `plotly.graph_objects.Figure`; render it with
`st.plotly_chart(fig, width="stretch", theme=None, config=charts.CONFIG)` so the styling here is
not overridden by Streamlit's chart theme. Hover templates carry units; there is no mode bar.
Plotly renders trace names and hover text as HTML, so user-derived text is escaped here.
"""
from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..schemas import PARAMETERS
from . import theme

CONFIG = {"displayModeBar": False, "displaylogo": False, "scrollZoom": False, "responsive": True}
SERIES = (("Baseline", "baseline", theme.TEAL), ("Modified", "modified", theme.ROSE))
GRID = "#EFEDF4"
AXIS_LINE = "#D4D0DE"
HISTORY_COLOURS = [theme.ROSE, theme.TEAL, theme.VIOLET, "#F59E0B", "#0EA5E9", "#DB2777",
                   "#65A30D", "#6366F1", "#EA580C", "#0F766E"]
# Sweep metrics: key, label, unit, hover format, colour, marker. The colour order passes a
# colour-vision-deficiency check for adjacent series; markers give a second, non-colour cue.
SWEEP_METRICS = (
    ("mean_arterial_bp_mmHg", "Mean arterial pressure", "mmHg", ".1f", "#7C3AED", "circle"),
    ("pulse_pressure_mmHg", "Pulse pressure", "mmHg", ".1f", theme.ROSE, "square"),
    ("stroke_volume_mL", "Stroke volume", "mL", ".1f", theme.TEAL, "diamond"),
    ("ejection_fraction_pct", "Ejection fraction", "%", ".1f", "#D97706", "triangle-up"),
    ("cardiac_output_L_min", "Cardiac output", "L/min", ".2f", "#2563EB", "triangle-down"),
    ("stroke_work_J", "Stroke work", "J", ".3f", "#65A30D", "pentagon"),
)
METRIC_LABELS = {k: label for k, label, *_ in SWEEP_METRICS}


def _axis(title: str) -> dict:
    return dict(title=dict(text=title, font=dict(size=12, color=theme.TEXT_2)), gridcolor=GRID,
                zeroline=False, linecolor=AXIS_LINE, ticks="outside", tickcolor=AXIS_LINE,
                ticklen=4, tickfont=dict(size=11, color=theme.TEXT_2), automargin=True)


def _layout(fig: go.Figure, title: str, height: int, *, legend: bool = False,
            hovermode: str = "closest") -> go.Figure:
    fig.update_layout(
        title=dict(text=f"<b>{theme.e(title)}</b>", x=0, xanchor="left", y=0.98, yanchor="top",
                   font=dict(size=14, color=theme.TEXT)),
        height=height, margin=dict(l=8, r=12, t=64 if legend else 44, b=8),
        font=dict(family=theme.SANS, size=12, color=theme.TEXT_2),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode=hovermode, showlegend=legend, dragmode=False,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=theme.BORDER,
                        font=dict(family=theme.SANS, size=12, color=theme.TEXT)),
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom",
                    font=dict(size=12, color=theme.TEXT_2), bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def _wave(out: dict, key: str, column: str) -> np.ndarray:
    return np.asarray(out[key]["waveforms"][column], dtype=float)


def _closed(a: np.ndarray) -> np.ndarray:
    """Append the first sample so a loop is drawn closed."""
    return np.append(a, a[:1]) if len(a) else a


def param_label(name: str) -> str:
    spec = PARAMETERS.get(name)
    return spec.label if spec else str(name).replace("_", " ")


# ----------------------------------------------------------------------------- compare charts
def pv_loop(out: dict) -> go.Figure:
    fig = go.Figure()
    for name, key, colour in SERIES:
        fig.add_trace(go.Scatter(
            x=_closed(_wave(out, key, "V_LV")), y=_closed(_wave(out, key, "p_LV")), name=name,
            mode="lines", line=dict(color=colour, width=2.6),
            hovertemplate=f"<b>{name}</b><br>Volume %{{x:.1f}} mL<br>"
                          "Pressure %{y:.1f} mmHg<extra></extra>"))
    fig.update_xaxes(**_axis("LV volume (mL)"))
    fig.update_yaxes(**_axis("LV pressure (mmHg)"))
    return _layout(fig, "Pressure-volume loop (final beat)", 380)


def waveform(out: dict, column: str, title: str, y_title: str, unit: str) -> go.Figure:
    fig = go.Figure()
    for name, key, colour in SERIES:
        fig.add_trace(go.Scatter(
            x=_wave(out, key, "time"), y=_wave(out, key, column), name=name, mode="lines",
            line=dict(color=colour, width=2.4),
            hovertemplate=f"<b>{name}</b> %{{y:.1f}} {unit}<extra></extra>"))
    fig.update_xaxes(**_axis("time in final beat (s)"), hoverformat=".3f")
    fig.update_yaxes(**_axis(y_title))
    return _layout(fig, title, 320, hovermode="x unified")


def blood_flow(out: dict) -> go.Figure:
    """Aortic-valve and mitral-valve flow over the final beat, one panel each, shared time axis."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16,
                        subplot_titles=("Aortic valve (Q<sub>AV</sub>): ejection",
                                        "Mitral valve (Q<sub>MV</sub>): filling"))
    for row, column in ((1, "Q_AV"), (2, "Q_MV")):
        for name, key, colour in SERIES:
            fig.add_trace(go.Scatter(
                x=_wave(out, key, "time"), y=_wave(out, key, column), name=name, mode="lines",
                line=dict(color=colour, width=2.2), showlegend=False,
                hovertemplate=f"<b>{name}</b> %{{y:.0f}} mL/s<extra></extra>"), row=row, col=1)
        fig.update_yaxes(**_axis("flow (mL/s)"), row=row, col=1)
        fig.update_xaxes(**_axis("time in final beat (s)" if row == 2 else ""),
                         hoverformat=".3f", row=row, col=1)
    fig.update_annotations(font=dict(size=12, color=theme.TEXT_2), x=0, xanchor="left")
    return _layout(fig, "Blood flow through the left-heart valves", 440, hovermode="x unified")


def history_pv(runs: list[dict]) -> go.Figure:
    fig = go.Figure()
    first = runs[0]["out"]["baseline"]["waveforms"]
    fig.add_trace(go.Scatter(
        x=_closed(np.asarray(first["V_LV"], dtype=float)),
        y=_closed(np.asarray(first["p_LV"], dtype=float)),
        name="Baseline", mode="lines", line=dict(color="#94A3B8", width=2.4, dash="dash"),
        hovertemplate="<b>Baseline</b><br>%{x:.1f} mL · %{y:.1f} mmHg<extra></extra>"))
    for i, r in enumerate(runs, 1):
        w = r["out"]["modified"]["waveforms"]
        label = str(r["label"])
        name = theme.e(f"#{i} {label[:48]}{'…' if len(label) > 48 else ''}")
        fig.add_trace(go.Scatter(
            x=_closed(np.asarray(w["V_LV"], dtype=float)),
            y=_closed(np.asarray(w["p_LV"], dtype=float)), name=name, mode="lines",
            line=dict(color=HISTORY_COLOURS[(i - 1) % len(HISTORY_COLOURS)], width=2.4),
            hovertemplate=f"<b>{name}</b><br>%{{x:.1f}} mL · %{{y:.1f}} mmHg<extra></extra>"))
    fig.update_xaxes(**_axis("LV volume (mL)"))
    fig.update_yaxes(**_axis("LV pressure (mmHg)"))
    _layout(fig, "Pressure-volume loops of every run (baseline dashed)", 440, legend=True)
    fig.update_layout(legend=dict(orientation="v", x=1.02, xanchor="left", y=1, yanchor="top"),
                      margin=dict(t=44))
    return fig


# ----------------------------------------------------------------------------- sweep charts
def _pct(value: float | None, base: float | None) -> float | None:
    if value is None or base is None or not math.isfinite(value) or not base:
        return None
    return 100.0 * (value - base) / base


def sweep_response(sweep: dict) -> go.Figure:
    """Each metric as % change from baseline vs factor; failed runs are gaps marked with an x."""
    base, runs = sweep.get("baseline") or {}, sweep.get("runs", [])
    xs = [r["factor"] for r in runs]
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=AXIS_LINE, width=1.2))
    if xs and min(xs) <= 1.0 <= max(xs):
        fig.add_vline(x=1.0, line=dict(color="#94A3B8", width=1, dash="dot"),
                      annotation=dict(text="baseline ×1", font=dict(size=11, color=theme.MUTED)),
                      annotation_position="top right")
    for key, label, unit, fmt, colour, symbol in SWEEP_METRICS:
        raw = [(r.get("metrics") or {}).get(key) for r in runs]
        ys = [_pct(v, base.get(key)) for v in raw]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, customdata=raw, name=label, mode="lines+markers", connectgaps=False,
            line=dict(color=colour, width=2.2),
            marker=dict(size=8, symbol=symbol, color=colour, line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate=f"{label}: %{{customdata:{fmt}}} {unit} (%{{y:+.1f}}%)<extra></extra>"))
    failed = [r for r in runs if not r.get("metrics")]
    if failed:
        fig.add_trace(go.Scatter(
            x=[r["factor"] for r in failed], y=[0] * len(failed), name="Failed run (gap)",
            mode="markers", marker=dict(symbol="x-thin", size=14, color=theme.RED,
                                        line=dict(color=theme.RED, width=3)),
            customdata=[theme.e("; ".join(r.get("issues") or ["no result"])[:160])
                        for r in failed],
            hovertemplate="Run failed validation: %{customdata}<extra></extra>"))
    fig.update_xaxes(**_axis(f"{param_label(sweep.get('parameter', ''))} (× baseline)"),
                     tickvals=xs, tickformat=".2f", hoverformat=".2f")
    fig.update_yaxes(**_axis("change from baseline (%)"), ticksuffix="%")
    return _layout(fig, "How each metric responds", 420, legend=True, hovermode="x unified")


def sweep_tornado(sweep: dict) -> go.Figure | None:
    """Horizontal bars of elasticities sorted by magnitude; None if none were computed."""
    sens = {k: float(v) for k, v in (sweep.get("sensitivity") or {}).items()
            if isinstance(v, (int, float)) and math.isfinite(v)}
    if not sens:
        return None
    items = sorted(sens.items(), key=lambda kv: abs(kv[1]))  # largest is drawn on top
    labels = [METRIC_LABELS.get(k, k.replace("_", " ")) for k, _ in items]
    values = [v for _, v in items]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker=dict(color=[theme.ROSE if v >= 0 else theme.TEAL for v in values],
                    line=dict(color="#FFFFFF", width=2), cornerradius=4),
        text=[f"{v:+.2f}" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(size=11, color=theme.TEXT_2),
        hovertemplate="%{y}: elasticity %{x:+.3f}<br>a 1% larger factor changes it by about "
                      "%{x:+.2f}%<extra></extra>"))
    span = max(abs(v) for v in values) or 1.0
    fig.add_vline(x=0, line=dict(color=AXIS_LINE, width=1.2))
    fig.update_xaxes(**_axis("elasticity  d ln(metric) / d ln(factor)"),
                     range=[-span * 1.35, span * 1.35])
    fig.update_yaxes(**_axis(""))
    fig.update_yaxes(showgrid=False, ticks="")
    return _layout(fig, "Sensitivity ranking (elasticity at ×1)", 44 * len(values) + 110)
