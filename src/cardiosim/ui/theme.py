"""Visual system for the CardioSim AI dashboard.

Colours live here (and are mirrored in .streamlit/config.toml). The CSS is scoped: every rule is
under a `cs-` class, an `st-key-cs_*` container or a stable Streamlit test id. The HTML helpers
escape every argument, so callers can pass user or model text safely.
"""
from __future__ import annotations

import html
from typing import Literal

import streamlit as st

# ---- design tokens ---------------------------------------------------------------------------
INK = "#0B1026"           # top bar base
INDIGO = "#1E1B4B"        # top bar middle
PLUM = "#4C0D2E"          # top bar end
ROSE = "#E11D48"          # primary action, "modified" series
ROSE_DARK = "#BE123C"
ROSE_50 = "#FFF1F2"
ROSE_100 = "#FFE4E6"
TEAL = "#0D9488"          # "baseline" series
TEAL_50 = "#F0FDFA"
TEAL_100 = "#CCFBF1"
VIOLET = "#7C3AED"        # AI accents
VIOLET_50 = "#F5F3FF"
AMBER = "#B45309"
AMBER_50 = "#FFFBEB"
GREEN = "#15803D"
GREEN_50 = "#F0FDF4"
RED = "#B91C1C"
RED_50 = "#FEF2F2"
BG = "#F7F6FA"
CARD = "#FFFFFF"
TEXT = "#0F172A"
TEXT_2 = "#475569"
MUTED = "#64748B"
BORDER = "#E8E6EE"
SANS = "Inter, 'Segoe UI', system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif"
BAR_H = 64  # px

Tone = Literal["rose", "teal", "violet", "ok", "warn", "danger", "muted"]
_TONES: dict[str, tuple[str, str, str]] = {  # text, background, border (WCAG AA for small bold)
    "rose": (ROSE_DARK, ROSE_50, "#FECDD3"),
    "teal": ("#0F766E", TEAL_50, "#99F6E4"),
    "violet": ("#6D28D9", VIOLET_50, "#DDD6FE"),
    "ok": (GREEN, GREEN_50, "#BBF7D0"),
    "warn": (AMBER, AMBER_50, "#FDE68A"),
    "danger": (RED, RED_50, "#FECACA"),
    "muted": (TEXT_2, "#F1F5F9", BORDER),
}

# 24x24 stroke icons (inline SVG, no network assets)
_ICONS = {
    "heart": '<path d="M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10Z"/>',
    "gauge": '<path d="M4 15a8 8 0 1 1 16 0"/><path d="m12 15 4-5"/><circle cx="12" cy="15" r="1.2"/>',
    "drop": '<path d="M12 3s6 6.5 6 11a6 6 0 0 1-12 0c0-4.5 6-11 6-11Z"/>',
    "pie": '<path d="M12 3a9 9 0 1 0 9 9h-9V3Z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15V3.5Z"/>',
    "flow": '<path d="M3 8h11a3 3 0 1 0-3-3"/><path d="M3 16h15a3 3 0 1 1-3 3"/><path d="M3 12h8"/>',
    "pulse": '<path d="M3 12h4l2-5 4 10 2-5h6"/>',
    "plan": '<path d="M9 4h6M9 4a2 2 0 0 0-2 2v0H5v14h14V6h-2v0a2 2 0 0 0-2-2"/><path d="M9 12h6M9 16h4"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "shield": '<path d="M12 3 5 6v6c0 4.4 3 7.4 7 9 4-1.6 7-4.6 7-9V6l-7-3Z"/><path d="m9 12 2 2 4-4"/>',
    "spark": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"/>',
    "check": '<path d="m5 12 5 5 9-10"/>',
    "x": '<path d="M6 6l12 12M18 6 6 18"/>',
    "wave": '<path d="M2 12c2.5-7 5-7 7.5 0s5 7 7.5 0c1.2-3.4 2.8-4.4 5-3"/>',
    "bolt": '<path d="M13 3 5 14h6l-1 7 8-11h-6l1-7Z"/>',
    "sliders": '<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>',
    "retry": '<path d="M4 12a8 8 0 0 1 14-5.3L20 9"/><path d="M20 4v5h-5"/><path d="M20 12a8 8 0 0 1-14 5.3L4 15"/><path d="M4 20v-5h5"/>',
}


def icon(name: str, size: int = 20) -> str:
    body = _ICONS.get(name, "")
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{body}</svg>') if body else ""


LOGO_SVG = (
    '<svg viewBox="0 0 48 48" width="38" height="38" role="img" aria-label="CardioSim AI logo">'
    '<defs><linearGradient id="cs-lg" x1="0" y1="0" x2="1" y2="1">'
    f'<stop offset="0" stop-color="#FB7185"/><stop offset="1" stop-color="{ROSE}"/></linearGradient></defs>'
    '<path d="M24 41S7 31 7 18.5A9.5 9.5 0 0 1 24 12.6 9.5 9.5 0 0 1 41 18.5C41 31 24 41 24 41Z" '
    'fill="url(#cs-lg)"/>'
    '<path d="M11 24h7l2.5-5 4 10 3-6.5 1.5 1.5h8" fill="none" stroke="#fff" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>')

# One heartbeat (P wave, QRS complex, T wave) repeated across the hero; drawn with a moving dash.
_BEAT = "h38 q6 -10 12 0 h10 l5 8 l7 -46 l7 52 l5 -14 h14 q9 -16 18 0 h38"
ECG_SVG = (
    '<svg class="cs-ecg" viewBox="0 0 620 120" preserveAspectRatio="none" aria-hidden="true">'
    f'<path d="M0 70 h8 {_BEAT * 4}" /></svg>')

_CSS = f"""
<style>
:root {{ --cs-bar-h:{BAR_H}px; }}
.stApp {{ background:{BG}; color:{TEXT}; font-family:{SANS}; }}
h1, h2, h3, h4, [data-testid="stHeading"] * {{ font-family:{SANS} !important; letter-spacing:-0.015em;
  font-weight:700; color:{TEXT}; }}
.stApp :focus-visible {{ outline:2px solid {ROSE}; outline-offset:2px; }}

/* ---- layout: content sits below the fixed top bar ---- */
[data-testid="stHeader"] {{ background:transparent; top:var(--cs-bar-h); height:2.5rem; z-index:1000; }}
[data-testid="stToolbar"], [data-testid="stDeployButton"], [data-testid="stMainMenu"] {{ display:none !important; }}
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style):not(:has(p, h1, h2, h3, img, svg, span)) {{ display:none; }}
[data-testid="stLayoutWrapper"]:has(> .st-key-cs_topbar) {{ display:contents; }}
.block-container {{ padding-top:calc(var(--cs-bar-h) + 1.4rem); padding-bottom:2.5rem; max-width:1400px;
  padding-left:2rem; padding-right:2rem; }}
[data-testid="stSidebar"] {{ display:none; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ background:{CARD}; border-color:{BORDER}; border-radius:18px;
  box-shadow:0 1px 2px rgba(15,23,42,.04), 0 8px 24px -12px rgba(30,27,75,.12); }}

/* ---- top bar ---- */
.st-key-cs_topbar {{ position:fixed; top:0; left:0; right:0; z-index:1000010; height:var(--cs-bar-h);
  background:linear-gradient(100deg, {INK} 0%, {INDIGO} 58%, {PLUM} 100%); padding:0 22px; display:flex;
  flex-direction:row; flex-wrap:nowrap; align-items:center; gap:18px; box-sizing:border-box; width:100% !important;
  box-shadow:0 1px 0 rgba(255,255,255,.06), 0 6px 20px rgba(11,16,38,.28); }}
.st-key-cs_topbar > [data-testid="stElementContainer"] {{ flex:0 0 auto; width:auto !important; min-width:0; }}
.st-key-cs_topbar > div:has(> .st-key-cs_nav) {{ flex:1 1 0; min-width:0; width:auto !important; }}
.st-key-cs_nav {{ width:100%; min-width:0; flex-wrap:nowrap !important; overflow-x:auto; gap:6px !important;
  scrollbar-width:none; align-items:center; }}
.st-key-cs_nav::-webkit-scrollbar {{ display:none; }}
.st-key-cs_nav > [data-testid="stElementContainer"] {{ flex:0 0 auto; width:auto !important; }}
.st-key-cs_nav button {{ height:40px; min-height:40px; padding:0 15px; border-radius:999px; background:transparent;
  border:1px solid transparent; color:#CBD5E1; font-weight:500; box-shadow:none; white-space:nowrap; }}
.st-key-cs_nav button p {{ white-space:nowrap; font-size:.9rem; color:inherit; }}
.st-key-cs_nav button:hover {{ background:rgba(255,255,255,.1); color:#fff; border-color:transparent; }}
.st-key-cs_nav [data-testid="stBaseButton-primary"] {{ background:linear-gradient(135deg,#FB7185,{ROSE});
  color:#fff; border-color:transparent; box-shadow:0 4px 14px rgba(225,29,72,.45); }}
.st-key-cs_nav [data-testid="stBaseButton-primary"]:hover {{ filter:brightness(1.06); color:#fff; }}
.cs-brand {{ display:flex; align-items:center; gap:.65rem; white-space:nowrap; }}
.cs-brand-name {{ color:#fff; font-size:1.15rem; font-weight:800; line-height:1.1; letter-spacing:-.01em; }}
.cs-brand-name span {{ background:linear-gradient(90deg,#FDA4AF,#5EEAD4); -webkit-background-clip:text;
  background-clip:text; color:transparent; }}
.cs-brand-sub {{ color:#A5B4FC; font-size:.72rem; line-height:1.25; letter-spacing:.02em; }}
.cs-pill {{ display:inline-flex; align-items:center; gap:.45rem; background:rgba(255,255,255,.08); color:#fff;
  border:1px solid rgba(255,255,255,.16); border-radius:999px; padding:.32rem .85rem; font-size:.8rem;
  font-weight:500; white-space:nowrap; margin-left:.35rem; }}
.cs-pill i {{ width:.5rem; height:.5rem; border-radius:50%; background:#34D399; display:inline-block;
  box-shadow:0 0 0 3px rgba(52,211,153,.2); }}
.cs-pill.off i {{ background:#94A3B8; box-shadow:none; }}
@media (max-width:1100px) {{ .cs-brand-sub, .cs-pill.cs-ai {{ display:none; }} }}
@media (max-width:700px) {{
  :root {{ --cs-bar-h:108px; }}
  .st-key-cs_topbar {{ flex-wrap:wrap; align-content:center; row-gap:6px; padding:6px 12px; }}
  .st-key-cs_topbar > div:has(> .st-key-cs_nav) {{ order:3; flex:1 1 100%; width:100% !important; }}
  .block-container {{ padding-left:1rem; padding-right:1rem; }}
}}

/* ---- hero ---- */
.cs-hero {{ position:relative; overflow:hidden; border-radius:22px; padding:1.6rem 1.8rem 1.4rem 1.8rem;
  background:radial-gradient(120% 140% at 0% 0%, #312E81 0%, {INDIGO} 45%, #3B0A24 100%); color:#fff;
  box-shadow:0 18px 40px -20px rgba(30,27,75,.55); margin-bottom:1rem; }}
.cs-hero .cs-eyebrow {{ color:#FDA4AF; }}
.cs-hero-title {{ font-size:2rem; font-weight:800; line-height:1.15; letter-spacing:-.025em; margin:.3rem 0 .35rem 0;
  max-width:760px; }}
.cs-hero-title em {{ font-style:normal; background:linear-gradient(90deg,#FDA4AF,#5EEAD4); -webkit-background-clip:text;
  background-clip:text; color:transparent; }}
.cs-hero-sub {{ color:#C7D2FE; font-size:.98rem; max-width:720px; line-height:1.5; }}
.cs-hero .cs-badges {{ margin-top:.9rem; }}
.cs-ecg {{ position:absolute; right:0; top:18%; width:46%; height:120px; opacity:.75; pointer-events:none;
  -webkit-mask-image:linear-gradient(90deg, transparent 0%, #000 22%, #000 100%); mask-image:linear-gradient(90deg, transparent 0%, #000 22%, #000 100%); }}
.cs-ecg path {{ fill:none; stroke:#FB7185; stroke-width:2.4; stroke-linejoin:round; stroke-linecap:round;
  stroke-dasharray:900 1100; animation:cs-trace 4.8s linear infinite; filter:drop-shadow(0 0 6px rgba(251,113,133,.85)); }}
@media (max-width:1150px) {{ .cs-ecg {{ display:none; }} }}
@keyframes cs-trace {{ from {{ stroke-dashoffset:2000; }} to {{ stroke-dashoffset:0; }} }}
@media (prefers-reduced-motion: reduce) {{ .cs-ecg path {{ animation:none; stroke-dasharray:none; }} }}

/* ---- scenario card ---- */
.st-key-cs_scenario {{ background:{CARD}; border:1px solid {BORDER}; border-radius:18px; padding:1.1rem 1.2rem 1rem 1.2rem;
  box-shadow:0 8px 24px -14px rgba(30,27,75,.18); margin-bottom:1rem; }}
.st-key-cs_examples {{ gap:.45rem !important; flex-wrap:wrap !important; }}
.st-key-cs_examples > [data-testid="stElementContainer"] {{ width:auto !important; flex:0 0 auto; }}
.st-key-cs_examples button {{ border-radius:999px !important; min-height:2.1rem !important; height:2.1rem;
  padding:0 .9rem !important; background:{ROSE_50} !important; border:1px solid #FECDD3 !important; }}
.st-key-cs_examples button p {{ font-size:.83rem !important; color:{ROSE_DARK} !important; font-weight:500; }}
.st-key-cs_examples button:hover {{ background:{ROSE_100} !important; border-color:{ROSE} !important; }}
.stTextInput input {{ border-radius:12px; font-size:1rem; }}

/* ---- buttons ---- */
.stApp [data-testid="stMain"] button {{ border-radius:12px; }}
.stApp [data-testid="stBaseButton-secondary"] {{ background:#fff; border:1px solid #D4D4DE; color:{TEXT}; font-weight:500; }}
.stApp [data-testid="stBaseButton-secondary"]:hover {{ border-color:{ROSE}; color:{ROSE}; background:#fff; }}
.stApp [data-testid="stMain"] [data-testid="stBaseButton-primary"] {{ background:linear-gradient(135deg,#F43F5E,{ROSE_DARK});
  border:none; color:#fff; font-weight:600; min-height:2.6rem; box-shadow:0 6px 16px -6px rgba(225,29,72,.6); }}
.stApp [data-testid="stMain"] [data-testid="stBaseButton-primary"]:hover {{ filter:brightness(1.07); color:#fff; }}
.stApp button:disabled, .stApp button:disabled:hover {{ background:#E5E7EB !important; border-color:#E5E7EB !important;
  color:#6B7280 !important; box-shadow:none !important; filter:none !important; cursor:not-allowed; }}
.stApp button:disabled * {{ color:#6B7280 !important; }}
.stDownloadButton button {{ border-radius:12px; }}

/* tabs */
[role="tablist"] {{ gap:.3rem; border-bottom:1px solid {BORDER}; }}
[data-testid="stTab"] p {{ font-size:.93rem; font-weight:500; color:{TEXT_2} !important; }}
[data-testid="stTab"][aria-selected="true"] p {{ color:{ROSE} !important; font-weight:650; }}
.react-aria-SelectionIndicator {{ background-color:{ROSE} !important; height:3px; border-radius:3px; }}

/* ---- badges, labels ---- */
.cs-badge {{ display:inline-flex; align-items:center; gap:.35rem; padding:.2rem .7rem; border-radius:999px;
  font-size:.78rem; font-weight:600; line-height:1.3; border:1px solid var(--b); background:var(--bg); color:var(--fg);
  white-space:nowrap; }}
.cs-hero .cs-badge {{ background:rgba(255,255,255,.1); border-color:rgba(255,255,255,.2); color:#fff; }}
.cs-badge .cs-dot {{ width:.45rem; height:.45rem; border-radius:50%; background:var(--fg); }}
.cs-badges {{ display:flex; flex-wrap:wrap; gap:.45rem; }}
.cs-eyebrow {{ color:{ROSE}; font-size:.7rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }}
.cs-section {{ display:flex; align-items:baseline; justify-content:space-between; gap:1rem; margin:1.3rem 0 .55rem 0; }}
.cs-section-title {{ font-size:1.15rem; font-weight:750; color:{TEXT}; letter-spacing:-.01em; }}
.cs-section-sub {{ color:{MUTED}; font-size:.85rem; }}

/* ---- pipeline stepper ---- */
.cs-steps {{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:12px; margin:.2rem 0 1rem 0; }}
@media (max-width:900px) {{ .cs-steps {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
.cs-step {{ position:relative; background:{CARD}; border:1px solid {BORDER}; border-radius:16px; padding:.85rem .95rem;
  display:flex; gap:.7rem; align-items:flex-start; min-width:0; }}
.cs-step-ic {{ flex:0 0 auto; width:2.3rem; height:2.3rem; border-radius:12px; display:flex; align-items:center;
  justify-content:center; background:var(--bg); color:var(--fg); }}
.cs-step-name {{ font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:{MUTED}; }}
.cs-step-title {{ font-size:.95rem; font-weight:650; color:{TEXT}; margin-top:.1rem; }}
.cs-step-note {{ font-size:.8rem; color:{TEXT_2}; margin-top:.15rem; line-height:1.35; overflow-wrap:anywhere; }}
.cs-step-state {{ position:absolute; top:.7rem; right:.75rem; width:1.35rem; height:1.35rem; border-radius:50%;
  display:flex; align-items:center; justify-content:center; background:var(--sbg); color:#fff; }}

/* ---- KPI cards ---- */
.cs-kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 190px), 1fr)); gap:12px; margin:.2rem 0 .6rem 0; }}
.cs-kpi {{ position:relative; overflow:hidden; background:{CARD}; border:1px solid {BORDER}; border-radius:18px; padding:.95rem 1rem .85rem 1rem;
  box-shadow:0 1px 2px rgba(15,23,42,.04); min-width:0; }}
.cs-kpi::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--accent); }}
.cs-kpi-top {{ display:flex; align-items:center; gap:.55rem; }}
.cs-kpi-ic {{ width:2rem; height:2rem; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background:var(--accent-bg); color:var(--accent); flex:0 0 auto; }}
.cs-kpi-label {{ color:{TEXT_2}; font-size:.8rem; font-weight:650; }}
.cs-kpi-value {{ font-size:1.6rem; font-weight:800; color:{TEXT}; margin-top:.45rem; line-height:1.1; letter-spacing:-.02em;
  font-variant-numeric:tabular-nums; }}
.cs-kpi-value small {{ font-size:.8rem; font-weight:600; color:{MUTED}; margin-left:.25rem; letter-spacing:0; }}
.cs-kpi-foot {{ display:flex; align-items:center; justify-content:space-between; gap:.4rem; margin-top:.45rem; }}
.cs-kpi-base {{ font-size:.76rem; color:{MUTED}; white-space:nowrap; }}
.cs-chip {{ font-size:.74rem; font-weight:700; border-radius:999px; padding:.12rem .5rem; white-space:nowrap;
  font-variant-numeric:tabular-nums; }}
.cs-chip.up {{ background:{ROSE_50}; color:{ROSE_DARK}; }}
.cs-chip.down {{ background:{TEAL_50}; color:#0F766E; }}
.cs-chip.flat {{ background:#F1F5F9; color:{MUTED}; }}

/* ---- legend, analysis, notices ---- */
.cs-legend {{ display:flex; gap:1rem; font-size:.82rem; color:{TEXT_2}; align-items:center; }}
.cs-legend span {{ display:inline-flex; align-items:center; gap:.4rem; }}
.cs-legend i {{ width:1.4rem; height:.22rem; border-radius:3px; display:inline-block; }}
.cs-analysis {{ position:relative; background:linear-gradient(135deg, {VIOLET_50} 0%, #FFFFFF 55%, {ROSE_50} 100%);
  border:1px solid #E9E3FB; border-radius:18px; padding:1.1rem 1.25rem; color:{TEXT}; font-size:1rem; line-height:1.6; }}
.cs-analysis-head {{ display:flex; align-items:center; gap:.5rem; margin-bottom:.45rem; color:#6D28D9; font-weight:700; font-size:.88rem; }}
.cs-notice {{ display:flex; gap:.7rem; align-items:flex-start; border-radius:16px; padding:.85rem 1rem; border:1px solid var(--b);
  background:var(--bg); color:var(--fg); font-size:.92rem; line-height:1.45; margin:.2rem 0 1rem 0; }}
.cs-notice b {{ color:inherit; }}
.cs-notice svg {{ flex:0 0 auto; width:20px; height:20px; margin-top:.05rem; }}
.cs-empty {{ text-align:center; padding:2.4rem 1rem; background:{CARD}; border:1.5px dashed #D9D4E5; border-radius:18px; color:{TEXT_2}; }}
.cs-empty-title {{ color:{TEXT}; font-weight:750; font-size:1.2rem; margin:.5rem 0 .3rem 0; }}
.cs-empty .cs-big-ic {{ color:{ROSE}; display:inline-flex; width:3.2rem; height:3.2rem; border-radius:16px; background:{ROSE_50};
  align-items:center; justify-content:center; }}

/* ---- info cards (How it works) ---- */
.cs-cards {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 250px), 1fr)); gap:14px; margin:.3rem 0 1rem 0; }}
.cs-card {{ background:{CARD}; border:1px solid {BORDER}; border-radius:18px; padding:1rem 1.1rem; }}
.cs-card-head {{ display:flex; align-items:center; gap:.6rem; margin-bottom:.45rem; }}
.cs-card-title {{ font-weight:750; color:{TEXT}; font-size:1rem; }}
.cs-card p {{ color:{TEXT_2}; font-size:.9rem; line-height:1.5; margin:0; }}
.cs-num {{ width:1.7rem; height:1.7rem; border-radius:9px; background:var(--bg); color:var(--fg); font-weight:800; font-size:.85rem;
  display:flex; align-items:center; justify-content:center; flex:0 0 auto; }}
.cs-table {{ width:100%; border-collapse:separate; border-spacing:0; background:{CARD}; border:1px solid {BORDER};
  border-radius:16px; overflow:hidden; font-size:.9rem; }}
.cs-table th {{ text-align:left; background:#F8F7FC; color:{TEXT_2}; font-weight:650; padding:.6rem .85rem; border-bottom:1px solid {BORDER}; }}
.cs-table td {{ padding:.55rem .85rem; border-bottom:1px solid #F1EFF5; color:{TEXT}; font-variant-numeric:tabular-nums; }}
.cs-table tr:last-child td {{ border-bottom:none; }}
.cs-table td.num {{ text-align:right; }}
.cs-table th.num {{ text-align:right; }}
.cs-bar {{ display:inline-block; height:.45rem; border-radius:4px; vertical-align:middle; margin-right:.45rem; }}
[data-testid="stExpander"] {{ border-radius:14px; border-color:{BORDER}; background:#fff; }}

/* ---- fixed 4-column KPI grid (8 cards = two tidy rows) ---- */
.cs-kpis.cs-kpis-4 {{ grid-template-columns:repeat(4, minmax(0,1fr)); }}
@media (max-width:1000px) {{ .cs-kpis.cs-kpis-4 {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
@media (max-width:520px) {{ .cs-kpis.cs-kpis-4 {{ grid-template-columns:minmax(0,1fr); }} }}

/* ---- plan strip (what the planner decided) ---- */
.cs-plan {{ background:{CARD}; border:1px solid {BORDER}; border-radius:16px; padding:.8rem 1rem; margin:0 0 1rem 0;
  display:flex; flex-direction:column; gap:.5rem; }}
.cs-plan-head {{ display:flex; align-items:center; gap:.5rem; flex-wrap:wrap; }}
.cs-plan-label {{ font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:{MUTED}; }}
.cs-plan-why {{ color:{TEXT_2}; font-size:.86rem; line-height:1.45; overflow-wrap:anywhere; }}
.cs-plan .cs-badge {{ white-space:normal; }}

/* ---- sensitivity form card ---- */
.st-key-cs_sweep_form, .st-key-cs_sweep_ask {{ background:{CARD}; border:1px solid {BORDER}; border-radius:18px;
  padding:1.1rem 1.2rem 1rem 1.2rem; box-shadow:0 8px 24px -14px rgba(30,27,75,.18); margin-bottom:1rem; }}
.cs-hint {{ color:{MUTED}; font-size:.82rem; line-height:1.4; }}
.cs-hint b {{ color:{TEXT_2}; }}
.cs-fail {{ color:{RED}; font-weight:650; }}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def e(text: object) -> str:
    return html.escape("" if text is None else str(text), quote=True)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def badge(label: str, tone: Tone = "muted", *, dot: bool = False) -> str:
    fg, bg, b = _TONES.get(tone, _TONES["muted"])
    d = '<span class="cs-dot"></span>' if dot else ""
    return f'<span class="cs-badge" style="--fg:{fg};--bg:{bg};--b:{b}">{d}{e(label)}</span>'


def badges(*items: str) -> str:
    return '<div class="cs-badges">' + "".join(items) + "</div>"


def section(title: str, sub: str = "", right: str = "") -> str:
    s = f'<div class="cs-section-sub">{e(sub)}</div>' if sub else ""
    return f'<div class="cs-section"><div><div class="cs-section-title">{e(title)}</div>{s}</div>{right}</div>'


def hero(eyebrow: str, title_html: str, sub: str, badge_row: str) -> str:
    """`title_html` is trusted markup written in app code (it may contain <em>)."""
    return (f'<div class="cs-hero"><div class="cs-eyebrow">{e(eyebrow)}</div>'
            f'<div class="cs-hero-title">{title_html}</div><div class="cs-hero-sub">{e(sub)}</div>'
            f'{badge_row}{ECG_SVG}</div>')


def step(name: str, title: str, note: str, ic: str, state: Literal["ok", "warn", "fail"]) -> str:
    tone = {"ok": ("teal", TEAL, "check"), "warn": ("warn", AMBER, "retry"), "fail": ("danger", RED, "x")}[state]
    fg, bg, _ = _TONES[tone[0]]
    return (f'<div class="cs-step"><div class="cs-step-ic" style="--fg:{fg};--bg:{bg}">{icon(ic)}</div>'
            f'<div style="min-width:0"><div class="cs-step-name">{e(name)}</div>'
            f'<div class="cs-step-title">{e(title)}</div><div class="cs-step-note">{e(note)}</div></div>'
            f'<div class="cs-step-state" style="--sbg:{tone[1]}">{icon(tone[2], 13)}</div></div>')


def steps(*items: str) -> str:
    return '<div class="cs-steps">' + "".join(items) + "</div>"


def kpi(label: str, value: str, unit: str, baseline: str, pct: float, delta: float, ic: str,
        accent: str = ROSE, accent_bg: str = ROSE_50) -> str:
    if abs(delta) < 1e-9:
        chip = '<span class="cs-chip flat">no change</span>'
    else:
        chip = (f'<span class="cs-chip {"up" if delta > 0 else "down"}">'
                f'{"▲" if delta > 0 else "▼"} {abs(pct):.1f}%</span>')
    return (f'<div class="cs-kpi" style="--accent:{accent};--accent-bg:{accent_bg}">'
            f'<div class="cs-kpi-top"><div class="cs-kpi-ic">{icon(ic, 18)}</div>'
            f'<div class="cs-kpi-label">{e(label)}</div></div>'
            f'<div class="cs-kpi-value">{e(value)}<small>{e(unit)}</small></div>'
            f'<div class="cs-kpi-foot"><span class="cs-kpi-base">baseline {e(baseline)}</span>{chip}</div></div>')


def kpi_row(*cards: str, four_columns: bool = False) -> str:
    cls = "cs-kpis cs-kpis-4" if four_columns else "cs-kpis"
    return f'<div class="{cls}">' + "".join(cards) + "</div>"


def plan_card(label: str, source: str, chips: list[str], rationale: str = "") -> str:
    """`chips` are badges built with `badge()` (already escaped); everything else is escaped."""
    why = f'<div class="cs-plan-why">{e(rationale)}</div>' if rationale else ""
    return (f'<div class="cs-plan"><div class="cs-plan-head"><span class="cs-plan-label">{e(label)}'
            f'</span>{badge(source, "violet")}{"".join(chips)}</div>{why}</div>')


def hint(text: str) -> str:
    return f'<div class="cs-hint">{e(text)}</div>'


def legend() -> str:
    return (f'<div class="cs-legend"><span><i style="background:{TEAL}"></i>Baseline</span>'
            f'<span><i style="background:{ROSE}"></i>Modified</span></div>')


def analysis_card(text: str, source: str) -> str:
    return (f'<div class="cs-analysis"><div class="cs-analysis-head">{icon("spark", 18)} Analysis'
            f'<span style="margin-left:auto">{badge("Source: " + source, "violet")}</span></div>'
            f'{e(text)}</div>')


def notice(text: str, tone: Tone = "warn", ic: str = "shield", title: str = "") -> str:
    fg, bg, b = _TONES.get(tone, _TONES["muted"])
    t = f"<b>{e(title)}</b> " if title else ""
    return (f'<div class="cs-notice" style="--fg:{fg};--bg:{bg};--b:{b}">{icon(ic)}'
            f'<div>{t}{e(text)}</div></div>')


def empty_state(title: str, body: str) -> str:
    return (f'<div class="cs-empty"><div class="cs-big-ic">{icon("heart", 26)}</div>'
            f'<div class="cs-empty-title">{e(title)}</div><div>{e(body)}</div></div>')


def info_card(n: int, title: str, body: str, tone: Tone = "rose") -> str:
    fg, bg, _ = _TONES[tone]
    return (f'<div class="cs-card"><div class="cs-card-head"><div class="cs-num" style="--fg:{fg};--bg:{bg}">{n}</div>'
            f'<div class="cs-card-title">{e(title)}</div></div><p>{e(body)}</p></div>')


def cards(*items: str) -> str:
    return '<div class="cs-cards">' + "".join(items) + "</div>"


def table(headers: list[str], rows: list[list[str]], numeric: set[int] | None = None) -> str:
    """Cells must already be escaped or built by helpers in this module."""
    numeric = numeric or set()
    th = "".join(f'<th class="{"num" if i in numeric else ""}">{e(h)}</th>' for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i in numeric else ""}">{c}</td>'
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<table class="cs-table"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def change_cell(delta: float, pct: float) -> str:
    """Signed change with a small bar whose width follows |pct| (capped at 60%)."""
    if abs(delta) < 1e-9:
        return f'<span style="color:{MUTED}">0</span>'
    colour = ROSE if delta > 0 else TEAL
    width = min(abs(pct), 60) / 60 * 70 + 4
    return (f'<span class="cs-bar" style="width:{width:.0f}px;background:{colour}"></span>'
            f'<span style="color:{colour};font-weight:650">{delta:+.2f} ({pct:+.1f}%)</span>')
