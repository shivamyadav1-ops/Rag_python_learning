"""Global CSS for the RAG Intelligence Studio (dark theme, see .streamlit/config.toml)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #0b1020;
  --surface: #121a2e;
  --surface-2: #172036;
  --border: rgba(148, 163, 184, 0.14);
  --border-strong: rgba(148, 163, 184, 0.26);
  --text: #e2e8f0;
  --text-2: #94a3b8;
  --muted: #64748b;
  --accent: #818cf8;
  --accent-soft: rgba(129, 140, 248, 0.14);
  --good: #4ade80;   --good-soft: rgba(74, 222, 128, 0.12);
  --warn: #fbbf24;   --warn-soft: rgba(251, 191, 36, 0.12);
  --bad: #f87171;    --bad-soft: rgba(248, 113, 113, 0.12);
  --radius: 12px;
}

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
}
code, pre, .mono { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }

/* Layout */
.block-container { padding-top: 3.6rem; padding-bottom: 4rem; max-width: 1400px; }
section[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

/* Hero */
.hero {
  border: 1px solid var(--border);
  background:
    radial-gradient(1200px 200px at 0% 0%, rgba(129,140,248,0.18), transparent 60%),
    radial-gradient(800px 200px at 100% 0%, rgba(236,72,153,0.10), transparent 60%),
    var(--surface);
  border-radius: 16px;
  padding: 20px 24px 18px;
  margin-bottom: 14px;
}
.hero-title { font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; color: var(--text); margin: 0; }
.hero-title span {
  background: linear-gradient(135deg, #a5b4fc 0%, #c084fc 55%, #f9a8d4 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: var(--text-2); font-size: 0.92rem; margin: 4px 0 12px; }
.pill-row { display: flex; flex-wrap: wrap; gap: 6px; }

/* Pills */
.pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 3px 10px; border-radius: 999px;
  font-size: 0.76rem; font-weight: 500; line-height: 1.5;
  border: 1px solid var(--border-strong); color: var(--text-2); background: rgba(255,255,255,0.02);
  white-space: nowrap;
}
.pill b { color: var(--text); font-weight: 600; }
.pill.accent { border-color: rgba(129,140,248,0.4); background: var(--accent-soft); color: #c7d2fe; }
.pill.good { border-color: rgba(74,222,128,0.35); background: var(--good-soft); color: #bbf7d0; }
.pill.warn { border-color: rgba(251,191,36,0.35); background: var(--warn-soft); color: #fde68a; }
.pill.bad  { border-color: rgba(248,113,113,0.35); background: var(--bad-soft);  color: #fecaca; }

/* KPI cards */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(148px, 1fr)); gap: 10px; margin: 6px 0 12px; }
.kpi {
  position: relative; overflow: hidden;
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 12px 14px 11px;
}
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: transparent; }
.kpi.good::before { background: var(--good); }
.kpi.warn::before { background: var(--warn); }
.kpi.bad::before  { background: var(--bad); }
.kpi.accent::before { background: var(--accent); }
.kpi-label { font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.kpi-value { font-size: 1.32rem; font-weight: 650; color: var(--text); margin-top: 3px; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
.kpi-sub { font-size: 0.76rem; color: var(--text-2); margin-top: 2px; }

/* Section titles */
.section-title { font-size: 0.95rem; font-weight: 650; color: var(--text); margin: 14px 0 2px; }
.section-cap { font-size: 0.8rem; color: var(--text-2); margin-bottom: 8px; }

/* Waterfall */
.wf { border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; background: var(--surface); }
.wf-row { display: grid; grid-template-columns: 190px 1fr 72px; align-items: center; gap: 10px; height: 26px; }
.wf-label { font-size: 0.8rem; color: var(--text-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.wf-track { position: relative; height: 12px; background: rgba(148,163,184,0.07); border-radius: 4px; }
.wf-bar { position: absolute; top: 0; bottom: 0; background: var(--accent); border-radius: 4px; min-width: 3px; }
.wf-bar.dim { background: rgba(129,140,248,0.45); }
.wf-val { font-size: 0.78rem; color: var(--text); text-align: right; font-variant-numeric: tabular-nums; }
.wf-axis { display: grid; grid-template-columns: 190px 1fr 72px; gap: 10px; margin-top: 4px; }
.wf-axis div:nth-child(2) { display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--muted); }
@media (max-width: 700px) { .wf-row, .wf-axis { grid-template-columns: 110px 1fr 60px; } }

/* Source cards */
.source-box {
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  padding: 10px 12px; margin-bottom: 10px;
}
.source-head { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 0.8rem; color: var(--text-2); }
.source-head .src { color: var(--text); font-weight: 600; margin-right: 4px; max-width: 420px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.source-body { white-space: pre-wrap; font-size: 0.82rem; color: #cbd5e1; margin: 8px 0 0; max-height: 220px; overflow: auto; font-family: 'JetBrains Mono', monospace; }

/* Content-type badges */
.badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.badge-pdf { background: rgba(239,68,68,0.15); color: #fca5a5; }
.badge-table { background: rgba(16,185,129,0.15); color: #6ee7b7; }
.badge-flowchart { background: rgba(245,158,11,0.15); color: #fcd34d; }
.badge-figure { background: rgba(20,184,166,0.15); color: #5eead4; }
.badge-scanned { background: rgba(236,72,153,0.15); color: #f9a8d4; }
.badge-email { background: rgba(59,130,246,0.15); color: #93c5fd; }
.badge-transcript { background: rgba(168,85,247,0.15); color: #d8b4fe; }
.badge-default { background: rgba(148,163,184,0.15); color: #cbd5e1; }

/* Claims */
.claim { display: grid; grid-template-columns: 22px 1fr auto; gap: 8px; padding: 7px 0; border-bottom: 1px solid var(--border); font-size: 0.85rem; }
.claim:last-child { border-bottom: none; }
.claim .ico { font-weight: 700; text-align: center; }
.claim.supported .ico { color: var(--good); }
.claim.unsupported .ico { color: var(--bad); }
.claim.unassessable .ico { color: var(--muted); }
.claim .why { color: var(--text-2); font-size: 0.76rem; margin-top: 2px; }
.claim .nums { font-size: 0.74rem; color: var(--text-2); white-space: nowrap; font-variant-numeric: tabular-nums; text-align: right; }

/* Streamlit element polish */
div[data-testid="stExpander"] details { border: 1px solid var(--border); border-radius: var(--radius); background: rgba(18,26,46,0.55); }
div[data-testid="stExpander"] summary { font-weight: 550; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { padding: 8px 14px; border-radius: 8px 8px 0 0; }
.stTabs [aria-selected="true"] { background: var(--accent-soft); }
div[data-testid="stChatMessage"] { background: transparent; border-radius: var(--radius); padding: 0.4rem 0.2rem; }
div[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 14px; }
div[data-testid="stMetricLabel"] p { font-size: 0.74rem; color: var(--text-2); }
.stButton > button { border-radius: 10px; }
.sidebar-brand { font-weight: 700; font-size: 1.05rem; color: var(--text); margin-bottom: 0.2rem; }
.sidebar-sub { font-size: 0.78rem; color: var(--text-2); margin-bottom: 0.8rem; }
</style>
"""
