"""
app/components/styles.py
Injects the global dark-theme CSS into the Streamlit page.
"""

import streamlit as st


def inject_styles() -> None:
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Mono', monospace;
    background: #0d0d0d;
    color: #e8e8e0;
}
h1, h2, h3 { font-family: 'Syne', sans-serif; }

.stButton > button {
    background: #1a1a1a; border: 1px solid #444; color: #e8e8e0;
    font-family: 'Space Mono', monospace; border-radius: 2px; transition: all .2s;
}
.stButton > button:hover { background: #2fff7e; color: #000; border-color: #2fff7e; }

/* ── Card variants ────────────────────────────────────────── */
.reward-box  { background: #0d2b1a; border: 2px solid #2fff7e; border-radius: 6px; padding: 18px; margin: 10px 0; }
.punish-box  { background: #2b0d0d; border: 2px solid #ff4040; border-radius: 6px; padding: 18px; margin: 10px 0; }
.info-box    { background: #111;    border: 1px solid #333;    border-radius: 4px; padding: 14px; margin: 8px 0;  font-size: 13px; }
.warn-box    { background: #1a1500; border: 1px solid #ffcc00; border-radius: 4px; padding: 14px; margin: 8px 0;  font-size: 13px; }
.mlflow-box  { background: #0d1a2b; border: 1px solid #4a9eff; border-radius: 4px; padding: 14px; margin: 8px 0;  font-size: 13px; }

/* ── Chips / badges ───────────────────────────────────────── */
.score-chip {
    display: inline-block;
    background: #2fff7e22; border: 1px solid #2fff7e; color: #2fff7e;
    padding: 4px 14px; border-radius: 20px; font-weight: 700; font-size: 14px;
}
.unc-badge {
    display: inline-block;
    background: #ffcc0022; border: 1px solid #ffcc00; color: #ffcc00;
    padding: 2px 10px; border-radius: 10px; font-size: 11px; margin-bottom: 6px;
}
.det-card { border-radius: 5px; padding: 10px 14px; margin: 6px 0; font-size: 13px; }

.model-badge-orig {
    display: inline-block;
    background: #1a1a2e; border: 1px solid #555; color: #aaa;
    padding: 3px 10px; border-radius: 20px; font-size: 11px; font-family: monospace;
}
.model-badge-new {
    display: inline-block;
    background: #0d2b1a; border: 1px solid #2fff7e; color: #2fff7e;
    padding: 3px 10px; border-radius: 20px; font-size: 11px; font-family: monospace;
    animation: pulse 2s infinite;
}
.run-row {
    background: #111; border: 1px solid #222; border-radius: 4px;
    padding: 8px 12px; margin: 4px 0; font-size: 11px;
    display: flex; gap: 10px; align-items: center;
}
.stage-prod    { color: #2fff7e; font-weight: 700; }
.stage-staging { color: #ffcc00; font-weight: 700; }
.stage-arch    { color: #666; }

@keyframes pulse {
    0%,100% { box-shadow: 0 0 0 0 #2fff7e44; }
    50%      { box-shadow: 0 0 8px 3px #2fff7e44; }
}
</style>
""", unsafe_allow_html=True)
