"""Colour palette, CSS injection and a shared Plotly template."""
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PALETTE = {"unet": "#6A64AF", "deeplabv3plus": "#317C79", "segformer": "#B67864"}
SEQ = ["#317C79", "#6A64AF", "#B67864", "#B78D4D", "#5E83A1", "#54886D", "#AE5F64", "#7B8792"]
METHOD_COLORS = {"mc_dropout": "#6A64AF", "tta": "#317C79"}

pio.templates["polypguard"] = go.layout.Template(layout=dict(
    colorway=SEQ, font=dict(family="Inter, Segoe UI, sans-serif", color="#1F2340"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF", margin=dict(l=40, r=20, t=50, b=40),
    xaxis=dict(gridcolor="#E6ECE8"), yaxis=dict(gridcolor="#E6ECE8"), hoverlabel=dict(bgcolor="#183533", font_color="#fff")))
pio.templates.default = "polypguard"


def inject_css():
    css = (Path(__file__).resolve().parents[1] / "assets" / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def disclaimer():
    st.markdown('<div class="disclaimer">⚠️ <b>Research prototype</b> - not a clinically validated diagnostic system. '
                'Outputs must not be used for medical decisions.</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", color: str = "violet"):
    sub_items = "".join(f"<div>{item.strip()}</div>" for item in sub.split(" · ") if item.strip())
    st.markdown(
        f'<div class="kpi k-{color}">'
        f'<div class="kpi-heading"><span class="label">{label}</span><span class="kpi-colon">:</span><span class="value">{value}</span></div>'
        f'<div class="sub">{sub_items}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def empty_state(msg: str):
    st.markdown(f'<div class="empty">🧪 {msg}</div>', unsafe_allow_html=True)
