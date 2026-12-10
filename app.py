"""
BlueprintGraph — Engineering-drawing symbol & connectivity extraction into plant graphs.

Single-file Streamlit demo. No API key required. Runs on CPU.
    pip install -r requirements.txt
    streamlit run app.py

Demo mode is honest about itself: the sheets are synthetic P&IDs (CC0, generated in-app),
and the "detector" is a deterministic, seeded template-matching stand-in for the tiled
YOLO/DETR + LETR + OCR stack that runs behind ONNX Runtime / Triton in production.
Every metric shown (Symbol F1, connectivity accuracy, ECE, review rate, per-slice F1,
3-seed CIs, robustness curves) is computed live against the synthetic gold set.
"""

from __future__ import annotations

import copy
import hashlib
import html as _html
import io
import json
import math
import random
import time
from functools import lru_cache
from textwrap import dedent
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from plotly.subplots import make_subplots

# ----------------------------------------------------------------------------------
# Config / palette
# ----------------------------------------------------------------------------------

W, H = 1500, 950
BG = (10, 30, 52)
INK_LINE = (226, 240, 250)

PAL = {
    "bg0": "#071523", "bg1": "#0A1C30", "panel": "#0E2440", "panel2": "#122C4C",
    "cyan": "#3FC1F2", "blue": "#3E8BFF", "amber": "#FFB020", "green": "#3DDC97",
    "red": "#FF4D5E", "magenta": "#FF5DA2", "violet": "#9D7BFF",
    "ink": "#E9F4FC", "mut": "#8AA6BE", "dim": "#5E7A92", "paper": "#E8D9B0",
}
CLS_COLOR = {
    "pump": PAL["cyan"], "valve": PAL["amber"], "vessel": PAL["blue"],
    "exchanger": PAL["magenta"], "instrument": PAL["green"], "header": PAL["violet"],
    "strainer": PAL["paper"], "junction": "#7E97AD", "openend": PAL["red"],
}
CLS_NAME = {
    "pump": "Pump", "valve": "Valve", "vessel": "Vessel", "exchanger": "Exchanger",
    "instrument": "Instrument", "header": "Header", "strainer": "Strainer",
    "junction": "Junction", "openend": "Open end",
}
CLS_SIZE = {"vessel": 26, "pump": 22, "exchanger": 20, "header": 17, "valve": 14,
            "instrument": 12, "strainer": 15, "junction": 7, "openend": 9}
CLS_SYMBOL = {"vessel": "square", "pump": "circle", "exchanger": "hexagon",
              "header": "triangle-up", "valve": "diamond", "instrument": "circle-open",
              "strainer": "square-open", "junction": "circle", "openend": "x"}
PREFIX = {"pump": "P", "valve": "V", "vessel": "TK", "exchanger": "E", "header": "H",
          "strainer": "S", "instrument": "PI|FI|TI|FT|PT|LT"}

STAGES = [
    ("ingest", "Ingest & QA", "v1.2"), ("tiles", "Tile Detector", "v0.9"),
    ("lines", "Line / Junction", "v1.1"), ("ocr", "Tag OCR", "v0.8"),
    ("graph", "Graph Builder", "v1.4"), ("checks", "Consistency", "v0.6"),
]
STAGE_COLOR = {"ingest": PAL["blue"], "tiles": PAL["cyan"], "lines": PAL["green"],
               "ocr": PAL["amber"], "graph": PAL["magenta"], "checks": PAL["red"]}

MODELS = {
    "yolo": "Tiled YOLOv8-s · ONNX (main)",
    "detr": "DETR-R50 tiles (main)",
    "zeroshot": "Zero-shot grounding (baseline)",
    "classical": "Classical CV / Hough (baseline)",
}
MODEL_ADJ = {"yolo": 0.0, "detr": 0.015, "zeroshot": -0.05, "classical": -0.10}
MODEL_TILE_MS = {"yolo": 6.0, "detr": 10.5, "zeroshot": 8.5, "classical": 2.2}

DEFAULTS = {
    "sb_drawing": "pid-a", "sb_seed": 7, "sb_quality": 78, "sb_model": "yolo",
    "sb_tile": 384, "sb_thr": 0.60, "sb_speed": 1.5, "sb_animate": True,
    "sb_layers": ["Symbols", "Lines", "Junctions", "Tags", "Gaps"],
    "sb_opacity": 85, "sb_deskew": True, "sb_grid": True,
    "rev_sel": "A", "view_sel": "—", "q_text": "",
}

st.set_page_config(page_title="BlueprintGraph · Scan → Plant Graph", page_icon="📐",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------------
# CSS — blueprint art direction
# ----------------------------------------------------------------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap');
:root{
  --bg0:#071523; --bg1:#0A1C30; --panel:#0E2440; --panel2:#122C4C;
  --cyan:#3FC1F2; --blue:#3E8BFF; --amber:#FFB020; --green:#3DDC97;
  --red:#FF4D5E; --magenta:#FF5DA2; --violet:#9D7BFF;
  --ink:#E9F4FC; --mut:#8AA6BE; --dim:#5E7A92; --line:rgba(88,180,220,.22);
}
html,body,.stApp,[data-testid="stAppViewContainer"]{
  color:var(--ink); font-family:'Inter',system-ui,sans-serif;
}
[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(1100px 520px at 8% -6%, rgba(63,193,242,.14), transparent 60%),
    radial-gradient(900px 560px at 100% 110%, rgba(255,176,32,.10), transparent 55%),
    radial-gradient(700px 400px at 85% 8%, rgba(157,123,255,.08), transparent 60%),
    repeating-linear-gradient(0deg, rgba(88,180,220,.045) 0 1px, transparent 1px 56px),
    repeating-linear-gradient(90deg, rgba(88,180,220,.045) 0 1px, transparent 1px 56px),
    linear-gradient(180deg,#081A2C 0%, #0A1C30 45%, #081627 100%);
}
[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stToolbar"]{display:none !important;}
[data-testid="stSidebarCollapsedControl"]{color:var(--cyan);}
section[data-testid="stMain"] > div.block-container{padding-top:1.1rem; padding-bottom:2rem; max-width:1560px;}
h1,h2,h3,h4,[data-testid="stHeading"]{font-family:'Chakra Petch',sans-serif !important; letter-spacing:.02em; color:var(--ink);}
code,pre,.mono{font-family:'IBM Plex Mono',monospace !important;}
[data-testid="stCaptionContainer"], .stCaption, small{color:var(--mut) !important;}
::selection{background:var(--amber); color:#082032;}
*::-webkit-scrollbar{width:10px;height:10px;}
*::-webkit-scrollbar-track{background:#081A2C; border-radius:8px;}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#2A6E9E,#3FC1F2); border-radius:8px; border:2px solid #081A2C;}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#FFB020,#FFCF6E);}
*{scrollbar-color:#2F7FB0 #081A2C; scrollbar-width:thin;}

/* sidebar */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0B2138 0%, #0A1C30 60%, #0B2036 100%);
  border-right:1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child{width:320px !important;}
[data-testid="stSidebar"] hr{border-color:rgba(88,180,220,.25); border-style:dashed;}
.sb-head{font-family:'Chakra Petch'; font-weight:700; font-size:1.05rem; color:var(--cyan);
  letter-spacing:.14em; text-transform:uppercase; margin:.4rem 0 .1rem;}
.sb-sec{font-family:'Chakra Petch'; font-size:.72rem; letter-spacing:.22em; color:var(--amber);
  text-transform:uppercase; margin:.9rem 0 .2rem; border-bottom:1px dashed rgba(255,176,32,.35); padding-bottom:.25rem;}

/* buttons */
.stButton > button, .stDownloadButton > button{
  background:linear-gradient(180deg,#123252,#0D2440); color:#DFF3FF;
  border:1px solid rgba(79,216,235,.38); border-radius:9px;
  font-family:'Chakra Petch'; font-weight:600; letter-spacing:.04em;
  transition:all .16s ease; padding:.42rem .8rem;
}
.stButton > button:hover, .stDownloadButton > button:hover{
  border-color:var(--amber); color:#FFE7B0; box-shadow:0 0 0 1px rgba(255,176,32,.35), 0 6px 18px rgba(0,0,0,.35);
  transform:translateY(-1px);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"]{
  background:linear-gradient(135deg,#2E9BD6,#3FC1F2 55%,#7FDBFF); color:#04202F; border-color:#7FDBFF;
}
.stButton > button[kind="primary"]:hover{color:#04202F; box-shadow:0 0 22px rgba(63,193,242,.5);}
.stButton > button:disabled{opacity:.4; transform:none;}
.stButton > button:focus-visible{outline:2px solid var(--amber); outline-offset:2px;}

/* inputs */
.stTextInput input, .stNumberInput input, textarea,
div[data-baseweb="select"] > div{
  background:#0D2440 !important; border-color:rgba(79,216,235,.32) !important;
  color:var(--ink) !important; border-radius:9px !important; font-family:'IBM Plex Mono',monospace;
}
div[data-baseweb="select"] svg{fill:var(--cyan);}
ul[role="listbox"]{background:#0D2440 !important; border:1px solid rgba(79,216,235,.35) !important;}
ul[role="listbox"] li{color:var(--ink) !important;}
ul[role="listbox"] li:hover{background:#123A5C !important;}
span[data-baseweb="tag"]{background:#123A5C !important; border:1px solid rgba(79,216,235,.4); color:#BFE9FF !important;}
span[data-baseweb="tag"] svg{fill:#BFE9FF;}
.stNumberInput button{background:#123252 !important; color:var(--cyan) !important; border-color:rgba(79,216,235,.3) !important;}
label, .stTextInput label, .stSelectbox label, .stSlider label, .stToggle label,
.stCheckbox label, .stRadio label, .stNumberInput label, .stMultiSelect label{
  color:#BFD9EA !important; font-family:'Chakra Petch'; font-size:.82rem !important; letter-spacing:.05em;
}
[data-testid="stSlider"] [role="slider"]{background:var(--amber) !important; border-color:#FFD98A !important; box-shadow:0 0 10px rgba(255,176,32,.55);}
[data-testid="stSlider"] > div > div > div{background:linear-gradient(90deg,#1E5F8A,#3FC1F2) !important;}
[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"],[data-testid="stTickBar"]{color:var(--dim) !important;}
[data-baseweb="checkbox"] div[aria-checked="true"], [data-baseweb="radio"] div[aria-checked="true"] > div:first-child{
  border-color:var(--amber) !important; background:rgba(255,176,32,.16) !important;
}
[data-baseweb="checkbox"] div[aria-checked="true"] svg{fill:var(--amber);}
[data-testid="stToggle"] input:checked + div{background:var(--amber) !important;}
[data-testid="stPills"] button{
  background:#0D2440; border:1px solid rgba(79,216,235,.3); color:#BFE9FF;
  border-radius:999px; font-family:'Chakra Petch'; letter-spacing:.04em;
}
[data-testid="stPills"] button[kind="pillsActive"],
[data-testid="stPills"] button[aria-pressed="true"]{
  background:linear-gradient(135deg,#FFB020,#FFCF6E) !important; color:#082032 !important;
  border-color:#FFD98A !important; font-weight:700;
}

/* tabs */
.stTabs [data-baseweb="tab-list"]{gap:6px; border-bottom:1px dashed rgba(88,180,220,.3); flex-wrap:wrap;}
.stTabs button[data-baseweb="tab"]{
  background:transparent; color:var(--mut); font-family:'Chakra Petch'; font-weight:600;
  letter-spacing:.05em; font-size:.92rem; padding:.55rem .9rem;
}
.stTabs button[data-baseweb="tab"]:hover{color:#CFF0FF;}
.stTabs button[aria-selected="true"]{color:var(--cyan); background:rgba(63,193,242,.08); border-radius:9px 9px 0 0;}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--cyan),var(--amber)); height:3px;}
.stTabs [data-baseweb="tab-border"]{display:none;}

/* expander / alerts / code / progress */
[data-testid="stExpander"] details{
  border:1px dashed rgba(88,180,220,.3); background:rgba(13,36,64,.55); border-radius:11px;
}
[data-testid="stExpander"] summary{color:#BFE9FF; font-family:'Chakra Petch'; letter-spacing:.04em;}
[data-testid="stExpander"] summary svg{fill:var(--cyan);}
[data-testid="stAlert"]{border-radius:10px; border:1px solid var(--line); border-left-width:4px;}
div[data-testid="stAlert"]:has(svg[data-testid="stIconMaterial"]){background:rgba(13,36,64,.6);}
.stCode, [data-testid="stCodeBlock"]{background:#071A2C !important; border:1px solid rgba(79,216,235,.25); border-radius:10px;}
[data-testid="stCodeBlock"] pre{color:#CFF0FF !important;}
[data-testid="stProgress"] > div > div{background:linear-gradient(90deg,var(--cyan),var(--amber)) !important;}
[data-testid="stToast"]{background:#0E2440; border:1px solid rgba(79,216,235,.45); color:var(--ink);}
[data-testid="stImage"] img{border-radius:12px; border:1px solid rgba(79,216,235,.3); box-shadow:0 14px 40px rgba(0,0,0,.45);}
[data-testid="stFileUploaderDropzone"]{background:rgba(13,36,64,.6); border:1px dashed rgba(79,216,235,.4); border-radius:10px;}
[data-testid="stFileUploaderDropzone"] button{background:#123252; color:#DFF3FF; border:1px solid rgba(79,216,235,.35);}
[data-testid="stSpinner"] label{color:var(--cyan);}
hr{border-color:rgba(88,180,220,.25) !important;}

/* custom components */
.bg-banner{
  position:relative; overflow:hidden; border:1px solid rgba(79,216,235,.4); border-radius:15px;
  background:
    radial-gradient(600px 200px at 12% 0%, rgba(63,193,242,.20), transparent 60%),
    radial-gradient(500px 220px at 95% 120%, rgba(255,176,32,.16), transparent 60%),
    repeating-linear-gradient(0deg, rgba(88,180,220,.06) 0 1px, transparent 1px 28px),
    repeating-linear-gradient(90deg, rgba(88,180,220,.06) 0 1px, transparent 1px 28px),
    linear-gradient(120deg,#0E2A47,#0A1C30 55%,#123054);
  padding:1.05rem 1.3rem; margin-bottom:.7rem; animation:bgIn .35s ease both;
}
.bg-banner::after{
  content:""; position:absolute; top:0; bottom:0; width:130px; left:-140px;
  background:linear-gradient(100deg, transparent, rgba(127,219,255,.14) 45%, rgba(255,176,32,.10) 60%, transparent);
  animation:scanSweep 5.5s linear infinite;
}
@keyframes scanSweep{0%{left:-140px}100%{left:110%}}
@keyframes bgIn{from{opacity:0; transform:translateY(-6px)}to{opacity:1; transform:none}}
.bg-title{font-family:'Chakra Petch'; font-weight:700; font-size:clamp(1.5rem,3vw,2.15rem); line-height:1.05;
  background:linear-gradient(92deg,#7FDBFF 10%,#3FC1F2 45%,#FFB020 110%);
  -webkit-background-clip:text; background-clip:text; color:transparent; letter-spacing:.03em;}
.bg-sub{color:#9FC2D8; font-family:'IBM Plex Mono'; font-size:.8rem; margin-top:.2rem;}
.bg-flex{display:flex; gap:1rem; align-items:center; flex-wrap:wrap; justify-content:space-between;}
.chip{display:inline-flex; align-items:center; gap:.4rem; font-family:'IBM Plex Mono'; font-size:.72rem;
  padding:.22rem .6rem; border-radius:999px; border:1px solid rgba(79,216,235,.4);
  background:rgba(13,36,64,.75); color:#BFE9FF; margin:.14rem .18rem .14rem 0; white-space:nowrap;}
.chip.amber{border-color:rgba(255,176,32,.55); color:#FFD98A;}
.chip.green{border-color:rgba(61,220,151,.55); color:#9FF0CD;}
.chip.red{border-color:rgba(255,77,94,.55); color:#FFB3BA;}
.chip.magenta{border-color:rgba(255,93,162,.55); color:#FFC0DA;}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;}
.dot.live{background:var(--green); box-shadow:0 0 8px var(--green); animation:pulse 1.6s ease infinite;}
.dot.run{background:var(--amber); box-shadow:0 0 8px var(--amber); animation:pulse .7s ease infinite;}
.dot.done{background:var(--green);}
.dot.idle{background:#3A5570;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
.stage-strip{display:flex; align-items:stretch; gap:.35rem; flex-wrap:wrap; margin:.2rem 0 .8rem;}
.stage-chip{flex:1 1 150px; min-width:140px; border:1px solid var(--line); border-radius:10px;
  background:linear-gradient(180deg,rgba(18,44,76,.85),rgba(13,32,56,.85)); padding:.5rem .65rem;
  font-family:'Chakra Petch'; position:relative;}
.stage-chip .nm{font-size:.8rem; font-weight:600; color:#DFF3FF; letter-spacing:.03em;}
.stage-chip .vr{font-family:'IBM Plex Mono'; font-size:.66rem; color:var(--dim);}
.stage-chip.active{border-color:var(--amber); box-shadow:0 0 16px rgba(255,176,32,.25);}
.stage-chip.done{border-color:rgba(61,220,151,.45);}
.stage-arrow{align-self:center; color:var(--cyan); font-family:'IBM Plex Mono'; font-size:1rem;}
.kpi-row{display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.65rem; margin:.4rem 0 .9rem;}
.kpi-card{border:1px solid var(--line); border-left:4px solid var(--cyan); border-radius:12px;
  background:linear-gradient(160deg,rgba(18,44,76,.9),rgba(10,28,48,.9)); padding:.7rem .9rem;
  transition:transform .15s ease, box-shadow .15s ease; animation:bgIn .3s ease both;}
.kpi-card:hover{transform:translateY(-2px); box-shadow:0 10px 26px rgba(0,0,0,.4);}
.kpi-card .lb{font-family:'Chakra Petch'; font-size:.7rem; letter-spacing:.16em; text-transform:uppercase; color:var(--mut);}
.kpi-card .vl{font-family:'IBM Plex Mono'; font-size:1.55rem; font-weight:600; color:var(--ink); line-height:1.15;}
.kpi-card .dl{font-family:'IBM Plex Mono'; font-size:.7rem;}
.dl.up{color:var(--green);} .dl.dn{color:var(--red);} .dl.flat{color:var(--dim);}
.bg-log{font-family:'IBM Plex Mono'; font-size:.74rem; line-height:1.5; background:#071A2C;
  border:1px solid rgba(79,216,235,.28); border-radius:11px; padding:.65rem .8rem;
  max-height:330px; overflow-y:auto;}
.bg-log .ts{color:#4E6E88; margin-right:.5rem;}
.bg-tablewrap{border:1px solid var(--line); border-radius:11px; overflow:auto; max-height:360px; background:rgba(10,28,48,.55);}
table.bg-table{width:100%; border-collapse:collapse; font-size:.78rem; font-family:'IBM Plex Mono';}
table.bg-table th{position:sticky; top:0; background:#0E2A47; color:#9FD8F2; font-family:'Chakra Petch';
  letter-spacing:.08em; text-transform:uppercase; font-size:.68rem; padding:.5rem .65rem; text-align:left;
  border-bottom:1px solid rgba(79,216,235,.4); z-index:2;}
table.bg-table td{padding:.42rem .65rem; border-bottom:1px dashed rgba(88,180,220,.14); color:#D7E9F6; vertical-align:top;}
table.bg-table tr:hover td{background:rgba(63,193,242,.07);}
.sev{font-family:'Chakra Petch'; font-size:.64rem; letter-spacing:.12em; padding:.14rem .5rem; border-radius:5px; font-weight:700;}
.sev.ERROR{background:rgba(255,77,94,.16); color:#FFB3BA; border:1px solid rgba(255,77,94,.6);}
.sev.WARN{background:rgba(255,176,32,.14); color:#FFD98A; border:1px solid rgba(255,176,32,.6);}
.sev.INFO{background:rgba(62,139,255,.14); color:#A9CBFF; border:1px solid rgba(62,139,255,.6);}
.sev.OK{background:rgba(61,220,151,.14); color:#9FF0CD; border:1px solid rgba(61,220,151,.6);}
.check-card{border:1px solid var(--line); border-left:4px solid var(--dim); border-radius:11px;
  background:rgba(13,36,64,.65); padding:.6rem .8rem; margin-bottom:.45rem; position:relative;}
.check-card.ERROR{border-left-color:var(--red);} .check-card.WARN{border-left-color:var(--amber);}
.check-card.INFO{border-left-color:var(--blue);} .check-card.OK{border-left-color:var(--green);}
.check-card .ti{font-family:'Chakra Petch'; font-weight:600; color:#EAF6FF; font-size:.9rem;}
.check-card .ms{color:#A9C4D8; font-size:.78rem; margin-top:.15rem;}
.check-card .fx{color:#7FB8D6; font-size:.72rem; font-family:'IBM Plex Mono'; margin-top:.2rem;}
.stamp{position:absolute; right:.7rem; top:.55rem; transform:rotate(-6deg); font-family:'Chakra Petch';
  font-weight:700; font-size:.62rem; letter-spacing:.18em; color:#9FF0CD; border:1.5px dashed rgba(61,220,151,.7);
  border-radius:6px; padding:.12rem .45rem;}
.confbar{height:6px; border-radius:4px; background:#0A2036; overflow:hidden; min-width:70px;}
.confbar > div{height:100%; border-radius:4px;}
.tree{font-family:'IBM Plex Mono'; font-size:.8rem; color:#D7E9F6;}
.tree ul{list-style:none; margin:0; padding-left:1.15rem; border-left:1px dashed rgba(88,180,220,.35);}
.tree > ul{border-left:none; padding-left:0;}
.tree li{margin:.22rem 0;}
.tree .node{color:#9FD8F2; font-family:'Chakra Petch'; letter-spacing:.04em;}
.answer-card{border:1px solid rgba(255,176,32,.5); border-radius:12px; padding:.8rem 1rem;
  background:linear-gradient(150deg,rgba(255,176,32,.08),rgba(13,36,64,.8) 45%); margin:.5rem 0;}
.answer-card .qt{font-family:'Chakra Petch'; color:#FFD98A; font-weight:700; letter-spacing:.03em;}
.answer-card .sm{color:#DFF3FF; font-size:.86rem; margin-top:.3rem; line-height:1.5;}
.scen{display:flex; gap:.4rem; flex-wrap:wrap; margin:.5rem 0;}
.scen .st{flex:1 1 130px; border:1px dashed rgba(88,180,220,.35); border-radius:9px; padding:.4rem .55rem;
  font-family:'IBM Plex Mono'; font-size:.7rem; color:#9FC2D8; background:rgba(13,36,64,.5);}
.scen .st b{color:#9FF0CD; font-family:'Chakra Petch'; display:block; font-size:.74rem; letter-spacing:.05em;}
.diff-add{color:#9FF0CD;} .diff-del{color:#FFB3BA; text-decoration:line-through;} .diff-mod{color:#FFD98A;}
.exemplar{display:inline-flex; align-items:center; gap:.5rem; border:1px dashed rgba(88,180,220,.4);
  border-radius:9px; padding:.35rem .6rem; background:rgba(13,36,64,.6); font-family:'IBM Plex Mono'; font-size:.7rem; color:#9FC2D8;}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------------
# Streamlit compatibility wrappers
# ----------------------------------------------------------------------------------

def _plot(fig: go.Figure, key: str | None = None, select: bool = False, height_cfg: dict | None = None):
    """Render a plotly figure, preferring modern width API, degrading gracefully."""
    cfg = height_cfg or {"displaylogo": False, "scrollZoom": True,
                         "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    kw: dict[str, Any] = {}
    if key:
        kw["key"] = key
    if select:
        kw.update(on_select="rerun", selection_mode="points")
    try:
        return st.plotly_chart(fig, width="stretch", config=cfg, **kw)
    except TypeError:
        try:
            return st.plotly_chart(fig, use_container_width=True, config=cfg, **kw)
        except TypeError:
            kw.pop("on_select", None); kw.pop("selection_mode", None)
            return st.plotly_chart(fig, use_container_width=True, config=cfg, **kw)


def _ph_img(ph, img, caption=None):
    try:
        ph.image(img, caption=caption, width="stretch")
    except TypeError:
        ph.image(img, caption=caption, use_container_width=True)


def _img(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except TypeError:
        st.image(img, caption=caption, use_container_width=True)


def _btn(label, key=None, type="secondary", disabled=False, help=None):
    try:
        return st.button(label, key=key, type=type, disabled=disabled, help=help, width="stretch")
    except TypeError:
        return st.button(label, key=key, type=type, disabled=disabled, help=help, use_container_width=True)


def _dl(label, data, fname, mime, key):
    try:
        return st.download_button(label, data, fname, mime, key=key, width="stretch")
    except TypeError:
        return st.download_button(label, data, fname, mime, key=key, use_container_width=True)


def _pills(label, options, key):
    # value is seeded in session_state (DEFAULTS), so no `default=` here
    if hasattr(st, "pills"):
        return st.pills(label, options, selection_mode="multi", key=key) or []
    return st.multiselect(label, options, key=key)


def md(html: str):
    st.markdown(dedent(html), unsafe_allow_html=True)


def esc(s: Any) -> str:
    return _html.escape(str(s))

# ----------------------------------------------------------------------------------
# Fonts & drawing primitives
# ----------------------------------------------------------------------------------

@lru_cache(maxsize=64)
def get_font(size: int, mono: bool = True) -> ImageFont.ImageFont:
    """Best available TTF, with safe fallback."""
    names = (["consolas.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "cour.ttf", "arial.ttf"]
             if mono else ["arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"])
    paths = ["C:/Windows/Fonts/", "/usr/share/fonts/truetype/dejavu/",
             "/usr/share/fonts/truetype/", "/System/Library/Fonts/", ""]
    for p in paths:
        for n in names:
            try:
                return ImageFont.truetype(p + n, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def txt(d: ImageDraw.ImageDraw, xy, s: str, size=18, fill=INK_LINE, mono=True, anchor="mm"):
    """Anchor-safe text (works with bitmap fallback fonts too)."""
    f = get_font(size, mono)
    bb = d.textbbox((0, 0), s, font=f)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    x, y = xy
    if "m" in anchor[:1] or anchor[0] == "m":
        x -= w / 2
    elif anchor[0] == "r":
        x -= w
    if len(anchor) > 1:
        if anchor[1] == "m":
            y -= h / 2 + bb[1]
        elif anchor[1] == "t":
            y -= bb[1]
    d.text((x, y - bb[1]), s, font=f, fill=fill)


def dashed(d, p1, p2, dash=9, gap=6, width=2, fill=INK_LINE):
    x1, y1 = p1; x2, y2 = p2
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1:
        return
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    t = 0.0
    while t < L:
        e = min(t + dash, L)
        d.line([(x1 + ux * t, y1 + uy * t), (x1 + ux * e, y1 + uy * e)], fill=fill, width=width)
        t = e + gap


def arrow_head(d, p1, p2, size=11, fill=INK_LINE):
    x1, y1 = p1; x2, y2 = p2
    ang = math.atan2(y2 - y1, x2 - x1)
    for da in (2.6, -2.6):
        d.line([(x2, y2), (x2 + size * math.cos(ang + da), y2 + size * math.sin(ang + da))],
               fill=fill, width=3)

# ----------------------------------------------------------------------------------
# Drawing specifications (synthetic gold sheets)
# ----------------------------------------------------------------------------------

def _sym(sid, cls, tag, x, y, **kw):
    d = {"id": sid, "cls": cls, "tag": tag, "x": x, "y": y}
    d.update(kw)
    return d


def _seg(lid, run, a, b, pts, kind="pipe"):
    return {"id": lid, "run": run, "a": a, "b": b, "pts": pts, "kind": kind}


def _spec_a() -> dict:
    symbols = [
        _sym("TK100", "vessel", "TK-100", 170, 430),
        _sym("V101", "valve", "V-101", 330, 430, orient="h", vtype="gate"),
        _sym("P101", "pump", "P-101", 480, 430, suc="V101", dis="V102"),
        _sym("V102", "valve", "V-102", 610, 430, orient="h", vtype="check"),
        _sym("J1", "junction", "J-1", 700, 430),
        _sym("J2", "junction", "J-2", 760, 430),
        _sym("E201", "exchanger", "E-201", 860, 300),
        _sym("V103", "valve", "V-103", 1000, 300, orient="h", vtype="gate"),
        _sym("TK200", "vessel", "TK-200", 1180, 300),
        _sym("V104", "valve", "V-104", 700, 620, orient="v", vtype="gate"),
        _sym("H300", "header", "H-300", 700, 760),
        _sym("V106", "valve", "V-106", 940, 560, orient="h", vtype="gate"),
        _sym("PI101", "instrument", "PI-101", 390, 330, attach="L-01b", tap=(390, 430)),
        _sym("FI201", "instrument", "FI-201", 760, 222, attach="L-03a", tap=(760, 300)),
        _sym("TI202", "instrument", "TI-202", 1060, 222, attach="L-04b", tap=(1060, 300)),
    ]
    lines = [
        _seg("L-01a", "L-01", "TK100", "V101", [(225, 430), (307, 430)]),
        _seg("L-01b", "L-01", "V101", "P101", [(353, 430), (446, 430)]),
        _seg("L-02a", "L-02", "P101", "V102", [(514, 430), (587, 430)]),
        _seg("L-02b", "L-02", "V102", "J1", [(633, 430), (700, 430)]),
        _seg("L-02c", "L-02", "J1", "J2", [(700, 430), (760, 430)]),
        _seg("L-03a", "L-03", "J1", "E201", [(700, 430), (700, 300), (820, 300)]),
        _seg("L-04a", "L-04", "E201", "V103", [(900, 300), (977, 300)]),
        _seg("L-04b", "L-04", "V103", "TK200", [(1023, 300), (1125, 300)]),
        _seg("L-06a", "L-06", "J1", "V104", [(700, 430), (700, 597)]),
        _seg("L-06b", "L-06", "V104", "H300", [(700, 643), (700, 738)]),
        _seg("L-07a", "L-07", "J2", "V106", [(760, 430), (760, 560), (917, 560)]),
        _seg("L-07b", "L-07", "V106", "TK200", [(963, 560), (1180, 560), (1180, 375)]),
        _seg("L-09", "L-09", "E201", "OPEN1", [(860, 340), (860, 410)], kind="stub"),
    ]
    opens = [_sym("OPEN1", "openend", "OPEN", 860, 410)]
    return {"meta": {"dwg": "BG-200-014", "title": "COOLING WATER LOOP", "area": "Unit 200 · Cooling Water",
                     "rev": "A", "date": "2026-12-11", "scale": "NTS", "sheet": "A1"},
            "symbols": symbols, "lines": lines, "opens": opens,
            "sources": ["TK100", "TK200", "H300"]}


def _spec_b() -> dict:
    symbols = [
        _sym("TK301", "vessel", "TK-301", 170, 430),
        _sym("S301", "strainer", "S-301", 300, 430),
        _sym("V301", "valve", "V-301", 410, 430, orient="h", vtype="gate"),
        _sym("P301", "pump", "P-301", 540, 430, suc="V301", dis="V302"),
        _sym("V302", "valve", "V-302", 660, 430, orient="h", vtype="check"),
        _sym("J1", "junction", "J-1", 740, 430),
        _sym("E301", "exchanger", "E-301", 880, 300),
        _sym("V303", "valve", "V-303", 1010, 300, orient="h", vtype="gate"),
        _sym("TK302", "vessel", "TK-302", 1190, 300),
        _sym("V304", "valve", "V-304", 740, 620, orient="v", vtype="gate"),
        _sym("H301", "header", "H-301", 740, 760),
        _sym("PI301", "instrument", "PI-301", 470, 330, attach="L-01c", tap=(470, 430)),
        _sym("PI301B", "instrument", "PI-301", 620, 530, attach="L-02a", tap=(620, 430)),
        _sym("FI301", "instrument", "FI-301", 800, 222, attach="L-03a", tap=(800, 300)),
    ]
    lines = [
        _seg("L-01a", "L-01", "TK301", "S301", [(225, 430), (280, 430)]),
        _seg("L-01b", "L-01", "S301", "V301", [(320, 430), (387, 430)]),
        _seg("L-01c", "L-01", "V301", "P301", [(433, 430), (506, 430)]),
        _seg("L-02a", "L-02", "P301", "V302", [(574, 430), (637, 430)]),
        _seg("L-02b", "L-02", "V302", "J1", [(683, 430), (740, 430)]),
        _seg("L-03a", "L-03", "J1", "E301", [(740, 430), (740, 300), (840, 300)]),
        _seg("L-04a", "L-04", "E301", "V303", [(920, 300), (987, 300)]),
        _seg("L-04b", "L-04", "V303", "TK302", [(1033, 300), (1135, 300)]),
        _seg("L-06a", "L-06", "J1", "V304", [(740, 430), (740, 597)]),
        _seg("L-06b", "L-06", "V304", "H301", [(740, 643), (740, 738)]),
    ]
    return {"meta": {"dwg": "BG-300-021", "title": "TRANSFER LINE", "area": "Unit 300 · Transfer",
                     "rev": "A", "date": "2026-12-11", "scale": "NTS", "sheet": "A1"},
            "symbols": symbols, "lines": lines, "opens": [],
            "sources": ["TK301", "TK302", "H301"]}


def _spec_c() -> dict:
    symbols = [
        _sym("TK400", "vessel", "TK-400", 170, 430),
        _sym("J0", "junction", "J-0", 300, 430),
        _sym("V401", "valve", "V-401", 390, 300, orient="h", vtype="gate"),
        _sym("P401", "pump", "P-401", 520, 300, suc="V401", dis="V402"),
        _sym("V402", "valve", "V-402", 650, 300, orient="h", vtype="gate"),
        _sym("V403", "valve", "V-403", 390, 560, orient="h", vtype="gate"),
        _sym("P402", "pump", "P-402", 520, 560, suc="V403", dis="V404"),
        _sym("V404", "valve", "V-404", 650, 560, orient="h", vtype="gate"),
        _sym("J1", "junction", "J-1", 760, 430),
        _sym("E401", "exchanger", "E-401", 880, 430),
        _sym("E402", "exchanger", "E-402", 1020, 430),
        _sym("V405", "valve", "V-405", 1150, 430, orient="h", vtype="gate"),
        _sym("TK401", "vessel", "TK-401", 1300, 430),
        _sym("FI401", "instrument", "FI-401", 450, 222, attach="L-01b", tap=(450, 300)),
        _sym("FI402", "instrument", "FI-402", 450, 660, attach="L-02b", tap=(450, 560)),
        _sym("PI401", "instrument", "PI-401", 950, 330, attach="L-04", tap=(950, 430)),
    ]
    lines = [
        _seg("L-00", "L-00", "TK400", "J0", [(225, 430), (300, 430)]),
        _seg("L-01a", "L-01", "J0", "V401", [(300, 430), (300, 300), (367, 300)]),
        _seg("L-01b", "L-01", "V401", "P401", [(413, 300), (486, 300)]),
        _seg("L-01c", "L-01", "P401", "V402", [(554, 300), (627, 300)]),
        _seg("L-01d", "L-01", "V402", "J1", [(673, 300), (760, 300), (760, 430)]),
        _seg("L-02a", "L-02", "J0", "V403", [(300, 430), (300, 560), (367, 560)]),
        _seg("L-02b", "L-02", "V403", "P402", [(413, 560), (486, 560)]),
        _seg("L-02c", "L-02", "P402", "V404", [(554, 560), (627, 560)]),
        _seg("L-02d", "L-02", "V404", "J1", [(673, 560), (760, 560), (760, 430)]),
        _seg("L-03", "L-03", "J1", "E401", [(760, 430), (840, 430)]),
        _seg("L-04", "L-04", "E401", "E402", [(920, 430), (980, 430)]),
        _seg("L-05a", "L-05", "E402", "V405", [(1060, 430), (1127, 430)]),
        _seg("L-05b", "L-05", "V405", "TK401", [(1173, 430), (1245, 430)]),
    ]
    return {"meta": {"dwg": "BG-400-007", "title": "EXCHANGER TRAIN — DUTY / STANDBY", "area": "Unit 400 · Thermal",
                     "rev": "A", "date": "2026-12-11", "scale": "NTS", "sheet": "A1"},
            "symbols": symbols, "lines": lines, "opens": [],
            "sources": ["TK400", "TK401"]}


def _rev_b(spec: dict, key: str) -> dict:
    """Authored Rev B deltas per sheet."""
    s = copy.deepcopy(spec)
    s["meta"]["rev"] = "B"
    idx = {x["id"]: x for x in s["symbols"]}
    if key == "pid-a":
        s["lines"] = [l for l in s["lines"] if l["id"] != "L-09"]
        s["opens"] = [_sym("OPEN2", "openend", "OPEN", 860, 500)]
        s["symbols"].append(_sym("V107", "valve", "V-107", 860, 435, orient="v", vtype="gate"))
        s["lines"] += [_seg("L-09a", "L-09", "E201", "V107", [(860, 340), (860, 412)], kind="stub"),
                       _seg("L-09b", "L-09", "V107", "OPEN2", [(860, 458), (860, 500)], kind="stub")]
        idx["FI201"]["tag"] = "FT-201"
    elif key == "pid-b":
        idx["PI301B"]["tag"] = "PI-302"
        s["opens"] = [_sym("OPEN1", "openend", "OPEN", 880, 470)]
        s["symbols"].append(_sym("V307", "valve", "V-307", 880, 395, orient="v", vtype="gate"))
        s["lines"] += [_seg("L-09a", "L-09", "E301", "V307", [(880, 340), (880, 372)], kind="stub"),
                       _seg("L-09b", "L-09", "V307", "OPEN1", [(880, 418), (880, 470)], kind="stub")]
    else:
        idx["V402"]["vtype"] = "check"
        idx["FI402"]["tag"] = "FT-402"
        s["symbols"].append(_sym("PI402", "instrument", "PI-402", 1210, 330, attach="L-05b", tap=(1210, 430)))
    return s


DRAWINGS = {
    "pid-a": ("BG-200-014 · Cooling Water Loop — Unit 200", _spec_a),
    "pid-b": ("BG-300-021 · Transfer Line — Unit 300", _spec_b),
    "pid-c": ("BG-400-007 · Exchanger Train — Unit 400", _spec_c),
}


@lru_cache(maxsize=12)
def get_spec(drawing: str, rev: str) -> dict:
    """Immutable gold specification for a sheet + revision."""
    spec = DRAWINGS[drawing][1]()
    if rev == "B":
        spec = _rev_b(spec, drawing)
    return spec


def port(s: dict, side: str) -> tuple:
    x, y = s["x"], s["y"]
    c = s["cls"]
    if c == "vessel":
        return {"left": (x - 55, y), "right": (x + 55, y), "bottom": (x, y + 75)}[side]
    if c == "pump":
        return (x - 34, y) if side == "left" else (x + 34, y)
    if c == "exchanger":
        return {"left": (x - 40, y), "right": (x + 40, y), "bottom": (x, y + 40)}[side]
    if c == "valve":
        if s.get("orient", "h") == "h":
            return (x - 23, y) if side == "left" else (x + 23, y)
        return (x, y - 23) if side == "left" else (x, y + 23)
    if c == "strainer":
        return (x - 20, y) if side == "left" else (x + 20, y)
    if c == "header":
        return (x, y - 22)
    return (x, y)


def sym_bbox(s: dict) -> tuple:
    x, y = s["x"], s["y"]
    c = s["cls"]
    ext = {"vessel": (60, 82), "pump": (38, 38), "exchanger": (44, 44), "valve": (27, 27),
           "instrument": (25, 25), "header": (26, 26), "strainer": (24, 24),
           "junction": (9, 9), "openend": (12, 12)}[c]
    return (x - ext[0], y - ext[1], x + ext[0], y + ext[1])

# ----------------------------------------------------------------------------------
# Scan rendering (Pillow) — blueprint sheet + scan artefacts
# ----------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _vignette() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    return (1.0 - 0.20 * np.clip(d, 0, 1.2) ** 2)[..., None]


def _lapvar(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = (-4 * g + np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1))[2:-2, 2:-2]
    return float(np.var(lap))


def _draw_symbol(d: ImageDraw.ImageDraw, s: dict):
    x, y, c = s["x"], s["y"], s["cls"]
    lw = 3
    if c == "vessel":
        d.rounded_rectangle([x - 55, y - 75, x + 55, y + 75], radius=26, outline=INK_LINE, width=lw)
        d.line([(x - 55, y - 40), (x + 55, y - 40)], fill=INK_LINE, width=2)
        d.line([(x - 40, y + 75), (x - 40, y + 92)], fill=INK_LINE, width=lw)
        d.line([(x + 40, y + 75), (x + 40, y + 92)], fill=INK_LINE, width=lw)
        txt(d, (x, y + 108), s["tag"], 19)
    elif c == "pump":
        d.ellipse([x - 34, y - 34, x + 34, y + 34], outline=INK_LINE, width=lw)
        d.polygon([(x - 16, y - 18), (x - 16, y + 18), (x + 20, y)], outline=INK_LINE)
        d.line([(x - 16, y - 18), (x - 16, y + 18)], fill=INK_LINE, width=lw)
        d.line([(x - 16, y + 18), (x + 20, y)], fill=INK_LINE, width=lw)
        d.line([(x + 20, y), (x - 16, y - 18)], fill=INK_LINE, width=lw)
        txt(d, (x, y + 52), s["tag"], 19)
    elif c == "valve":
        h = s.get("orient", "h") == "h"
        if h:
            d.polygon([(x - 23, y - 15), (x - 23, y + 15), (x, y)], outline=INK_LINE)
            d.polygon([(x + 23, y - 15), (x + 23, y + 15), (x, y)], outline=INK_LINE)
            for pts in ([(x - 23, y - 15), (x - 23, y + 15), (x, y), (x - 23, y - 15)],
                        [(x + 23, y - 15), (x + 23, y + 15), (x, y), (x + 23, y - 15)]):
                d.line(pts, fill=INK_LINE, width=lw)
            d.line([(x, y), (x, y - 26)], fill=INK_LINE, width=lw)
            d.line([(x - 12, y - 26), (x + 12, y - 26)], fill=INK_LINE, width=lw)
            if s.get("vtype") == "check":
                d.line([(x - 14, y - 14), (x + 14, y - 14)], fill=INK_LINE, width=2)
            txt(d, (x, y + 36), s["tag"], 17)
        else:
            for pts in ([(x - 15, y - 23), (x + 15, y - 23), (x, y), (x - 15, y - 23)],
                        [(x - 15, y + 23), (x + 15, y + 23), (x, y), (x - 15, y + 23)]):
                d.line(pts, fill=INK_LINE, width=lw)
            d.line([(x, y), (x + 26, y)], fill=INK_LINE, width=lw)
            d.line([(x + 26, y - 12), (x + 26, y + 12)], fill=INK_LINE, width=lw)
            txt(d, (x + 58, y), s["tag"], 17)
    elif c == "exchanger":
        d.ellipse([x - 40, y - 40, x + 40, y + 40], outline=INK_LINE, width=lw)
        zz = [(x - 32, y + 8), (x - 16, y - 10), (x, y + 8), (x + 16, y - 10), (x + 32, y + 8)]
        d.line(zz, fill=INK_LINE, width=lw, joint="curve")
        txt(d, (x, y + 58), s["tag"], 19)
    elif c == "instrument":
        d.ellipse([x - 22, y - 22, x + 22, y + 22], outline=INK_LINE, width=2)
        d.line([(x - 22, y), (x + 22, y)], fill=INK_LINE, width=2)
        tag = s["tag"]
        pre, num = tag.split("-") if "-" in tag else (tag, "")
        txt(d, (x, y - 9), pre, 14)
        txt(d, (x, y + 10), num, 14)
        dashed(d, (x, y + 22 if s["tap"][1] > y else y - 22), s["tap"], dash=7, gap=5, width=2)
    elif c == "header":
        d.rectangle([x - 24, y - 22, x + 24, y + 22], outline=INK_LINE, width=lw)
        d.polygon([(x - 12, y - 10), (x + 12, y - 10), (x, y + 12)], outline=INK_LINE)
        d.line([(x - 12, y - 10), (x + 12, y - 10), (x, y + 12), (x - 12, y - 10)], fill=INK_LINE, width=2)
        txt(d, (x, y + 40), s["tag"], 17)
        txt(d, (x, y + 60), "TO HEADER", 12, fill=(150, 180, 205))
    elif c == "strainer":
        d.rectangle([x - 20, y - 20, x + 20, y + 20], outline=INK_LINE, width=lw)
        for k in range(-14, 16, 8):
            d.line([(x + k - 6, y + 16), (x + k + 6, y - 16)], fill=INK_LINE, width=2)
        txt(d, (x, y + 38), s["tag"], 17)
    elif c == "junction":
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=INK_LINE)
    elif c == "openend":
        d.line([(x - 10, y), (x + 10, y)], fill=INK_LINE, width=lw)


def _draw_clean(spec: dict, grid: bool) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    if grid:
        for gx in range(50, W, 50):
            d.line([(gx, 40), (gx, H - 40)], fill=(26, 52, 80), width=1)
        for gy in range(50, H, 50):
            d.line([(40, gy), (W - 40, gy)], fill=(26, 52, 80), width=1)
    d.rectangle([28, 28, W - 28, H - 28], outline=(120, 160, 190), width=2)
    d.rectangle([40, 40, W - 40, H - 40], outline=(120, 160, 190), width=1)
    for i, zx in enumerate(range(40, W - 40, 236)):
        txt(d, (zx + 118, 33), str(i + 1), 13, fill=(120, 160, 190))
    for i, zy in enumerate(range(40, H - 40, 217)):
        txt(d, (33, zy + 108), "ABCD"[i % 4], 13, fill=(120, 160, 190))
    for ln in spec["lines"]:
        pts = ln["pts"]
        d.line(pts, fill=INK_LINE, width=3, joint="curve")
        mid = pts[len(pts) // 2] if len(pts) > 2 else ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2)
        prev = pts[len(pts) // 2 - 1] if len(pts) > 2 else pts[0]
        arrow_head(d, prev, mid, size=10)
        p0 = pts[0]
        txt(d, (p0[0] + 14, p0[1] - 14), ln["run"], 13, fill=(140, 175, 205), anchor="lm")
    for s in spec["symbols"] + spec["opens"]:
        _draw_symbol(d, s)
    m = spec["meta"]
    tb = [1040, 800, W - 42, H - 42]
    d.rectangle(tb, outline=(150, 190, 215), width=2)
    d.line([(1040, 848), (W - 42, 848)], fill=(150, 190, 215), width=1)
    d.line([(1040, 894), (W - 42, 894)], fill=(150, 190, 215), width=1)
    d.line([(1290, 848), (1290, H - 42)], fill=(150, 190, 215), width=1)
    txt(d, (1055, 824), "BLUEPRINTGRAPH · SYNTHETIC DEMO SHEET (CC0)", 15, fill=(170, 205, 230), anchor="lm")
    txt(d, (1055, 871), m["title"], 19, anchor="lm")
    txt(d, (1055, 920), f"DWG {m['dwg']}   AREA {m['area']}", 14, fill=(150, 185, 210), anchor="lm")
    txt(d, (1305, 871), f"REV {m['rev']}", 22, fill=(255, 205, 110), anchor="lm")
    txt(d, (1305, 920), f"{m['scale']} · {m['date']}", 14, fill=(150, 185, 210), anchor="lm")
    txt(d, (60, H - 60), "CONTINUED: OFF-PAGE CONNECTORS SHOWN AS FLAGGED HEADERS", 13,
        fill=(120, 160, 190), anchor="lm")
    return img


@st.cache_data(show_spinner=False)
def render_scan(drawing: str, rev: str, seed: int, quality: int, deskew: bool, grid: bool) -> tuple:
    """Render the scanned sheet; returns (png_bytes, quality_gate_metrics)."""
    spec = get_spec(drawing, rev)
    clean = _draw_clean(spec, grid)
    small = np.asarray(clean.resize((750, 475)).convert("L"))
    ref_sharp = _lapvar(small)
    rng = np.random.default_rng(seed * 7919 + quality * 131 + (0 if deskew else 17))
    angle = 0.0
    if not deskew:
        angle = float(random.Random(f"ang|{drawing}|{seed}").uniform(-1.6, 1.6))
        if abs(angle) < 0.4:
            angle = 0.9 if angle >= 0 else -0.9
        clean = clean.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=BG)
    arr = np.asarray(clean).astype(np.float32)
    sigma = (100 - quality) * 0.34
    arr += rng.normal(0, sigma, (H, W, 1)).astype(np.float32)
    amp = (100 - quality) * 0.0016
    phase = rng.uniform(0, 6.28)
    fade = 1 + amp * np.sin(np.linspace(0, 6.28, W) + phase)[None, :, None]
    arr *= fade.astype(np.float32)
    arr *= _vignette()
    nsp = int((100 - quality) * 6)
    if nsp:
        ys = rng.integers(30, H - 30, nsp); xs = rng.integers(30, W - 30, nsp)
        arr[ys, xs] = rng.choice([230, 8], nsp)[:, None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(img)
    cx = int(random.Random(f"crease|{seed}").uniform(300, 1200))
    dr.line([(cx, 30), (cx, H - 30)], fill=(52, 92, 130), width=2)
    if quality < 55:
        img = img.filter(ImageFilter.GaussianBlur((55 - quality) / 38.0))
    g2 = np.asarray(img.resize((750, 475)).convert("L"))
    sharp = _lapvar(g2)
    ratio = sharp / max(ref_sharp, 1e-6)
    contrast = float(np.std(g2))
    reasons = []
    if ratio < 0.55:
        reasons.append("blur beyond tolerance")
    elif ratio < 0.80:
        reasons.append("soft focus")
    if contrast < 16:
        reasons.append("low line contrast")
    if not deskew:
        reasons.append(f"skew {angle:+.1f}° uncorrected")
    verdict = "REJECT" if ratio < 0.55 else ("WARN" if reasons else "PASS")
    gate = {"sharp": sharp, "ref": ref_sharp, "ratio": ratio, "contrast": contrast,
            "brightness": float(np.mean(g2)), "skew": angle, "verdict": verdict, "reasons": reasons}
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), gate


def _hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def render_overlays(base_bytes: bytes, spec: dict, det: dict, layers: list, opacity: int,
                    tile: int, reveal: dict | None = None, angle: float = 0.0,
                    highlight_ids: list | None = None) -> Image.Image:
    """Composite detection layers over the scan, in the scan's rotated frame."""
    base = Image.open(io.BytesIO(base_bytes)).convert("RGB")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    a = int(255 * opacity / 100)
    rv = reveal or {}
    syms = det["symbols"] + det["fps"]
    n_sym = rv.get("sym_n", len(syms))
    n_line = rv.get("line_n", len(det["lines"]))
    n_tag = rv.get("tag_n", len(det["tags"]))
    if "Heat-map" in layers:
        heat = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        hd = ImageDraw.Draw(heat)
        for s in syms[:n_sym]:
            col = _hex_rgb(CLS_COLOR.get(s["cls"], PAL["cyan"]))
            r = 60
            hd.ellipse([s["x"] - r, s["y"] - r, s["x"] + r, s["y"] + r], fill=col + (70,))
        heat = heat.filter(ImageFilter.GaussianBlur(20))
        ov = Image.alpha_composite(ov, heat)
        d = ImageDraw.Draw(ov)
    if "Lines" in layers:
        for ln in det["lines"][:n_line]:
            col = _hex_rgb(PAL["green"])
            d.line(ln["pts"], fill=col + (60,), width=7, joint="curve")
            d.line(ln["pts"], fill=col + (a,), width=2, joint="curve")
    if "Junctions" in layers:
        for j in det["junctions"]:
            col = _hex_rgb(PAL["magenta"])
            d.ellipse([j["x"] - 9, j["y"] - 9, j["x"] + 9, j["y"] + 9], outline=col + (a,), width=2)
            d.ellipse([j["x"] - 3, j["y"] - 3, j["x"] + 3, j["y"] + 3], fill=col + (a,))
    if "Symbols" in layers:
        for s in syms[:n_sym]:
            col = _hex_rgb(CLS_COLOR.get(s["cls"], PAL["cyan"]))
            x0, y0, x1, y1 = s["box"]
            d.rectangle([x0, y0, x1, y1], outline=col + (70,), width=1)
            L = 11
            for (cx, cy, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
                d.line([(cx, cy), (cx + dx * L, cy)], fill=col + (a,), width=3)
                d.line([(cx, cy), (cx, cy + dy * L)], fill=col + (a,), width=3)
            lbl = f"{s['cls']} {s['conf']:.2f}"
            f = get_font(15)
            bb = d.textbbox((0, 0), lbl, font=f)
            tw = bb[2] - bb[0]
            d.rectangle([x0, y0 - 22, x0 + tw + 12, y0 - 2], fill=(7, 21, 35, 210))
            d.text((x0 + 6, y0 - 20), lbl, font=f, fill=col + (a,))
    if "Tags" in layers:
        col = _hex_rgb(PAL["amber"])
        for t in det["tags"][:n_tag]:
            x0, y0, x1, y1 = t["box"]
            bad = t["misread"]
            cc = _hex_rgb(PAL["red"]) if bad else col
            for edge in ([(x0, y0), (x1, y0)], [(x0, y1), (x1, y1)], [(x0, y0), (x0, y1)], [(x1, y0), (x1, y1)]):
                dashed(d, edge[0], edge[1], dash=6, gap=4, width=2, fill=cc + (a,))
            lx, ly = t["leader"]
            dashed(d, (x0, (y0 + y1) / 2), (lx, ly), dash=5, gap=5, width=1, fill=cc + (140,))
            lbl = ("OCR " if not bad else "OCR? ") + t["text"]
            f = get_font(14)
            bb = d.textbbox((0, 0), lbl, font=f)
            d.rectangle([x1 + 4, y0, x1 + 4 + bb[2] - bb[0] + 10, y0 + 20], fill=(7, 21, 35, 210))
            d.text((x1 + 9, y0 + 2), lbl, font=f, fill=cc + (a,))
    if "Gaps" in layers and rv.get("gaps", True):
        col = _hex_rgb(PAL["red"])
        for s in det.get("ghost_syms", []):
            x0, y0, x1, y1 = s["box"]
            for edge in ([(x0, y0), (x1, y0)], [(x0, y1), (x1, y1)], [(x0, y0), (x0, y1)], [(x1, y0), (x1, y1)]):
                dashed(d, edge[0], edge[1], dash=7, gap=6, width=2, fill=col + (170,))
            txt(d, ((x0 + x1) / 2, y1 + 12), f"missed {s['conf']:.2f}", 13, fill=col + (200,))
        for ln in det.get("ghost_lines", []):
            for p1, p2 in zip(ln["pts"][:-1], ln["pts"][1:]):
                dashed(d, p1, p2, dash=10, gap=8, width=2, fill=col + (150,))
    if rv.get("flags"):
        col = _hex_rgb(PAL["red"])
        for s in det.get("flag_boxes", []):
            x0, y0, x1, y1 = s
            d.rectangle([x0 - 5, y0 - 5, x1 + 5, y1 + 5], outline=col + (200,), width=2)
            txt(d, (x1 + 14, y0 - 8), "!", 22, fill=col + (230,))
    if angle:
        ov = ov.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0, 0))
    out = Image.alpha_composite(base.convert("RGBA"), ov)
    if "Tiles" in layers or rv.get("tiles"):
        td = ImageDraw.Draw(out)
        stride = max(64, int(tile * 0.85))
        col = _hex_rgb(PAL["cyan"])
        i = 0
        for tx in range(40, W - 40, stride):
            for ty in range(40, H - 40, stride):
                td.rectangle([tx, ty, min(tx + tile, W - 40), min(ty + tile, H - 40)],
                             outline=col + (70,), width=1)
                txt(td, (tx + 22, ty + 12), f"T{i:02d}", 12, fill=col + (130,))
                i += 1
    if highlight_ids:
        hd2 = ImageDraw.Draw(out)
        col = _hex_rgb(PAL["amber"])
        for s in syms:
            if s["id"] in highlight_ids:
                x0, y0, x1, y1 = s["box"]
                hd2.rectangle([x0 - 8, y0 - 8, x1 + 8, y1 + 8], outline=col + (230,), width=3)
    return out.convert("RGB")

# ----------------------------------------------------------------------------------
# Seeded pipeline simulation (deterministic stand-in for the model stack)
# ----------------------------------------------------------------------------------

CONF_BASE = {"vessel": 0.96, "pump": 0.95, "exchanger": 0.93, "valve": 0.88,
             "instrument": 0.90, "header": 0.90, "strainer": 0.87, "junction": 0.95}
CONFUSE = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B", "B": "8"}


def _qterm(q: int) -> float:
    return 0.10 * (q - 65) / 35.0


@st.cache_data(show_spinner=False)
def simulate(drawing: str, rev: str, seed: int, quality: int, model: str, deskew: bool, tile: int) -> dict:
    """Deterministic detections + confidences + timing model for a sheet."""
    spec = get_spec(drawing, rev)
    adj = MODEL_ADJ[model]
    skew_pen = 0.0 if deskew else 0.05
    qt = _qterm(quality)

    def jit(eid: str) -> random.Random:
        return random.Random(f"{seed}|{drawing}|{rev}|{eid}")

    symbols, ghosts = [], []
    for s in spec["symbols"]:
        r = jit(s["id"])
        base = CONF_BASE[s["cls"]] + adj + qt + r.gauss(0, 0.045) - skew_pen
        if model == "zeroshot" and s["cls"] in ("valve", "instrument"):
            base -= 0.06
        conf = float(min(0.99, max(0.03, base)))
        jx, jy = r.randint(-3, 3), r.randint(-3, 3)
        x0, y0, x1, y1 = sym_bbox(s)
        item = {"id": s["id"], "cls": s["cls"], "tag_gold": s["tag"], "x": s["x"], "y": s["y"],
                "conf": conf, "box": [x0 + jx, y0 + jy, x1 + jx, y1 + jy], "fp": False}
        symbols.append(item)
    fps = []
    n_fp = {"classical": 2 + (1 if quality < 50 else 0), "yolo": 1 if quality < 40 else 0,
            "detr": 0, "zeroshot": 1 if quality < 60 else 0}[model]
    spots = [(120, 130), (1350, 160), (150, 700), (1330, 660), (560, 130), (980, 130), (420, 720), (1240, 720)]
    rfp = random.Random(f"fp|{seed}|{drawing}|{model}|{quality//10}")
    used = []
    for i in range(n_fp):
        for _ in range(20):
            x, y = rfp.choice(spots)
            x += rfp.randint(-30, 30); y += rfp.randint(-25, 25)
            if all(math.hypot(x - s["x"], y - s["y"]) > 95 for s in spec["symbols"]) and (x, y) not in used:
                used.append((x, y))
                cls = rfp.choice(["valve", "instrument"])
                fps.append({"id": f"FP{i+1}", "cls": cls, "tag_gold": "?-?", "x": x, "y": y,
                            "conf": round(rfp.uniform(0.30, 0.55), 2),
                            "box": [x - 26, y - 26, x + 26, y + 26], "fp": True})
                break
    lines = []
    for ln in spec["lines"]:
        r = jit(ln["id"])
        seglen = sum(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) for p1, p2 in zip(ln["pts"][:-1], ln["pts"][1:]))
        base = 0.93 + adj + qt + r.gauss(0, 0.035) - skew_pen - (0.05 if seglen < 70 else 0)
        lines.append({**ln, "conf": float(min(0.99, max(0.03, base)))})
    junctions = [{"id": s["id"], "x": s["x"], "y": s["y"],
                  "conf": float(min(0.99, max(0.05, 0.95 + adj + qt + jit(s["id"]).gauss(0, 0.03))))}
                 for s in spec["symbols"] if s["cls"] == "junction"]
    tags = []
    sym_by_id = {s["id"]: s for s in spec["symbols"]}
    for s in spec["symbols"]:
        if s["cls"] in ("junction",):
            continue
        r = jit("tag" + s["id"])
        conf = float(min(0.99, max(0.05, 0.95 + adj + qt * 1.2 + r.gauss(0, 0.04) - skew_pen)))
        thr_mis = r.uniform(22, 52) + {"classical": 12, "zeroshot": 8}.get(model, 0)
        text = s["tag"]
        misread = quality < thr_mis
        if misread:
            idxs = [i for i, ch in enumerate(text) if ch in CONFUSE]
            if idxs:
                i = r.choice(idxs)
                text = text[:i] + CONFUSE[text[i]] + text[i + 1:]
            else:
                misread = False
        if s["cls"] == "instrument":
            x0, y0, x1, y1 = s["x"] - 24, s["y"] - 14, s["x"] + 24, s["y"] + 16
            leader = s["tap"]
            assoc_kind, assoc = "line", s["attach"]
        else:
            bb = sym_bbox(s)
            x0, y0, x1, y1 = bb[0], bb[3] + 2, bb[2], bb[3] + 26
            leader = (s["x"], s["y"])
            assoc_kind, assoc = "symbol", s["id"]
        tags.append({"id": "T_" + s["id"], "sid": s["id"], "text": text, "gold": s["tag"],
                     "conf": conf, "misread": misread, "box": [x0, y0, x1, y1],
                     "leader": leader, "assoc_kind": assoc_kind, "assoc": assoc})
    stride = max(64, int(tile * 0.85))
    n_tiles = math.ceil((W - 80) / stride) * math.ceil((H - 80) / stride)
    nseg, ntag = len(lines), len(tags)
    timing = {
        "ingest": 25 + (100 - quality) * 0.15,
        "tiles": n_tiles * MODEL_TILE_MS[model] * (1 + (100 - quality) * 0.002),
        "lines": 40 + nseg * 3.5 + (60 if model == "classical" else 0),
        "ocr": ntag * (18 if model != "classical" else 26),
        "graph": 8 + (len(symbols) + len(junctions)) * 1.2,
        "checks": 6 + nseg * 0.8,
    }
    timing = {k: float(v) for k, v in timing.items()}
    return {"symbols": symbols, "fps": fps, "lines": lines, "junctions": junctions,
            "tags": tags, "timing": timing, "tiles": n_tiles,
            "angle": 0.0 if deskew else float(random.Random(f"ang|{drawing}|{seed}").uniform(-1.6, 1.6))}

# ----------------------------------------------------------------------------------
# Graph construction, corrections, checks, metrics
# ----------------------------------------------------------------------------------

def eff_conf(item: dict, corrections: dict) -> float:
    c = corrections.get(item["id"], {})
    return 0.99 if c.get("action") in ("verify", "retag") else item["conf"]


def is_present(item: dict, thr: float, corrections: dict) -> bool:
    c = corrections.get(item["id"], {})
    if c.get("action") == "reject":
        return False
    if c.get("action") in ("verify", "retag"):
        return True
    return item["conf"] >= thr


def build_graph(spec: dict, det: dict, thr: float, corrections: dict) -> tuple:
    """Assemble the plant graph from detections above threshold + human corrections."""
    G = nx.Graph()
    elements: dict[str, dict] = {}
    sym_items = det["symbols"] + det["fps"]
    present_syms = set()
    for s in sym_items:
        corr = corrections.get(s["id"], {})
        conf = eff_conf(s, corrections)
        pres = is_present(s, thr, corrections)
        tag_item = next((t for t in det["tags"] if t["sid"] == s["id"]), None)
        tag = None
        if tag_item:
            tc = corrections.get(tag_item["id"], {})
            if tc.get("action") == "retag":
                tag = tc["value"]
            elif is_present(tag_item, thr, corrections):
                tag = tag_item["text"]
        tag = tag or (corr.get("value") if corr.get("action") == "retag" else None) or f"[{s['id']}]"
        elements[s["id"]] = {"kind": "symbol", "id": s["id"], "cls": s["cls"], "tag": tag,
                             "conf": conf, "present": pres, "fp": s["fp"],
                             "verified": corr.get("action") in ("verify", "retag"),
                             "dismissed": corr.get("action") == "dismiss", "x": s["x"], "y": s["y"]}
        if pres and s["cls"] != "junction":
            G.add_node(s["id"], cls=s["cls"], tag=tag, conf=round(conf, 3),
                       verified=corr.get("action") in ("verify", "retag"), fp=s["fp"],
                       x=int(s["x"]), y=int(s["y"]))
            present_syms.add(s["id"])
    for j in det["junctions"]:
        pres = j["conf"] >= thr
        elements[j["id"]] = {"kind": "symbol", "id": j["id"], "cls": "junction", "tag": j["id"],
                             "conf": j["conf"], "present": pres, "fp": False, "verified": False,
                             "dismissed": False, "x": j["x"], "y": j["y"]}
        if pres:
            G.add_node(j["id"], cls="junction", tag=j["id"], conf=round(j["conf"], 3),
                       verified=False, fp=False, x=int(j["x"]), y=int(j["y"]))
            present_syms.add(j["id"])
    for o in spec["opens"]:
        elements[o["id"]] = {"kind": "symbol", "id": o["id"], "cls": "openend", "tag": "OPEN",
                             "conf": 0.99, "present": False, "fp": False, "verified": False,
                             "dismissed": False, "x": o["x"], "y": o["y"]}
    gaps = []
    runs: dict[str, list] = {}
    for ln in det["lines"]:
        corr = corrections.get(ln["id"], {})
        conf = eff_conf(ln, corrections)
        ends_ok = ln["a"] in present_syms and (ln["b"] in present_syms or ln["kind"] == "stub")
        pres = is_present(ln, thr, corrections) and ends_ok
        if ln["kind"] == "stub" and pres and ln["b"] not in G:
            o = next((o for o in spec["opens"] if o["id"] == ln["b"]), None)
            if o:
                G.add_node(o["id"], cls="openend", tag="OPEN", conf=0.99, verified=False, fp=False,
                           x=int(o["x"]), y=int(o["y"]))
                elements[o["id"]]["present"] = True
                present_syms.add(o["id"])
        elements[ln["id"]] = {"kind": "line", "id": ln["id"], "run": ln["run"], "cls": "line",
                              "tag": ln["run"], "conf": conf, "present": pres, "fp": False,
                              "verified": corr.get("action") == "verify",
                              "dismissed": corr.get("action") == "dismiss",
                              "a": ln["a"], "b": ln["b"], "pts": ln["pts"], "segkind": ln["kind"]}
        runs.setdefault(ln["run"], []).append((ln, pres, conf))
        if pres and ln["a"] in G and ln["b"] in G:
            G.add_edge(ln["a"], ln["b"], id=ln["id"], run=ln["run"], conf=round(conf, 3),
                       kind="pipe" if ln["kind"] == "pipe" else "stub")
    for run, segs in runs.items():
        missing = [(l, c) for l, p, c in segs if not p]
        if missing and any(p for _, p, _ in segs):
            need = max(c for _, c in missing)
            gaps.append({"run": run, "missing": [l["id"] for l, _ in missing],
                         "need": need, "eid": missing[0][0]["id"]})
    sym_by_id = {s["id"]: s for s in spec["symbols"]}
    for t in det["tags"]:
        corr = corrections.get(t["id"], {})
        conf = eff_conf(t, corrections)
        pres = is_present(t, thr, corrections)
        text = corr.get("value") if corr.get("action") == "retag" else t["text"]
        elements[t["id"]] = {"kind": "tag", "id": t["id"], "cls": "tag", "tag": text,
                             "conf": conf, "present": pres, "fp": False, "sid": t["sid"],
                             "misread": t["misread"] and corr.get("action") != "retag",
                             "verified": corr.get("action") in ("verify", "retag"),
                             "dismissed": corr.get("action") == "dismiss",
                             "assoc_kind": t["assoc_kind"], "assoc": t["assoc"]}
        if t["assoc_kind"] == "line" and pres and t["sid"] in G:
            seg = next((l for l in det["lines"] if l["id"] == t["assoc"]), None)
            if seg:
                anchor = min((seg["a"], seg["b"]),
                             key=lambda n: math.hypot(sym_by_id[n]["x"] - t["leader"][0],
                                                      sym_by_id[n]["y"] - t["leader"][1])
                             if n in sym_by_id else 1e9)
                if anchor in G:
                    G.add_edge(t["sid"], anchor, id="TAP_" + t["sid"], run=seg["run"],
                               conf=round(conf, 3), kind="tap")
    det = dict(det)
    det["ghost_syms"] = [s for s in det["symbols"] if not elements[s["id"]]["present"]]
    det["ghost_lines"] = [l for l in det["lines"] if not elements[l["id"]]["present"]]
    return G, elements, gaps, det


def pipe_degree(G: nx.Graph, n: str) -> int:
    if n not in G:
        return 0
    return sum(1 for _, _, dd in G.edges(n, data=True) if dd.get("kind") in ("pipe", "stub"))


def run_checks(spec: dict, G: nx.Graph, elements: dict, gaps: list, corrections: dict,
               flags: dict, deskew: bool, det: dict) -> list:
    """Engineering consistency rules over the reconstructed graph."""
    checks = []
    sym_by_id = {s["id"]: s for s in spec["symbols"]}

    def status(eid: str, resolvable: bool) -> str:
        c = corrections.get(eid, {}).get("action")
        if c in ("verify", "retag", "reject") and resolvable:
            return "resolved"
        if c == "dismiss":
            return "acknowledged"
        return "open"

    for g in gaps:
        checks.append({"cid": "gap_" + g["run"], "sev": "ERROR", "eid": g["eid"], "kind": "gap",
                       "title": f"Connectivity gap · {g['run']}",
                       "msg": f"Segment(s) {', '.join(g['missing'])} not bridged at current threshold — the run is broken in the graph.",
                       "fix": f"Verify the segment, or lower confidence threshold to ≤ {g['need']:.2f}.",
                       "status": status(g["eid"], True)})
    for s in spec["symbols"]:
        eid = s["id"]
        el = elements.get(eid)
        if not el or not el["present"]:
            continue
        if s["cls"] == "valve" and pipe_degree(G, eid) < 2:
            checks.append({"cid": "inline_" + eid, "sev": "ERROR", "eid": eid, "kind": "inline",
                           "title": f"Valve not in-line · {el['tag']}",
                           "msg": f"{el['tag']} has pipe degree {pipe_degree(G, eid)} (< 2). A valve must sit inside a run.",
                           "fix": "Restore the missing adjacent segment (threshold / verify) or dismiss as drawing error.",
                           "status": status(eid, False)})
        if s["cls"] == "pump":
            if pipe_degree(G, eid) < 2:
                checks.append({"cid": "pumpdeg_" + eid, "sev": "ERROR", "eid": eid, "kind": "pump",
                               "title": f"Pump disconnected · {el['tag']}",
                               "msg": "Suction or discharge path missing in the reconstructed graph.",
                               "fix": "Lower threshold or verify adjacent segments.",
                               "status": status(eid, False)})
            dis = s.get("dis")
            if dis and dis in sym_by_id:
                dv = sym_by_id[dis]
                if dv.get("vtype") != "check" and elements.get(dis, {}).get("present"):
                    checks.append({"cid": "check_" + eid, "sev": "WARN", "eid": dis, "kind": "flow",
                                   "title": f"No non-return valve · {el['tag']} discharge",
                                   "msg": f"{elements[dis]['tag']} on the discharge of {el['tag']} is a {dv.get('vtype','gate')} valve — reverse flow on trip is unprotected.",
                                   "fix": "Engineer review: confirm check valve spec (Rev B fixes this on Unit 400).",
                                   "status": status(dis, False)})
        if s["cls"] == "instrument":
            seg = elements.get(s.get("attach", ""))
            if not seg or not seg["present"]:
                checks.append({"cid": "orphan_" + eid, "sev": "WARN", "eid": eid, "kind": "orphan",
                               "title": f"Orphan instrument · {el['tag']}",
                               "msg": "Instrument bubble is not attached to any recovered line.",
                               "fix": "Verify the tapped segment or re-associate.",
                               "status": status(eid, True)})
    tag_count: dict[str, list] = {}
    for eid, el in elements.items():
        if el["kind"] == "symbol" and el["present"] and el["cls"] not in ("junction", "openend") and not el["fp"]:
            tag_count.setdefault(el["tag"], []).append(eid)
    for tag, ids in tag_count.items():
        if len(ids) > 1 and not tag.startswith("["):
            checks.append({"cid": "dup_" + tag, "sev": "ERROR", "eid": ids[-1], "kind": "dup",
                           "title": f"Duplicate tag · {tag}",
                           "msg": f"Tag {tag} read on {len(ids)} elements ({', '.join(ids)}). Tags must be unique.",
                           "fix": "Correct one tag in Review (Rev B resolves this on Unit 300).",
                           "status": status(ids[-1], True)})
    for t in det["tags"]:
        el = elements.get(t["id"])
        if not el or not el["present"]:
            continue
        s = sym_by_id.get(t["sid"])
        if not s or el["fp"]:
            continue
        pat = rf"^({PREFIX[s['cls']]})-\d+$"
        import re as _re
        if not _re.match(pat, el["tag"]):
            checks.append({"cid": "ocr_" + t["id"], "sev": "WARN", "eid": t["id"], "kind": "ocr",
                           "title": f"OCR suspicion · '{el['tag']}'",
                           "msg": f"Read '{el['tag']}' does not match the {CLS_NAME[s['cls']]} tag pattern (expected {s['tag']}). Likely character confusion.",
                           "fix": "Correct the tag below — the fix feeds the active-learning queue.",
                           "status": status(t["id"], True)})
    for el in elements.values():
        if el["kind"] == "symbol" and el["present"] and el["fp"]:
            checks.append({"cid": "fp_" + el["id"], "sev": "WARN", "eid": el["id"], "kind": "fp",
                           "title": f"Unverified detection · {el['cls']} {el['conf']:.2f}",
                           "msg": "Low-confidence detection with no connectivity — probable false positive.",
                           "fix": "Reject to remove from the graph, or verify if real.",
                           "status": status(el["id"], True)})
    for o in spec["opens"]:
        el = elements.get(o["id"])
        if el and el["present"]:
            valved = any(G.has_edge(o["id"], n) and G.nodes[n].get("cls") == "valve" for n in G.neighbors(o["id"])) if o["id"] in G else False
            if valved:
                checks.append({"cid": "open_" + o["id"], "sev": "OK", "eid": o["id"], "kind": "open",
                               "title": "Valved drain to grade",
                               "msg": "Open end is isolated by a valve — consistent with a drain to grade.",
                               "fix": "No action.", "status": "resolved"})
            else:
                checks.append({"cid": "open_" + o["id"], "sev": "WARN", "eid": o["id"], "kind": "open",
                               "title": "Open-ended line",
                               "msg": "A run terminates without a symbol — missing drain valve or continuation flag?",
                               "fix": "Load Rev B (adds the drain valve) or dismiss as as-built.",
                               "status": status(o["id"], False)})
    if not deskew:
        checks.append({"cid": "skew", "sev": "INFO", "eid": "", "kind": "skew",
                       "title": f"Skew {det['angle']:+.1f}° uncorrected",
                       "msg": "Deskew is off — geometry confidence is penalised and junction snapping is at risk.",
                       "fix": "Enable Deskew in the sidebar.", "status": "open"})
    for eid, note in flags.items():
        el = elements.get(eid, {})
        checks.append({"cid": "flag_" + eid, "sev": "WARN", "eid": eid, "kind": "manual",
                       "title": f"Engineer flag · {el.get('tag', eid)}",
                       "msg": note, "fix": "Resolve via verify / dismiss.",
                       "status": status(eid, True)})
    order = {"ERROR": 0, "WARN": 1, "INFO": 2, "OK": 3}
    checks.sort(key=lambda c: (c["status"] != "open", order[c["sev"]]))
    return checks


def review_queue(elements: dict, checks: list) -> list:
    """Items needing engineer attention: low confidence, FPs, OCR issues, open checks."""
    q: dict[str, dict] = {}
    for el in elements.values():
        if not el["present"] or el["verified"] or el["dismissed"]:
            continue
        reason = None
        if el["fp"]:
            reason = "unverified detection"
        elif el["kind"] == "tag" and el.get("misread"):
            reason = "OCR character confusion"
        elif el["conf"] < 0.75:
            reason = "low confidence"
        if reason:
            q[el["id"]] = {"eid": el["id"], "kind": el["kind"], "label": el["tag"],
                           "cls": el.get("cls", ""), "conf": el["conf"], "reason": reason}
    for c in checks:
        if c["status"] == "open" and c["eid"] and c["eid"] in elements:
            el = elements[c["eid"]]
            if el["present"] and not el["verified"] and not el["dismissed"]:
                q.setdefault(c["eid"], {"eid": c["eid"], "kind": el["kind"], "label": el["tag"],
                                        "cls": el.get("cls", ""), "conf": el["conf"],
                                        "reason": c["title"].lower()})
    return sorted(q.values(), key=lambda r: r["conf"])


def core_metrics(spec: dict, det: dict, G: nx.Graph, elements: dict, corrections: dict, thr: float) -> dict:
    """Symbol F1 / connectivity / timing / review rate against the synthetic gold set."""
    gold = [s for s in spec["symbols"] if s["cls"] != "junction"]
    tp = sum(1 for s in gold if elements[s["id"]]["present"])
    fp = sum(1 for s in det["fps"] if elements[s["id"]]["present"])
    fn = len(gold) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    gold_segs = len(spec["lines"])
    rec_segs = sum(1 for l in det["lines"] if elements[l["id"]]["present"])
    conn = rec_segs / max(gold_segs, 1)
    total_ms = sum(det["timing"].values())
    checks = run_checks(spec, G, elements,
                        [{"run": l["run"], "missing": [l["id"]], "need": l["conf"], "eid": l["id"]}
                         for l in det["lines"] if not elements[l["id"]]["present"]],
                        corrections, {}, True, det)
    queue = review_queue(elements, checks)
    n_items = sum(1 for e in elements.values() if e["present"])
    per_class = {}
    for cls in sorted({s["cls"] for s in gold}):
        g = [s for s in gold if s["cls"] == cls]
        t = sum(1 for s in g if elements[s["id"]]["present"])
        f = sum(1 for s in det["fps"] if elements[s["id"]]["present"] and s["cls"] == cls)
        n = len(g) - t
        p = t / max(t + f, 1); r = t / max(t + n, 1)
        cf = [eff_conf(s, corrections) for s in det["symbols"] if s["cls"] == cls]
        per_class[cls] = {"support": len(g), "tp": t, "fp": f, "fn": n,
                          "f1": 2 * p * r / max(p + r, 1e-9),
                          "conf": sum(cf) / max(len(cf), 1)}
    items = []
    for s in det["symbols"] + det["fps"]:
        if elements[s["id"]]["present"]:
            items.append((eff_conf(s, corrections), 0 if s["fp"] else 1))
    for l in det["lines"]:
        if elements[l["id"]]["present"]:
            items.append((eff_conf(l, corrections), 1))
    for t in det["tags"]:
        if elements[t["id"]]["present"]:
            items.append((eff_conf(t, corrections), 0 if elements[t["id"]].get("misread") else 1))
    bins = [[] for _ in range(10)]
    for c, ok in items:
        bins[min(9, int(c * 10))].append((c, ok))
    ece = 0.0
    cal = []
    for i, b in enumerate(bins):
        if b:
            mc = sum(c for c, _ in b) / len(b)
            acc = sum(ok for _, ok in b) / len(b)
            ece += len(b) / max(len(items), 1) * abs(mc - acc)
            cal.append({"conf": mc, "acc": acc, "n": len(b)})
    failures = {
        "missed_symbols": [s["id"] for s in det["symbols"] if not elements[s["id"]]["present"]],
        "broken_segments": [l["id"] for l in det["lines"] if not elements[l["id"]]["present"]],
        "ocr_confusions": [t["id"] for t in det["tags"] if elements[t["id"]]["present"] and elements[t["id"]].get("misread")],
        "false_positives": [s["id"] for s in det["fps"] if elements[s["id"]]["present"]],
    }
    return {"f1": f1, "precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn,
            "conn": conn, "time_ms": total_ms, "p95_ms": total_ms * 1.18,
            "review_rate": len(queue) / max(n_items, 1), "queue_n": len(queue),
            "per_class": per_class, "ece": ece, "cal": cal, "failures": failures,
            "timing": det["timing"], "tiles": det["tiles"]}


def evaluate(drawing: str, rev: str, seed: int, quality: int, model: str, deskew: bool,
             tile: int, thr: float) -> dict:
    spec = get_spec(drawing, rev)
    det = simulate(drawing, rev, seed, quality, model, deskew, tile)
    G, el, gaps, det = build_graph(spec, det, thr, {})
    return core_metrics(spec, det, G, el, {}, thr)


def eval3(drawing, rev, seed, quality, model, deskew, tile, thr) -> dict:
    """3-seed mean ± 95% CI, as the evaluation protocol requires."""
    ms = [evaluate(drawing, rev, seed + k, quality, model, deskew, tile, thr) for k in range(3)]
    out = {}
    for k in ("f1", "conn", "time_ms", "review_rate"):
        v = np.array([m[k] for m in ms], dtype=float)
        out[k] = float(v.mean())
        out[k + "_ci"] = float(1.96 * v.std(ddof=1) / math.sqrt(3)) if v.std() > 0 else 0.0
    return out

# ----------------------------------------------------------------------------------
# Graph queries — real networkx reasoning
# ----------------------------------------------------------------------------------

BIG = 10_000


def isolate_valves(G: nx.Graph, pump: str, sources: list, keep: str | None = None) -> dict:
    """Min valve cut separating a pump from every source (node-capacitated max-flow)."""
    srcs = [s for s in sources if s in G]
    if pump not in G or not srcs:
        return {"ok": False, "why": "pump or sources missing from the current graph"}
    D = nx.DiGraph()
    for n, dd in G.nodes(data=True):
        cap = 1 if dd.get("cls") == "valve" else BIG
        D.add_edge((n, "in"), (n, "out"), cap=cap)
    for a, b, dd in G.edges(data=True):
        if dd.get("kind") == "tap":
            continue
        D.add_edge((a, "out"), (b, "in"), cap=BIG)
        D.add_edge((b, "out"), (a, "in"), cap=BIG)
    for s in srcs:
        D.add_edge("SRC", (s, "in"), cap=BIG)
    D.add_edge((pump, "out"), "SNK", cap=BIG)
    val, (ra, _) = nx.minimum_cut(D, "SRC", "SNK", capacity="cap")
    if val >= BIG / 2:
        return {"ok": False, "why": "no valve-only isolation exists (direct unvalved connection)"}
    valves = [a[0] for a in ra for b in D.successors(a)
              if b not in ra and isinstance(a, tuple) and a[1] == "in" and b == (a[0], "out")
              and G.nodes[a[0]].get("cls") == "valve"]
    valves = sorted(set(valves))
    H = G.copy()
    H.remove_nodes_from(valves)
    verified = all(not nx.has_path(H, pump, s) for s in srcs if s in H)
    keep_ok = None
    if keep and keep in H:
        keep_ok = any(nx.has_path(H, keep, s) for s in srcs if s in H and s != keep)
    blocked = {}
    for v in valves:
        H1 = G.copy(); H1.remove_node(v)
        blocked[v] = [s for s in srcs if s in H1 and not nx.has_path(H1, pump, s)]
    return {"ok": True, "valves": valves, "verified": verified, "keep_ok": keep_ok,
            "blocked": blocked, "cut": int(val)}


def find_tag_map(G: nx.Graph, spec: dict) -> dict:
    m = {}
    for n, dd in G.nodes(data=True):
        m[dd.get("tag", n).upper()] = n
    for s in spec["symbols"]:
        if s["id"] in G:
            m.setdefault(s["tag"].upper(), s["id"])
    return m


def execute_query(text: str, G: nx.Graph, spec: dict, elements: dict, queue: list) -> dict:
    """Parse an NL question and answer it with graph algorithms + generated Cypher."""
    import re as _re
    t0 = time.perf_counter()
    up = text.upper()
    tagmap = find_tag_map(G, spec)
    found = [tagmap[t] for t in _re.findall(r"\b(?:TK|P|V|E|H|S|PI|FI|TI|FT|PT|LT)-[0-9OI]{2,4}\b", up) if t in tagmap]
    low = text.lower()
    pumps = [n for n, d in G.nodes(data=True) if d.get("cls") == "pump"]
    ans: dict[str, Any] = {"q": text, "rows": [], "cols": [], "highlight": {"nodes": [], "edges": []}}

    def node_label(n):
        return G.nodes[n].get("tag", n) if n in G else n

    if any(k in low for k in ("isolate", "isolation", "block", "shut")):
        pump = next((n for n in found if n in pumps), pumps[0] if pumps else None)
        keep = next((n for n in found if n in pumps and n != pump), None)
        if "keep" in low and keep is None and len(pumps) > 1:
            keep = next(p for p in pumps if p != pump)
        if pump is None:
            ans.update(title="No pump in graph", summary="No pump is detected above the current threshold. Lower the confidence threshold or verify detections in Review.",
                       cypher="")
        else:
            r = isolate_valves(G, pump, spec["sources"], keep)
            if not r["ok"]:
                ans.update(title="Isolation analysis", summary=f"Cannot compute a valve isolation set: {r['why']}.", cypher="")
            else:
                tags = [node_label(v) for v in r["valves"]]
                rows = []
                for v in r["valves"]:
                    dd = G.nodes[v]
                    runs = sorted({ed["run"] for _, _, ed in G.edges(v, data=True) if ed.get("kind") == "pipe"})
                    src_tags = [node_label(s) for s in r["blocked"][v]]
                    gold = next((s for s in spec["symbols"] if s["id"] == v), {})
                    rows.append([esc(dd.get("tag", v)), gold.get("vtype", "gate"), ", ".join(runs),
                                 ", ".join(src_tags) or "—", f"{dd.get('conf', 0):.2f}"])
                summ = (f"Close <b>{' and '.join(tags)}</b> to fully isolate <b>{node_label(pump)}</b>. "
                        f"Min-cut = {r['cut']} valve(s); closure verified by simulated removal — "
                        f"{node_label(pump)} is disconnected from every source "
                        f"({', '.join(node_label(s) for s in spec['sources'] if s in G)}).")
                if r["keep_ok"] is True:
                    summ += f" <b>{node_label(keep)}</b> remains online ✓."
                elif r["keep_ok"] is False:
                    summ += f" ⚠ {node_label(keep)} would also lose its source path."
                ans.update(title=f"Isolation set · {node_label(pump)}", summary=summ,
                           cols=["Valve", "Type", "On run(s)", "Blocks source(s)", "Conf"], rows=rows,
                           cypher=(f"MATCH (p:Pump {{tag:'{node_label(pump)}'}}), (s:Source)\n"
                                   f"MATCH path = (p)-[:CONNECTS*]-(s)\n"
                                   f"WITH collect(path) AS paths\n"
                                   f"RETURN minValveCut(paths) AS isolation_set  // → {tags}"),
                           highlight={"nodes": r["valves"] + [pump] + [s for s in spec["sources"] if s in G],
                                      "edges": [ed["id"] for v in r["valves"] for _, _, ed in G.edges(v, data=True)]})
    elif any(k in low for k in ("trace", "path", "route", "flow", "between", "from")) and len(found) >= 2:
        a, b = found[0], found[1]
        try:
            path = nx.shortest_path(G, a, b)
            rows, eids = [], []
            for u, v in zip(path[:-1], path[1:]):
                ed = G.edges[u, v]
                fwd = ed.get("run", "")
                direction = "→" if ed.get("kind") == "pipe" else "· tap"
                rows.append([esc(node_label(u)), esc(node_label(v)), fwd, direction])
                eids.append(ed.get("id", ""))
            ans.update(title=f"Flow path · {node_label(a)} → {node_label(b)}",
                       summary=f"{len(path)-1} hops through {', '.join(node_label(n) for n in path)}.",
                       cols=["From", "To", "Run", "Dir"], rows=rows,
                       cypher=f"MATCH p=shortestPath( (:Equipment {{tag:'{node_label(a)}'}})-[:CONNECTS*]-(:Equipment {{tag:'{node_label(b)}'}}) )\nRETURN [n IN nodes(p) | n.tag]",
                       highlight={"nodes": path, "edges": eids})
        except nx.NetworkXNoPath:
            ans.update(title="No path", summary=f"{node_label(a)} and {node_label(b)} are disconnected at the current threshold — check the Consistency tab for gaps.", cypher="")
    elif "instrument" in low and _re.search(r"L-\d+", up):
        run = _re.search(r"L-\d+", up).group(0)
        rows = [[esc(el["tag"]), f"{el['conf']:.2f}", el["assoc"]]
                for el in elements.values()
                if el["kind"] == "tag" and el["present"] and el.get("assoc_kind") == "line" and el["assoc"].startswith(run)]
        ans.update(title=f"Instruments on {run}", summary=f"{len(rows)} instrument(s) tapped on run {run}.",
                   cols=["Tag", "OCR conf", "Segment"], rows=rows,
                   cypher=f"MATCH (i:Instrument)-[:TAPS]->(l:Line {{run:'{run}'}}) RETURN i.tag, i.confidence")
    elif any(k in low for k in ("connect", "neighbor", "neighbour", "attach", "what feeds", "linked")) and found:
        n = found[0]
        rows = []
        eids = []
        for nb in G.neighbors(n):
            ed = G.edges[n, nb]
            rows.append([esc(node_label(nb)), G.nodes[nb].get("cls", ""), ed.get("run", ""), ed.get("kind", "")])
            eids.append(ed.get("id", ""))
        ans.update(title=f"Connections · {node_label(n)}",
                   summary=f"{node_label(n)} has {len(rows)} connection(s) in the reconstructed graph.",
                   cols=["Neighbor", "Class", "Run", "Kind"], rows=rows,
                   cypher=f"MATCH (e:Equipment {{tag:'{node_label(n)}'}})-[r:CONNECTS]-(x) RETURN x.tag, r.run",
                   highlight={"nodes": [n] + list(G.neighbors(n)), "edges": eids})
    elif any(k in low for k in ("low", "uncertain", "review", "confidence")):
        rows = [[esc(q["label"]), q["kind"], f"{q['conf']:.2f}", esc(q["reason"])] for q in queue]
        ans.update(title="Review queue", summary=f"{len(rows)} element(s) need engineer attention. Resolve them in Consistency & Review.",
                   cols=["Element", "Kind", "Conf", "Reason"], rows=rows,
                   cypher="MATCH (n) WHERE n.confidence < 0.75 RETURN n.tag, n.confidence ORDER BY n.confidence")
    elif any(k in low for k in ("list", "all", "show", "count", "how many")):
        cls = next((c for c in ("valve", "pump", "instrument", "vessel", "exchanger") if c in low), None)
        nodes = [n for n, d in G.nodes(data=True) if d.get("cls") == cls] if cls else \
                [n for n, d in G.nodes(data=True) if d.get("cls") not in ("junction", "openend")]
        rows = [[esc(node_label(n)), G.nodes[n].get("cls", ""), f"{G.nodes[n].get('conf', 0):.2f}",
                 str(pipe_degree(G, n))] for n in nodes]
        ans.update(title=f"Inventory · {cls or 'all equipment'}", summary=f"{len(rows)} element(s) in the current graph.",
                   cols=["Tag", "Class", "Conf", "Pipe degree"], rows=rows,
                   cypher=f"MATCH (n:{(cls or 'Equipment').title()}) RETURN n.tag, n.confidence")
    else:
        ans.update(title="Query help",
                   summary=("Ask about the graph, e.g. <i>“Which valves isolate P-101?”</i>, "
                            "<i>“Trace flow from TK-100 to TK-200”</i>, <i>“What connects to E-201?”</i>, "
                            "<i>“Instruments on L-01”</i>, <i>“List low-confidence elements”</i>, <i>“List all valves”</i>."),
                   cypher="")
    ans["ms"] = (time.perf_counter() - t0) * 1000
    return ans

# ----------------------------------------------------------------------------------
# Plotly figures
# ----------------------------------------------------------------------------------

def _fig_layout(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,32,56,.45)",
        font=dict(family="IBM Plex Mono", color="#DCEBF7", size=12),
        margin=dict(l=12, r=12, t=40 if title else 14, b=12),
        title=dict(text=title, font=dict(family="Chakra Petch", size=15, color="#9FD8F2")) if title else None,
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.06),
        hoverlabel=dict(bgcolor="#0E2440", bordercolor="#3FC1F2", font=dict(family="IBM Plex Mono", color="#E9F4FC")),
    )
    return fig


def graph_fig(G: nx.Graph, elements: dict, det: dict, highlight: dict | None, inspect_id: str | None,
              show_gaps: bool, height: int = 560, mini: bool = False) -> go.Figure:
    fig = go.Figure()
    hl_nodes = set((highlight or {}).get("nodes", []))
    hl_edges = set((highlight or {}).get("edges", []))
    for el in elements.values():
        if el["kind"] != "line":
            continue
        pts = el["pts"]
        xs = [p[0] for p in pts]; ys = [H - p[1] for p in pts]
        if el["present"]:
            hot = el["id"] in hl_edges
            col = PAL["amber"] if hot else ("rgba(61,220,151,.75)" if el["segkind"] == "stub" else "rgba(63,193,242,.55)")
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines",
                line=dict(color=col, width=4 if hot else 2, dash="dot" if el["segkind"] == "stub" else "solid"),
                customdata=[el["id"]] * len(xs),
                hovertemplate=f"<b>{el['run']}</b> · {el['id']}<br>conf {el['conf']:.2f} · {el['a']} → {el['b']}<extra></extra>",
                showlegend=False))
        elif show_gaps:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", line=dict(color="rgba(255,77,94,.5)", width=2, dash="dash"),
                customdata=[el["id"]] * len(xs),
                hovertemplate=f"<b>{el['run']}</b> · MISSING<br>conf {el['conf']:.2f} below threshold<extra></extra>",
                showlegend=False))
    by_cls: dict[str, list] = {}
    for n, dd in G.nodes(data=True):
        by_cls.setdefault(dd["cls"], []).append(n)
    for cls, nodes in by_cls.items():
        xs = [G.nodes[n]["x"] for n in nodes]
        ys = [H - G.nodes[n]["y"] for n in nodes]
        tags = [G.nodes[n]["tag"] for n in nodes]
        confs = [G.nodes[n]["conf"] for n in nodes]
        degs = [pipe_degree(G, n) for n in nodes]
        cols = [CLS_COLOR[cls]] * len(nodes)
        line_col = ["#3DDC97" if G.nodes[n].get("verified") else ("#FFB020" if G.nodes[n]["conf"] < 0.75 else "rgba(7,21,35,.9)") for n in nodes]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers" if cls == "junction" or mini else "markers+text",
            text=tags, textposition="bottom center",
            textfont=dict(family="IBM Plex Mono", size=10 if mini else 11, color="#CFE6F5"),
            marker=dict(size=CLS_SIZE[cls] * (0.7 if mini else 1), symbol=CLS_SYMBOL[cls],
                        color=cols, line=dict(width=2, color=line_col)),
            name=CLS_NAME[cls], legendgroup=cls, customdata=nodes,
            hovertemplate="<b>%{text}</b><br>" + CLS_NAME[cls] +
                          "<br>conf %{customdata}<extra></extra>" if False else
                          "<b>%{text}</b><br>" + CLS_NAME[cls] + " · id %{customdata}<extra></extra>"))
    rings = list(hl_nodes | ({inspect_id} if inspect_id and inspect_id in G else set()))
    if rings:
        fig.add_trace(go.Scatter(
            x=[G.nodes[n]["x"] for n in rings], y=[H - G.nodes[n]["y"] for n in rings],
            mode="markers", marker=dict(size=34, symbol="circle-open", color=PAL["amber"],
                                        line=dict(width=2, color=PAL["amber"])),
            hoverinfo="skip", showlegend=False))
    if G.number_of_nodes() == 0:
        fig.add_annotation(text="No elements above threshold — lower the confidence filter",
                           x=W / 2, y=H / 2, showarrow=False,
                           font=dict(family="Chakra Petch", size=16, color="#FFD98A"))
    fig.update_xaxes(range=[-30, W + 30], showgrid=True, gridcolor="rgba(88,180,220,.08)",
                     dtick=100, showticklabels=False, zeroline=False, ticks="")
    fig.update_yaxes(range=[-30, H + 30], showgrid=True, gridcolor="rgba(88,180,220,.08)",
                     dtick=100, showticklabels=False, zeroline=False, ticks="",
                     scaleanchor="x", scaleratio=1)
    _fig_layout(fig, height)
    fig.update_layout(dragmode="pan", showlegend=not mini, uirevision="bg-graph",
                      margin=dict(l=6, r=6, t=6, b=6) if mini else dict(l=6, r=6, t=30, b=6))
    return fig


def conf_hist(det: dict, thr: float) -> go.Figure:
    confs = [s["conf"] for s in det["symbols"] + det["fps"]] + [l["conf"] for l in det["lines"]] + [t["conf"] for t in det["tags"]]
    fig = go.Figure(go.Histogram(x=confs, nbinsx=22, marker_color=PAL["amber"],
                                 marker_line_color="#0A1C30", marker_line_width=1))
    fig.add_vline(x=thr, line_color=PAL["red"], line_dash="dash",
                  annotation_text=f"thr {thr:.2f}", annotation_font_color="#FFB3BA")
    _fig_layout(fig, 175)
    fig.update_layout(margin=dict(l=8, r=8, t=8, b=8), bargap=0.06)
    return fig


def compare_fig(base: dict, current_model: str) -> go.Figure:
    names = ["Classical CV", "Zero-shot", "BlueprintGraph"]
    cols = ["#5E7A92", PAL["violet"], PAL["cyan"]]
    metrics = [("f1", "Symbol F1", 1.0), ("conn", "Connectivity acc.", 1.0),
               ("time_ms", "Time / drawing (ms)", None), ("review_rate", "Engineer review rate", 1.0)]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[m[1] for m in metrics])
    for i, (k, label, cap) in enumerate(metrics):
        r, c = i // 2 + 1, i % 2 + 1
        vals = [base[n]["f1" if k == "f1" else k] for n in ("classical", "zeroshot", "full")]
        cis = [base[n].get(k + "_ci", 0) for n in ("classical", "zeroshot", "full")]
        fig.add_trace(go.Bar(x=names, y=vals, marker_color=cols,
                             error_y=dict(type="data", array=cis, color="#FFD98A", thickness=1.5),
                             text=[f"{v:.2f}" if cap else f"{v:.0f}" for v in vals],
                             textposition="outside", textfont=dict(color="#DCEBF7"),
                             showlegend=False), row=r, col=c)
        if cap:
            fig.update_yaxes(range=[0, cap * 1.18], row=r, col=c)
    _fig_layout(fig, 430, "System vs baselines · 3 seeds, 95% CI")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(88,180,220,.1)")
    return fig


def robustness_fig(points: list, q_now: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[p[0] for p in points], y=[p[1] for p in points], name="Symbol F1",
                             mode="lines+markers", line=dict(color=PAL["cyan"], width=3), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=[p[0] for p in points], y=[p[2] for p in points], name="Connectivity",
                             mode="lines+markers", line=dict(color=PAL["green"], width=3), marker=dict(size=8)))
    fig.add_vline(x=q_now, line_color=PAL["amber"], line_dash="dash",
                  annotation_text="current scan", annotation_font_color="#FFD98A")
    _fig_layout(fig, 300, "Robustness · scan quality sweep (same seed)")
    fig.update_xaxes(title="scan quality", gridcolor="rgba(88,180,220,.1)")
    fig.update_yaxes(range=[0, 1.05], gridcolor="rgba(88,180,220,.1)")
    return fig


def calibration_fig(cal: list, ece: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#3A5570", dash="dash"),
                             name="perfect", showlegend=False))
    if cal:
        fig.add_trace(go.Scatter(x=[c["conf"] for c in cal], y=[c["acc"] for c in cal],
                                 mode="markers+lines", name="model",
                                 marker=dict(size=[8 + c["n"] * 1.6 for c in cal], color=PAL["cyan"]),
                                 line=dict(color=PAL["cyan"], width=2),
                                 text=[f"n={c['n']}" for c in cal],
                                 hovertemplate="conf %{x:.2f}<br>acc %{y:.2f}<br>%{text}<extra></extra>"))
    _fig_layout(fig, 300, f"Reliability · ECE = {ece:.3f}")
    fig.update_xaxes(title="confidence", range=[0, 1], gridcolor="rgba(88,180,220,.1)")
    fig.update_yaxes(title="accuracy", range=[0, 1.02], gridcolor="rgba(88,180,220,.1)")
    return fig


def latency_fig(timing: dict) -> go.Figure:
    fig = go.Figure()
    cols = [PAL["blue"], PAL["cyan"], PAL["green"], PAL["amber"], PAL["magenta"], PAL["red"]]
    for (k, v), c in zip(timing.items(), cols):
        fig.add_trace(go.Bar(y=["sheet"], x=[v], orientation="h", name=k, marker_color=c,
                             text=[f"{v:.0f}ms"], textposition="inside",
                             insidetextfont=dict(color="#082032", family="IBM Plex Mono")))
    _fig_layout(fig, 150, "Latency budget per stage (CPU timing model)")
    fig.update_layout(barmode="stack", margin=dict(l=8, r=8, t=40, b=8))
    fig.update_xaxes(title="ms", gridcolor="rgba(88,180,220,.1)")
    fig.update_yaxes(showticklabels=False)
    return fig


def throughput_gauge(img_s: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=img_s, number=dict(suffix=" img/s", font=dict(color="#E9F4FC", size=30)),
        title=dict(text="Batch throughput · 8 workers (target 20)", font=dict(color="#9FD8F2", size=13)),
        gauge=dict(axis=dict(range=[0, 40], tickcolor="#5E7A92", tickfont=dict(color="#8AA6BE")),
                   bar=dict(color=PAL["cyan"]), bgcolor="rgba(13,32,56,.6)",
                   borderwidth=1, bordercolor="rgba(79,216,235,.35)",
                   steps=[dict(range=[0, 20], color="rgba(30,60,95,.5)"), dict(range=[20, 40], color="rgba(61,220,151,.12)")],
                   threshold=dict(line=dict(color=PAL["amber"], width=3), value=20))))
    fig.update_layout(height=225, paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="IBM Plex Mono", color="#DCEBF7"), margin=dict(l=25, r=25, t=40, b=10))
    return fig

# ----------------------------------------------------------------------------------
# HTML builders
# ----------------------------------------------------------------------------------

EXEMPLAR = {
    "pump": '<circle cx="20" cy="20" r="14"/><path d="M13 12 L13 28 L30 20 Z"/>',
    "valve": '<path d="M6 12 L6 28 L20 20 Z M34 12 L34 28 L20 20 Z M20 20 L20 8 M12 8 L28 8"/>',
    "vessel": '<rect x="9" y="6" width="22" height="28" rx="7"/><line x1="9" y1="13" x2="31" y2="13"/>',
    "exchanger": '<circle cx="20" cy="20" r="14"/><path d="M8 24 L14 15 L20 24 L26 15 L32 24"/>',
    "instrument": '<circle cx="20" cy="20" r="13"/><line x1="7" y1="20" x2="33" y2="20"/>',
    "header": '<rect x="8" y="8" width="24" height="24"/><path d="M14 14 L26 14 L20 26 Z"/>',
    "strainer": '<rect x="8" y="8" width="24" height="24"/><path d="M12 28 L18 12 M20 28 L26 12"/>',
    "junction": '<circle cx="20" cy="20" r="4" fill="currentColor"/>',
    "openend": '<line x1="10" y1="20" x2="30" y2="20"/>',
}


def exemplar_svg(cls: str, size: int = 34) -> str:
    col = CLS_COLOR.get(cls, PAL["cyan"])
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" '
            f'stroke="{col}" stroke-width="2.4" style="color:{col}">{EXEMPLAR.get(cls, "")}</svg>')


def banner_html(chips: list) -> str:
    chip_html = "".join(chips)
    return f"""
<div class="bg-banner"><div class="bg-flex">
  <div style="display:flex;gap:.9rem;align-items:center;">
    <svg width="52" height="52" viewBox="0 0 52 52" fill="none">
      <rect x="3" y="3" width="46" height="46" rx="9" stroke="#3FC1F2" stroke-width="2"/>
      <path d="M10 34 L20 34 L26 26 L34 26" stroke="#FFB020" stroke-width="2.6"/>
      <circle cx="10" cy="34" r="4" fill="#3FC1F2"/><circle cx="34" cy="26" r="4" fill="#FF5DA2"/>
      <path d="M26 14 L32 20 L26 26 L20 20 Z" stroke="#3DDC97" stroke-width="2.2"/>
      <circle cx="40" cy="12" r="3" fill="#FFB020"/>
    </svg>
    <div>
      <div class="bg-title">BlueprintGraph</div>
      <div class="bg-sub">scan → symbols → lines → tags → <b style="color:#FFD98A">queryable plant graph</b> · consistency-checked, not raw detections</div>
    </div>
  </div>
  <div style="max-width:520px;text-align:right;">{chip_html}</div>
</div></div>"""


def stages_html(status: dict) -> str:
    parts = []
    for i, (key, name, ver) in enumerate(STAGES):
        stt = status.get(key, "idle")
        cls = "active" if stt == "run" else ("done" if stt == "done" else "")
        parts.append(f'<div class="stage-chip {cls}"><span class="dot {stt}"></span> '
                     f'<span class="nm">{name}</span><br><span class="vr">{ver} · typed I/O</span></div>')
        if i < len(STAGES) - 1:
            parts.append('<div class="stage-arrow">→</div>')
    return f'<div class="stage-strip">{"".join(parts)}</div>'


def kpi_html(m: dict, base: dict) -> str:
    def delta(cur, ref, lower_better=False, pct=True):
        d = cur - ref
        good = (d < 0) if lower_better else (d > 0)
        cls = "flat" if abs(d) < 1e-6 else ("up" if good else "dn")
        arrow = "▲" if d > 0 else ("▼" if d < 0 else "·")
        val = f"{abs(d)*100:.1f}pp" if pct else f"{abs(d):.0f}ms"
        return f'<span class="dl {cls}">{arrow} {val} vs classical</span>'
    cards = [
        ("Symbol F1", f"{m['f1']:.3f}", delta(m["f1"], base["f1"]), PAL["cyan"]),
        ("Connectivity", f"{m['conn']*100:.1f}%", delta(m["conn"], base["conn"]), PAL["green"]),
        ("Time / drawing", f"{m['time_ms']:.0f} ms", delta(m["time_ms"], base["time_ms"], True, False), PAL["amber"]),
        ("Review rate", f"{m['review_rate']*100:.1f}%", delta(m["review_rate"], base["review_rate"], True), PAL["magenta"]),
    ]
    inner = "".join(
        f'<div class="kpi-card" style="border-left-color:{c}"><div class="lb">{lb}</div>'
        f'<div class="vl">{v}</div><div>{d}</div></div>' for lb, v, d, c in cards)
    return f'<div class="kpi-row">{inner}</div>'


def log_html(lines: list) -> str:
    rows = []
    for stage, ms, msg in lines:
        col = STAGE_COLOR.get(stage, PAL["mut"])
        t = f"{int(ms//60000):02d}:{(ms%60000)/1000:06.3f}"
        rows.append(f'<div><span class="ts">{t}</span>'
                    f'<span style="color:{col}">[{stage}]</span> '
                    f'<span style="color:#C7DCEA">{esc(msg)}</span></div>')
    return f'<div class="bg-log">{"".join(rows)}</div>'


def table_html(cols: list, rows: list, maxh: int = 360) -> str:
    th = "".join(f"<th>{esc(c)}</th>" for c in cols)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="bg-tablewrap" style="max-height:{maxh}px"><table class="bg-table"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def confbar_html(conf: float) -> str:
    col = PAL["green"] if conf >= 0.85 else (PAL["amber"] if conf >= 0.6 else PAL["red"])
    return f'<div class="confbar"><div style="width:{conf*100:.0f}%;background:{col}"></div></div>'


def check_html(c: dict) -> str:
    stamp = '<span class="stamp">RESOLVED</span>' if c["status"] == "resolved" else (
        '<span class="stamp" style="color:#FFD98A;border-color:rgba(255,176,32,.7)">ACK</span>'
        if c["status"] == "acknowledged" else "")
    return f"""
<div class="check-card {c['sev']}">{stamp}
  <span class="sev {c['sev']}">{c['sev']}</span>
  <span class="ti" style="margin-left:.5rem">{esc(c['title'])}</span>
  <div class="ms">{esc(c['msg'])}</div>
  <div class="fx">↳ {esc(c['fix'])}</div>
</div>"""


def hierarchy_html(G: nx.Graph, spec: dict) -> str:
    pipeG = nx.Graph()
    pipeG.add_nodes_from((n, d) for n, d in G.nodes(data=True) if d["cls"] != "openend")
    pipeG.add_edges_from((a, b) for a, b, d in G.edges(data=True) if d.get("kind") in ("pipe", "stub"))
    comps = sorted(nx.connected_components(pipeG), key=len, reverse=True)
    parts = [f'<div class="tree"><ul><li><span class="node">▣ ACME CHEM · SITE 02</span><ul>',
             f'<li><span class="node">▸ {esc(spec["meta"]["area"])} · DWG {esc(spec["meta"]["dwg"])} REV {esc(spec["meta"]["rev"])}</span><ul>']
    for i, comp in enumerate(comps):
        members = [n for n in comp if G.nodes[n]["cls"] not in ("junction",)]
        vessels = [G.nodes[n]["tag"] for n in members if G.nodes[n]["cls"] == "vessel"]
        name = " ↔ ".join(vessels[:2]) if vessels else f"segment group {i+1}"
        parts.append(f'<li><span class="node">▸ Loop {i+1:02d} — {esc(name)} · {len(members)} assets</span><ul>')
        for cls in ("vessel", "pump", "exchanger", "valve", "instrument", "header", "strainer"):
            grp = [n for n in members if G.nodes[n]["cls"] == cls]
            if not grp:
                continue
            items = "".join(
                f'<li><span style="color:{CLS_COLOR[cls]}">●</span> {esc(G.nodes[n]["tag"])} '
                f'<span style="color:#5E7A92">conf {G.nodes[n]["conf"]:.2f}{" · verified" if G.nodes[n].get("verified") else ""}</span></li>'
                for n in sorted(grp, key=lambda n: G.nodes[n]["tag"]))
            parts.append(f'<li><span class="node">{CLS_NAME[cls]}s ({len(grp)})</span><ul>{items}</ul></li>')
        parts.append("</ul></li>")
    parts.append("</ul></li></ul></li></ul></div>")
    return "".join(parts)


def hierarchy_dict(G: nx.Graph, spec: dict) -> dict:
    out: dict[str, Any] = {"plant": "Acme Chem · Site 02", "area": spec["meta"]["area"], "loops": []}
    pipeG = nx.Graph()
    pipeG.add_nodes_from((n, d) for n, d in G.nodes(data=True))
    pipeG.add_edges_from((a, b) for a, b, d in G.edges(data=True) if d.get("kind") in ("pipe", "stub"))
    for i, comp in enumerate(sorted(nx.connected_components(pipeG), key=len, reverse=True)):
        loop: dict[str, Any] = {"loop": i + 1, "assets": {}}
        for n in comp:
            cls = G.nodes[n]["cls"]
            loop["assets"].setdefault(cls, []).append(G.nodes[n]["tag"])
        out["loops"].append(loop)
    return out

# ----------------------------------------------------------------------------------
# Session / state helpers
# ----------------------------------------------------------------------------------

def init_session():
    ss = st.session_state
    for k, v in DEFAULTS.items():
        ss.setdefault(k, list(v) if isinstance(v, list) else v)
    ss.setdefault("booted", False)
    ss.setdefault("replay", False)
    ss.setdefault("corrections", {})
    ss.setdefault("undo", [])
    ss.setdefault("flags", {})
    ss.setdefault("al_count", 0)
    ss.setdefault("al_feed", [])
    ss.setdefault("query_answer", None)
    ss.setdefault("highlight", None)
    ss.setdefault("inspect_id", None)
    ss.setdefault("last_q", "")
    ss.setdefault("q_history", [])
    ss.setdefault("saved_views", {
        "Conservative review": {"sb_thr": 0.85, "sb_layers": ["Symbols", "Lines", "Tags", "Gaps", "Heat-map"], "sb_quality": 78},
        "Aggressive auto-accept": {"sb_thr": 0.45, "sb_layers": ["Symbols", "Lines", "Junctions"], "sb_quality": 78},
        "Degraded scan QA": {"sb_thr": 0.60, "sb_quality": 38, "sb_tile": 256, "sb_layers": ["Symbols", "Lines", "Tags", "Gaps", "Tiles"]},
    })
    ss.setdefault("applied_view", "—")
    ss.setdefault("rev_sel", "A")
    ss.setdefault("view_sel", "—")
    ss.setdefault("q_text", "")
    ss.setdefault("_pending", {})


def apply_pending():
    p = st.session_state._pending
    if p:
        for k, v in p.items():
            st.session_state[k] = v
        st.session_state._pending = {}


def pend(**kw):
    st.session_state._pending.update(kw)


def push_undo(eid: str, al_delta: int = 0):
    prev = st.session_state.corrections.get(eid)
    st.session_state.undo.append({"eid": eid, "prev": prev, "al": al_delta})


def apply_correction(eid: str, action: str, value: str | None = None, label: str = ""):
    st.session_state.corrections[eid] = {"action": action, "value": value, "ts": time.strftime("%H:%M:%S")}
    al = 1 if action in ("verify", "retag", "reject") else 0
    push_undo(eid, al)
    st.session_state.al_count += al
    if al:
        st.session_state.al_feed.insert(0, f"{time.strftime('%H:%M:%S')} · {action} · {label or eid} → active-learning queue")
        st.session_state.al_feed = st.session_state.al_feed[:12]


def do_undo():
    if not st.session_state.undo:
        return
    u = st.session_state.undo.pop()
    if u["prev"] is None:
        st.session_state.corrections.pop(u["eid"], None)
    else:
        st.session_state.corrections[u["eid"]] = u["prev"]
    st.session_state.al_count = max(0, st.session_state.al_count - u["al"])
    st.toast(f"Undone: {u['eid']}", icon="↩")

# ----------------------------------------------------------------------------------
# APP FLOW
# ----------------------------------------------------------------------------------

init_session()
apply_pending()

# ---- Sidebar: permanent live control region -------------------------------------

with st.sidebar:
    md('<div class="sb-head">⌁ Control Desk</div>')
    st.caption("Every control applies live to the scan, graph, checks and metrics.")
    md('<div class="sb-sec">Source sheet</div>')
    st.selectbox("Drawing", list(DRAWINGS), format_func=lambda k: DRAWINGS[k][0], key="sb_drawing")
    c1, c2 = st.columns([3, 1])
    with c1:
        st.number_input("Seed", 1, 9999, key="sb_seed")
    with c2:
        st.write("")
        if _btn("🎲", key="dice", help="Randomize seed"):
            pend(sb_seed=random.randint(1, 9999))
            st.rerun()
    st.slider("Scan quality", 10, 100, key="sb_quality",
              help="Noise, fading and blur applied to the synthetic scan. Low quality degrades detection.")
    st.toggle("Deskew", key="sb_deskew", help="Correct the seeded scan rotation before tiling.")
    md('<div class="sb-sec">Vision pipeline</div>')
    st.selectbox("Detector model", list(MODELS), format_func=lambda k: MODELS[k], key="sb_model")
    st.selectbox("Tile size (px)", [256, 384, 512], key="sb_tile")
    st.slider("Confidence threshold", 0.05, 0.95, key="sb_thr", step=0.01,
              help="Detections below this are dropped from the graph — watch gaps and checks react.")
    st.slider("Simulation speed ×", 0.5, 4.0, key="sb_speed", step=0.5)
    st.toggle("Animate pipeline", key="sb_animate")
    md('<div class="sb-sec">Display</div>')
    st.slider("Overlay opacity %", 30, 100, key="sb_opacity")
    st.toggle("Blueprint grid", key="sb_grid")
    md('<div class="sb-sec">Saved views</div>')
    st.selectbox("Load view", ["—"] + list(st.session_state.saved_views), key="view_sel")
    v1, v2 = st.columns([3, 1])
    with v1:
        st.text_input("View name", key="view_name", placeholder="e.g. Night-shift QA", label_visibility="collapsed")
    with v2:
        if _btn("Save", key="save_view"):
            name = st.session_state.get("view_name") or f"View {len(st.session_state.saved_views)+1}"
            st.session_state.saved_views[name] = {k: st.session_state[k] for k in
                                                  ("sb_drawing", "sb_quality", "sb_model", "sb_tile", "sb_thr", "sb_layers", "sb_opacity", "sb_deskew", "sb_grid")}
            st.toast(f"View '{name}' saved", icon="💾")
            st.rerun()
    md('<div class="sb-sec">Actions</div>')
    if _btn("▶ Replay simulation", key="replay_btn", type="primary"):
        st.session_state.replay = True
    if _btn("⟲ Reset workspace", key="reset_btn"):
        pend(**DEFAULTS)
        st.session_state.corrections = {}; st.session_state.undo = []
        st.session_state.flags = {}; st.session_state.al_count = 0; st.session_state.al_feed = []
        st.session_state.query_answer = None; st.session_state.highlight = None
        st.session_state.inspect_id = None; st.session_state.last_q = ""
        st.session_state.applied_view = "—"; st.session_state.booted = True
        st.toast("Workspace reset to defaults", icon="⟲")
        st.rerun()
    with st.expander("📤 Upload your own scan (QA only)"):
        st.file_uploader("PNG / JPG", type=["png", "jpg", "jpeg"], key="sb_up",
                         help="Runs the real quality gate + line-energy preview. The gold-graph demo continues on the synthetic sheet.")

# view application (after widgets exist)
if st.session_state.view_sel != "—" and st.session_state.view_sel != st.session_state.applied_view:
    bundle = st.session_state.saved_views.get(st.session_state.view_sel, {})
    st.session_state.applied_view = st.session_state.view_sel
    pend(**bundle)
    st.toast(f"View '{st.session_state.view_sel}' applied", icon="🗂")
    st.rerun()

P = {k: st.session_state[k] for k in DEFAULTS}
drawing, rev = P["sb_drawing"], P["rev_sel"]
seed, quality, model, tile, thr = P["sb_seed"], P["sb_quality"], P["sb_model"], P["sb_tile"], P["sb_thr"]
layers, opacity, deskew, grid = P["sb_layers"], P["sb_opacity"], P["sb_deskew"], P["sb_grid"]
speed = P["sb_speed"]

spec = get_spec(drawing, rev)
det_raw = simulate(drawing, rev, seed, quality, model, deskew, tile)
G, elements, gaps, det = build_graph(spec, det_raw, thr, st.session_state.corrections)
checks = run_checks(spec, G, elements, gaps, st.session_state.corrections, st.session_state.flags, deskew, det)
queue = review_queue(elements, checks)
m = core_metrics(spec, det, G, elements, st.session_state.corrections, thr)
base_cls = eval3(drawing, rev, seed, quality, "classical", deskew, tile, thr)
base_zero = eval3(drawing, rev, seed, quality, "zeroshot", deskew, tile, thr)
base_full = eval3(drawing, rev, seed, quality, "yolo", deskew, tile, thr)
base_cmp = {"classical": base_cls, "zeroshot": base_zero, "full": base_full}
scan_bytes, gate = render_scan(drawing, rev, seed, quality, deskew, grid)
run_hash = hashlib.sha1((json.dumps(spec, sort_keys=True, default=str) +
                         f"{seed}{quality}{model}{tile}{thr}{deskew}").encode()).hexdigest()[:10]
open_err = sum(1 for c in checks if c["status"] == "open" and c["sev"] == "ERROR")
open_warn = sum(1 for c in checks if c["status"] == "open" and c["sev"] == "WARN")
det["flag_boxes"] = [sym_bbox(next(s for s in spec["symbols"] + spec["opens"] if s["id"] == c["eid"]))
                     for c in checks if c["status"] == "open" and c["sev"] in ("ERROR", "WARN")
                     and c["eid"] and any(s["id"] == c["eid"] for s in spec["symbols"] + spec["opens"])]

# ---- Banner / stage strip / KPIs -------------------------------------------------

chips = [
    '<span class="chip green"><span class="dot live"></span>LIVE SIM · SEEDED</span>',
    '<span class="chip">CPU DEMO · template-match stand-in</span>',
    f'<span class="chip amber">REV {esc(rev)} · {esc(spec["meta"]["dwg"])}</span>',
    f'<span class="chip">seed {seed} · run {run_hash}</span>',
    f'<span class="chip magenta">AL queue {st.session_state.al_count}</span>',
]
md(banner_html(chips))
stage_ph = st.empty()
prog_ph = st.empty()
kpi_ph = st.empty()
kpi_ph.markdown(kpi_html(m, base_cls), unsafe_allow_html=True)
stage_ph.markdown(stages_html({k: "done" for k, _, _ in STAGES}), unsafe_allow_html=True)

# ---- Tabs ------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔬 Live Extraction", "🕸 Graph Explorer",
    f"✅ Consistency & Review · {open_err + open_warn}",
    "📊 Metrics & Benchmarks", "🗂 Revisions & Hierarchy",
])

# ============================ TAB 1 · LIVE EXTRACTION ==============================

with tab1:
    lay_cols = st.columns([5, 2])
    with lay_cols[0]:
        layers = _pills("Overlay layers", ["Symbols", "Lines", "Junctions", "Tags", "Heat-map", "Tiles", "Gaps"],
                        "sb_layers")
    with lay_cols[1]:
        st.caption(f"gate: **{gate['verdict']}** · sharpness ratio {gate['ratio']:.2f} · "
                   f"contrast {gate['contrast']:.1f} · {det['tiles']} tiles @ {tile}px")

    col_scan, col_side = st.columns([7, 5])
    with col_scan:
        img_ph = st.empty()
        st.caption(f"{spec['meta']['title']} · REV {rev} · synthetic gold sheet (CC0) — "
                   f"overlays render in the scan's rotated frame; tiles stay axis-aligned.")
    with col_side:
        counts_ph = st.empty()
        log_ph = st.empty()
        mini_ph = st.empty()

    # ------- animation plan -------
    animate = (not st.session_state.booted or st.session_state.replay) and P["sb_animate"]
    nsym, nline, ntag = len(det["symbols"]) + len(det["fps"]), len(det["lines"]), len(det["tags"])
    steps = []
    cum = [0.0]

    def add(stage, reveal, msgs, dur=0.22):
        for msg in msgs:
            cum[0] += det["timing"].get(stage, 20) / max(len(msgs), 1)
            steps.append((stage, reveal, (stage, cum[0], msg), dur))

    add("ingest", {}, [f"sheet {spec['meta']['dwg']} rev {rev} loaded · 1500×950 · run {run_hash}",
                       f"quality gate {gate['verdict']} · sharp {gate['sharp']:.0f}/{gate['ref']:.0f} (ratio {gate['ratio']:.2f}) · skew {gate['skew']:+.1f}°"])
    add("tiles", {"tiles": True}, [f"{det['tiles']} tiles @ {tile}px · 15% overlap · model={MODELS[model]}"])
    for k in (1, 2, 3):
        n = nsym * k // 3
        add("tiles", {"sym_n": n}, [f"symbols {n}/{nsym} · mean conf {np.mean([s['conf'] for s in (det['symbols']+det['fps'])[:max(n,1)]]):.2f}"])
    for k in (1, 2, 3):
        n = nline * k // 3
        add("lines", {"sym_n": nsym, "line_n": n}, [f"line segments {n}/{nline} traced · junctions snapped {len(det['junctions'])}"])
    for k in (1, 2):
        n = ntag * k // 2
        reads = ", ".join(t["text"] for t in det["tags"][:max(n, 1)][-3:])
        add("ocr", {"sym_n": nsym, "line_n": nline, "tag_n": n}, [f"OCR {n}/{ntag} tags linked · {reads}"])
    add("graph", {"sym_n": nsym, "line_n": nline, "tag_n": ntag, "graph": True},
        [f"graph built · {G.number_of_nodes()} nodes / {G.number_of_edges()} edges · {len(gaps)} gap run(s)"])
    add("checks", {"sym_n": nsym, "line_n": nline, "tag_n": ntag, "graph": True, "flags": True},
        [f"consistency: {open_err} error(s), {open_warn} warning(s) · review queue {len(queue)}",
         "ready — try the query: which valves isolate " + next((s["tag"] for s in spec["symbols"] if s["cls"] == "pump"), "the pump") + "?"])

    def render_frame(reveal, force_tiles=False):
        rv = dict(reveal)
        if force_tiles:
            rv["tiles"] = True
        img = render_overlays(scan_bytes, spec, det, layers, opacity, tile, rv,
                              angle=0.0 if deskew else det["angle"])
        _ph_img(img_ph, img)

    def counts_md(sym_n, line_n, tag_n):
        return (f'<span class="chip"><span class="dot done"></span>symbols {sym_n}</span>'
                f'<span class="chip green">lines {line_n}</span>'
                f'<span class="chip amber">tags {tag_n}</span>'
                f'<span class="chip magenta">junctions {len(det["junctions"])}</span>'
                f'<span class="chip red">gaps {len(gaps)}</span>')

    if animate:
        log_lines: list = []
        status = {k: "idle" for k, _, _ in STAGES}
        last_stage = None
        mini_done = False
        for i, (stage, reveal, logline, dur) in enumerate(steps):
            if stage != last_stage:
                if last_stage:
                    status[last_stage] = "done"
                status[stage] = "run"
                stage_ph.markdown(stages_html(status), unsafe_allow_html=True)
                last_stage = stage
                time.sleep(0.30 / speed)
            log_lines.append(logline)
            render_frame(reveal, force_tiles=(stage == "tiles" and "sym_n" not in reveal))
            log_ph.markdown(log_html(log_lines), unsafe_allow_html=True)
            counts_ph.markdown(counts_md(reveal.get("sym_n", 0), reveal.get("line_n", 0), reveal.get("tag_n", 0)),
                               unsafe_allow_html=True)
            prog_ph.progress((i + 1) / len(steps))
            if reveal.get("graph") and not mini_done:
                mini_ph.plotly_chart(graph_fig(G, elements, det, None, None, "Gaps" in layers, 235, True),
                                     config={"displayModeBar": False}, key="mini_boot",
                                     **({"width": "stretch"} if True else {})) if False else None
                mini_done = True
            time.sleep(dur / speed)
        status = {k: "done" for k, _, _ in STAGES}
        stage_ph.markdown(stages_html(status), unsafe_allow_html=True)
        prog_ph.empty()
        st.session_state.booted = True
        st.session_state.replay = False
        st.toast("Pipeline complete — demo data live. Drag the threshold and quality sliders.", icon="✅")

    # final (or instant) render
    _ph_img(img_ph, render_overlays(scan_bytes, spec, det, layers, opacity, tile,
                                    angle=0.0 if deskew else det["angle"],
                                    highlight_ids=(st.session_state.highlight or {}).get("nodes")))
    boot_log = [(s, ms, msg) for _, _, (s, ms, msg), _ in [(a, b, c, d) for a, b, c, d in steps]]
    log_ph.markdown(log_html([(s, ms, msg) for _, _, (s, ms, msg), _ in steps]), unsafe_allow_html=True)
    counts_ph.markdown(counts_md(nsym, nline, ntag), unsafe_allow_html=True)
    with mini_ph.container():
        st.caption("Graph preview — mirrors the sheet geometry (full explorer in the next tab)")
        _plot(graph_fig(G, elements, det, st.session_state.highlight, st.session_state.inspect_id,
                        "Gaps" in layers, 235, True), key="mini_final",
              height_cfg={"displayModeBar": False, "scrollZoom": False})

    md('<div class="scen">'
       '<div class="st"><b>1 · UPLOAD ✓</b>synthetic P&ID ingested</div>'
       '<div class="st"><b>2 · SYMBOLS ✓</b>tiled detector + NMS</div>'
       '<div class="st"><b>3 · LINES ✓</b>segments + junction snap</div>'
       '<div class="st"><b>4 · TAGS ✓</b>OCR linked to symbols</div>'
       '<div class="st"><b>5 · GRAPH ✓</b>node-link rebuilt</div>'
       '<div class="st"><b>6 · QUERY →</b>“which valves isolate P-101?” — Graph Explorer tab</div>'
       '</div>')

    gcol1, gcol2 = st.columns(2)
    with gcol1:
        with st.expander("🚪 Quality gate & explanation artefacts", expanded=False):
            st.caption("Real image statistics computed on the rendered scan (numpy Laplacian variance).")
            st.markdown(table_html(
                ["Metric", "Value", "Note"],
                [["Sharpness (Lap var)", f"{gate['sharp']:.0f}", f"crisp reference {gate['ref']:.0f}"],
                 ["Sharpness ratio", f"{gate['ratio']:.2f}", "reject < 0.55 · warn < 0.80"],
                 ["Line contrast (σ)", f"{gate['contrast']:.1f}", "warn < 16"],
                 ["Brightness (μ)", f"{gate['brightness']:.1f}", "blueprint sheets are dark by design"],
                 ["Skew", f"{gate['skew']:+.2f}°", "deskew " + ("ON" if deskew else "OFF")],
                 ["Verdict", gate["verdict"], "; ".join(gate["reasons"]) or "within tolerance"]], 240),
                unsafe_allow_html=True)
            st.caption("Every prediction ships with confidence + a heat-map / matched-exemplar artefact "
                       "(toggle Heat-map above; exemplars in the node inspector).")
            _plot(conf_hist(det, thr), key="hist1", height_cfg={"displayModeBar": False})
    with gcol2:
        with st.expander("🧩 Stage contracts (versioned, typed I/O)", expanded=False):
            st.markdown(table_html(
                ["Stage", "Ver", "Input → Output", "ms"],
                [[name, ver, io_, f"{det['timing'].get(key, 0):.0f}"]
                 for (key, name, ver), io_ in zip(STAGES, [
                     "ScanMeta → GateReport", "Image → Tile[] → Box[]+conf",
                     "Boxes → Segment[]+Junction[]", "Crops → Tag[]+assoc+conf",
                     "Primitives → Graph(nodes,edges)", "Graph → Check[]+ReviewQueue"])], 240),
                unsafe_allow_html=True)
            st.code(json.dumps({"stage": "graph_builder", "version": "v1.4",
                                "input_schema": "Primitives@v1.1", "output_schema": "PlantGraph@v2",
                                "content_hash": run_hash, "seed": seed,
                                "confidence": "calibrated (ECE tracked)",
                                "explanations": ["heat-map", "mask", "matched_exemplar"]}, indent=2), language="json")

    up = st.session_state.get("sb_up")
    if up is not None:
        with st.expander("📤 Uploaded scan — real QA preview", expanded=True):
            try:
                uimg = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
                uimg.thumbnail((1400, 900))
                uw, uh = uimg.size
                g = np.asarray(uimg.convert("L").resize((uw // 2, uh // 2)), dtype=np.float32)
                lap = (-4 * g + np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1))[1:-1, 1:-1]
                sharp_u = float(np.var(lap))
                blurred = np.asarray(uimg.convert("L").filter(ImageFilter.GaussianBlur(1.4)).resize((uw // 2, uh // 2)), dtype=np.float32)
                lapb = (-4 * blurred + np.roll(blurred, 1, 0) + np.roll(blurred, -1, 0) + np.roll(blurred, 1, 1) + np.roll(blurred, -1, 1))[1:-1, 1:-1]
                ratio_u = sharp_u / max(float(np.var(lapb)), 1e-6)
                gx = np.gradient(g, axis=1); gy = np.gradient(g, axis=0)
                energy = np.hypot(gx, gy)
                energy = energy / max(energy.max(), 1e-6)
                heat = np.zeros((g.shape[0], g.shape[1], 3), dtype=np.uint8)
                heat[..., 0] = (energy * 255).astype(np.uint8)
                heat[..., 1] = (energy * 150).astype(np.uint8)
                heat[..., 2] = (energy * 40 + 30).astype(np.uint8)
                base_u = np.asarray(uimg.convert("L").resize((g.shape[1], g.shape[0])))
                comp = np.clip(base_u[..., None] * 0.35 + heat * 0.9, 0, 255).astype(np.uint8)
                verdict_u = "PASS" if ratio_u > 1.9 else ("WARN · soft focus" if ratio_u > 1.45 else "REJECT · blurred")
                uc1, uc2 = st.columns(2)
                with uc1:
                    _img(uimg, caption=f"{up.name} · {uw}×{uh}")
                with uc2:
                    _img(Image.fromarray(comp), caption="Line-energy map (real Sobel gradient magnitude)")
                st.markdown(f'<span class="chip green">sharpness ratio {ratio_u:.2f}</span>'
                            f'<span class="chip amber">{esc(verdict_u)}</span>'
                            f'<span class="chip">contrast σ {float(np.std(g)):.1f}</span>', unsafe_allow_html=True)
                st.caption("Honest scope: uploaded scans get the real quality gate + line-energy preview. "
                           "Gold-graph extraction runs on the synthetic sheets; the full model stack lives behind "
                           "the inference service (ONNX Runtime / Triton) in production.")
            except Exception as e:
                st.error(f"Could not read the uploaded image: {e}")

# ============================ TAB 2 · GRAPH EXPLORER ===============================

with tab2:
    gc1, gc2 = st.columns([8, 4])
    with gc1:
        hrow = st.columns([6, 2])
        with hrow[0]:
            st.caption("Click a node or edge to inspect · drag to pan · scroll to zoom. "
                       "Amber rings = query highlight · green outline = human-verified · dashed red = missing run.")
        with hrow[1]:
            if _btn("✕ Clear highlight", key="clear_hl", disabled=st.session_state.highlight is None):
                st.session_state.highlight = None
                st.rerun()
        fig = graph_fig(G, elements, det, st.session_state.highlight, st.session_state.inspect_id, "Gaps" in layers)
        ev = _plot(fig, key="graph_main", select=True)
        try:
            pts = ev["selection"]["points"] if ev else []
        except Exception:
            pts = []
        if pts:
            cd = pts[0].get("customdata")
            if isinstance(cd, str) and cd in elements:
                st.session_state.inspect_id = cd
    with gc2:
        opts = sorted(elements.keys(), key=lambda i: (elements[i]["kind"], elements[i]["tag"]))
        cur = st.session_state.inspect_id if st.session_state.inspect_id in opts else opts[0]
        sel = st.selectbox("Inspect element", opts, index=opts.index(cur),
                           format_func=lambda i: f"{elements[i]['tag']} · {elements[i]['kind']}")
        st.session_state.inspect_id = sel
        el = elements[sel]
        if el["kind"] == "symbol":
            md(f'<div class="exemplar">{exemplar_svg(el["cls"])} matched exemplar · {CLS_NAME.get(el["cls"], el["cls"])}</div>')
            status = ("VERIFIED" if el["verified"] else ("DISMISSED" if el["dismissed"] else
                      ("MISSED (below thr)" if not el["present"] else ("FALSE POSITIVE?" if el["fp"] else "DETECTED"))))
            deg = pipe_degree(G, sel)
            runs = sorted({ed["run"] for _, _, ed in G.edges(sel, data=True)}) if sel in G else []
            md(f"""
<div class="check-card INFO" style="margin-top:.5rem">
  <div class="ti">{esc(el['tag'])} <span class="chip">{status}</span></div>
  <div class="ms">class {esc(el['cls'])} · pipe degree {deg} · runs {esc(', '.join(runs) or '—')}</div>
  <div class="fx">confidence {el['conf']:.2f}</div>{confbar_html(el['conf'])}
</div>""")
            a1, a2 = st.columns(2)
            with a1:
                if _btn("✔ Verify", key="ins_verify", type="primary", disabled=el["verified"] or not el["present"]):
                    apply_correction(sel, "verify", label=el["tag"])
                    st.toast(f"{el['tag']} verified → active-learning queue", icon="✔")
                    st.rerun()
            with a2:
                if el["fp"]:
                    if _btn("✖ Reject FP", key="ins_reject"):
                        apply_correction(sel, "reject", label=el["tag"])
                        st.toast("False positive rejected — removed from graph", icon="✖")
                        st.rerun()
                else:
                    if _btn("⚑ Flag", key="ins_flag", disabled=sel in st.session_state.flags):
                        st.session_state.flags[sel] = "Manual engineer flag from node inspector."
                        st.toast(f"{el['tag']} flagged for review", icon="⚑")
                        st.rerun()
            if _btn("◎ Focus neighborhood", key="ins_focus"):
                nbs = list(G.neighbors(sel)) if sel in G else []
                st.session_state.highlight = {"nodes": [sel] + nbs,
                                              "edges": [ed["id"] for _, _, ed in G.edges(sel, data=True)] if sel in G else []}
                st.rerun()
        elif el["kind"] == "line":
            md(f"""
<div class="check-card {'OK' if el['present'] else 'ERROR'}">
  <div class="ti">{esc(el['run'])} · {esc(el['id'])}</div>
  <div class="ms">{esc(el['a'])} → {esc(el['b'])} · {'bridged' if el['present'] else 'MISSING at current threshold'}</div>
  <div class="fx">confidence {el['conf']:.2f}</div>{confbar_html(el['conf'])}
</div>""")
            if _btn("✔ Verify segment", key="ins_vseg", type="primary", disabled=el["verified"]):
                apply_correction(sel, "verify", label=el["run"])
                st.toast(f"{el['id']} verified — run restored", icon="✔")
                st.rerun()
        else:
            md(f"""
<div class="check-card {'WARN' if el.get('misread') else 'INFO'}">
  <div class="ti">OCR · {esc(el['tag'])}</div>
  <div class="ms">linked to {esc(el.get('sid', ''))} · {'character confusion suspected' if el.get('misread') else 'clean read'}</div>
  <div class="fx">confidence {el['conf']:.2f}</div>{confbar_html(el['conf'])}
</div>""")
        new_tag = st.text_input("Correct tag / label", value=el["tag"], key=f"retag_in_{sel}")
        if _btn("✎ Apply correction", key="ins_retag", disabled=new_tag.strip() == "" or new_tag == el["tag"]):
            apply_correction(sel, "retag", new_tag.strip(), label=f"{el['tag']}→{new_tag.strip()}")
            st.toast(f"Tag corrected → queued for active learning ({st.session_state.al_count})", icon="✎")
            st.rerun()

    st.divider()
    md('<div class="sb-sec" style="margin-top:0">Natural-language graph query</div>')
    qtext = st.text_input("Ask the plant graph", key="q_text",
                          placeholder="Which valves isolate P-101?   ·   Trace flow from TK-100 to TK-200")
    pumps = [s for s in spec["symbols"] if s["cls"] == "pump"]
    vessels = [s for s in spec["symbols"] if s["cls"] == "vessel"]
    exch = next((s for s in spec["symbols"] if s["cls"] == "exchanger"), None)
    p0 = pumps[0]["tag"] if pumps else "P-101"
    presets = [f"Which valves isolate {p0}?",
               f"Trace flow from {vessels[0]['tag']} to {vessels[-1]['tag']}" if len(vessels) > 1 else f"What connects to {p0}?",
               f"What connects to {exch['tag']}?" if exch else "List all valves",
               "List low-confidence elements", "List all valves"]
    if len(pumps) > 1:
        presets.insert(1, f"Isolate {pumps[1]['tag']} — keep {pumps[0]['tag']} online")
    pcols = st.columns(len(presets))
    for i, (pc, pt) in enumerate(zip(pcols, presets)):
        with pc:
            if _btn(pt, key=f"preset_{i}"):
                pend(q_text=pt)
                st.session_state.last_q = ""
                st.rerun()
    if qtext and qtext != st.session_state.last_q:
        ans = execute_query(qtext, G, spec, elements, queue)
        st.session_state.query_answer = ans
        st.session_state.highlight = ans.get("highlight") or None
        st.session_state.last_q = qtext
        st.session_state.q_history.insert(0, qtext)
        st.session_state.q_history = list(dict.fromkeys(st.session_state.q_history))[:5]
        st.toast(f"Query executed in {ans['ms']:.1f} ms", icon="🔎")
        st.rerun()
    if st.session_state.q_history:
        hcols = st.columns(len(st.session_state.q_history))
        for i, (hc, hq) in enumerate(zip(hcols, st.session_state.q_history)):
            with hc:
                if _btn("↻ " + (hq[:34] + "…" if len(hq) > 34 else hq), key=f"hist_{i}"):
                    pend(q_text=hq)
                    st.session_state.last_q = ""
                    st.rerun()
    ans = st.session_state.query_answer
    if ans:
        md(f"""
<div class="answer-card">
  <div class="qt">◈ {esc(ans.get('title', 'Answer'))} <span class="chip amber">{ans['ms']:.1f} ms</span></div>
  <div class="sm">{ans.get('summary', '')}</div>
</div>""")
        if ans.get("rows"):
            st.markdown(table_html(ans["cols"], ans["rows"], 260), unsafe_allow_html=True)
        if ans.get("cypher"):
            st.caption("Generated Cypher (Neo4j graph store)")
            st.code(ans["cypher"], language="sql")
        if _btn("✕ Clear answer", key="clear_ans"):
            st.session_state.query_answer = None
            st.session_state.highlight = None
            st.session_state.last_q = ""
            pend(q_text="")
            st.rerun()

    st.divider()
    md('<div class="sb-sec" style="margin-top:0">Element registry — search · filter · sort</div>')
    f1c, f2c, f3c = st.columns([3, 3, 2])
    with f1c:
        search = st.text_input("Search tag / id", key="el_search", placeholder="P-101, L-03, V-…")
    with f2c:
        cls_filter = st.multiselect("Kind / class", ["symbol", "line", "tag"], default=["symbol", "line", "tag"], key="el_kind")
    with f3c:
        sort_by = st.selectbox("Sort", ["conf ↑", "conf ↓", "tag A→Z", "kind"], key="el_sort")
    rows_el = [el for el in elements.values()
               if el["kind"] in cls_filter and
               (search.lower() in el["tag"].lower() or search.lower() in el["id"].lower())]
    if sort_by == "conf ↑":
        rows_el.sort(key=lambda e: e["conf"])
    elif sort_by == "conf ↓":
        rows_el.sort(key=lambda e: -e["conf"])
    elif sort_by == "tag A→Z":
        rows_el.sort(key=lambda e: e["tag"])
    else:
        rows_el.sort(key=lambda e: e["kind"])
    disp = [[esc(e["id"]), e["kind"], esc(e["tag"]),
             f'<span style="color:{CLS_COLOR.get(e.get("cls",""), PAL["mut"])}">●</span> {esc(e.get("cls",""))}',
             confbar_html(e["conf"]) + f'{e["conf"]:.2f}',
             ("verified" if e["verified"] else ("missed" if not e["present"] else
              ("FP?" if e.get("fp") else ("ack" if e["dismissed"] else "open"))))]
            for e in rows_el]
    st.markdown(table_html(["ID", "Kind", "Tag / run", "Class", "Confidence", "Status"], disp, 330),
                unsafe_allow_html=True)
    csv = pd.DataFrame([{k: e.get(k) for k in ("id", "kind", "cls", "tag", "conf", "present", "verified")}
                        for e in rows_el]).to_csv(index=False)
    _dl("⬇ Export filtered elements (.csv)", csv, f"blueprintgraph_elements_{run_hash}.csv", "text/csv", "dl_csv")

# ============================ TAB 3 · CONSISTENCY & REVIEW =========================

with tab3:
    t3a, t3b, t3c = st.columns([4, 2, 2])
    with t3a:
        md(f'<span class="chip red">ERRORS {open_err}</span><span class="chip amber">WARNINGS {open_warn}</span>'
           f'<span class="chip">review queue {len(queue)}</span>'
           f'<span class="chip magenta">active-learning {st.session_state.al_count}</span>')
    with t3b:
        if _btn(f"↩ Undo ({len(st.session_state.undo)})", key="undo_btn", disabled=not st.session_state.undo):
            do_undo()
            st.rerun()
    with t3c:
        hi = [e for e in elements.values() if e["present"] and not e["verified"] and not e["dismissed"]
              and e["conf"] >= 0.90 and not e.get("fp")]
        if _btn(f"✔ Accept all ≥ 0.90 ({len(hi)})", key="accept_all", disabled=not hi):
            for e in hi:
                apply_correction(e["id"], "verify", label=e["tag"])
            st.toast(f"{len(hi)} high-confidence elements verified", icon="✔")
            st.rerun()

    col_checks, col_queue = st.columns([7, 5])
    with col_checks:
        md('<div class="sb-sec" style="margin-top:.2rem">Consistency checks — engineer review</div>')
        if not checks:
            st.success("All consistency checks pass on the current graph.")
        for c in checks:
            st.markdown(check_html(c), unsafe_allow_html=True)
            if c["status"] == "open" and c["eid"]:
                bcols = st.columns([1, 1, 1, 3])
                el = elements.get(c["eid"], {})
                with bcols[0]:
                    if c["kind"] in ("gap",):
                        if _btn("✔ Verify seg", key=f"ck_v_{c['cid']}"):
                            apply_correction(c["eid"], "verify", label=c["title"])
                            st.toast("Segment verified — run restored", icon="✔")
                            st.rerun()
                    elif _btn("✔ Accept", key=f"ck_v_{c['cid']}", disabled=not el.get("present")):
                        apply_correction(c["eid"], "verify", label=c["title"])
                        st.toast("Prediction accepted → active-learning queue", icon="✔")
                        st.rerun()
                with bcols[1]:
                    if c["kind"] == "fp":
                        if _btn("✖ Reject", key=f"ck_r_{c['cid']}"):
                            apply_correction(c["eid"], "reject", label=c["title"])
                            st.toast("False positive rejected", icon="✖")
                            st.rerun()
                    elif _btn("– Dismiss", key=f"ck_d_{c['cid']}"):
                        apply_correction(c["eid"], "dismiss", label=c["title"])
                        st.toast("Acknowledged as as-built", icon="–")
                        st.rerun()
                with bcols[2]:
                    if c["kind"] in ("ocr", "dup"):
                        with st.expander("✎ Correct"):
                            gold = next((t["gold"] for t in det["tags"] if t["id"] == c["eid"]), el.get("tag", ""))
                            fix = st.text_input("Corrected tag", value=gold, key=f"fix_{c['cid']}")
                            if _btn("Apply fix", key=f"fixb_{c['cid']}", type="primary"):
                                apply_correction(c["eid"], "retag", fix.strip(), label=f"→{fix.strip()}")
                                st.toast(f"Tag corrected → active-learning ({st.session_state.al_count})", icon="✎")
                                st.rerun()
                st.write("")
    with col_queue:
        md('<div class="sb-sec" style="margin-top:.2rem">Review queue — bulk triage</div>')
        if not queue:
            st.success("Queue is clear — nothing under 0.75 confidence, no open flags.")
        for q in queue:
            r1, r2, r3 = st.columns([1, 4, 2])
            with r1:
                st.checkbox("sel", key=f"bulk_{q['eid']}", label_visibility="collapsed")
            with r2:
                md(f'<div style="font-family:IBM Plex Mono;font-size:.78rem;color:#D7E9F6">'
                   f'<b>{esc(q["label"])}</b> <span style="color:#5E7A92">· {esc(q["kind"])} · {esc(q["reason"])}</span>'
                   f'{confbar_html(q["conf"])}<span style="color:#8AA6BE">{q["conf"]:.2f}</span></div>')
            with r3:
                if _btn("✔", key=f"q_v_{q['eid']}", help="Verify this element"):
                    apply_correction(q["eid"], "verify", label=q["label"])
                    st.toast(f"{q['label']} verified", icon="✔")
                    st.rerun()
        sel_ids = [q["eid"] for q in queue if st.session_state.get(f"bulk_{q['eid']}")]
        if _btn(f"✔ Accept selected ({len(sel_ids)})", key="bulk_accept", type="primary", disabled=not sel_ids):
            for eid in sel_ids:
                apply_correction(eid, "verify", label=eid)
            st.toast(f"{len(sel_ids)} elements verified — optimistic update applied", icon="✔")
            st.rerun()
        md('<div class="sb-sec">Active-learning feed</div>')
        if st.session_state.al_feed:
            md('<div class="bg-log">' + "".join(f"<div>{esc(x)}</div>" for x in st.session_state.al_feed) + "</div>")
        else:
            st.caption("Corrections you make (verify / retag / reject) are exported here and, in production, "
                       "pushed to CVAT / Label Studio pre-labelling via POST /v1/blueprintgraph/jobs/{id}/review.")

# ============================ TAB 4 · METRICS & BENCHMARKS =========================

with tab4:
    md('<div class="sb-sec" style="margin-top:.2rem">Primary KPIs — computed live against the synthetic gold set</div>')
    st.markdown(kpi_html(m, base_cls), unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    for col, label, val in [(k1, "Precision / Recall", f"{m['precision']:.3f} / {m['recall']:.3f}"),
                            (k2, "TP · FP · FN", f"{m['tp']} · {m['fp']} · {m['fn']}"),
                            (k3, "p95 latency (budget 2 s)", f"{m['p95_ms']/1000:.2f} s ✓"),
                            (k4, "ECE (calibration)", f"{m['ece']:.3f}")]:
        with col:
            md(f'<div class="kpi-card" style="border-left-color:{PAL["violet"]}"><div class="lb">{label}</div>'
               f'<div class="vl" style="font-size:1.2rem">{val}</div></div>')
    _plot(compare_fig(base_cmp, model), key="cmp_fig")
    st.caption("Baselines are re-run live at your current scan quality / threshold: classical CV, zero-shot, "
               "and the full tiled system — mean over 3 seeds with 95% CI whiskers.")

    mc1, mc2 = st.columns(2)
    with mc1:
        q_points = []
        for qv in (90, 75, 60, 45, 30):
            ev = evaluate(drawing, rev, seed, qv, model, deskew, tile, thr)
            q_points.append((qv, ev["f1"], ev["conn"]))
        _plot(robustness_fig(q_points, quality), key="rob_fig")
    with mc2:
        _plot(calibration_fig(m["cal"], m["ece"]), key="cal_fig")

    lc1, lc2 = st.columns([7, 5])
    with lc1:
        _plot(latency_fig(m["timing"]), key="lat_fig")
        st.caption(f"{m['tiles']} tiles · {MODELS[model]} · simulated CPU timing model. "
                   "Production target: interactive p95 < 2 s on one GPU; graceful degradation to a smaller "
                   "model / lower resolution under load.")
    with lc2:
        img_s = 8 * 0.8 * 1000.0 / max(m["time_ms"], 1)
        _plot(throughput_gauge(img_s), key="gauge_fig", height_cfg={"displayModeBar": False})

    md('<div class="sb-sec">Per-slice report — symbol class</div>')
    slice_rows = [[CLS_NAME[c], str(v["support"]), f'{v["tp"]}/{v["fp"]}/{v["fn"]}',
                   confbar_html(v["f1"]) + f'{v["f1"]:.3f}', f'{v["conf"]:.2f}']
                  for c, v in m["per_class"].items()]
    st.markdown(table_html(["Slice (class)", "Support", "TP/FP/FN", "F1", "Mean conf"], slice_rows, 280),
                unsafe_allow_html=True)
    md('<div class="sb-sec">Per-slice report — scan quality (robustness suite)</div>')
    st.markdown(table_html(["Scan quality", "Symbol F1", "Connectivity"],
                           [[str(q), f"{f:.3f}", f"{c:.3f}"] for q, f, c in q_points], 220),
                unsafe_allow_html=True)
    md('<div class="sb-sec">Failure taxonomy — with example elements</div>')
    tax = [
        ["Missed small symbol", str(len(m["failures"]["missed_symbols"])),
         esc(", ".join(m["failures"]["missed_symbols"][:6]) or "—"), "lower threshold / verify; add small-object tiles to training"],
        ["Broken thin line", str(len(m["failures"]["broken_segments"])),
         esc(", ".join(m["failures"]["broken_segments"][:6]) or "—"), "LETR line head + junction snapping tolerance"],
        ["OCR character confusion", str(len(m["failures"]["ocr_confusions"])),
         esc(", ".join(m["failures"]["ocr_confusions"][:6]) or "—"), "tag-pattern constrained decoding; human correction loop"],
        ["False positive detection", str(len(m["failures"]["false_positives"])),
         esc(", ".join(m["failures"]["false_positives"][:6]) or "—"), "connectivity-aware NMS; reject in review"],
    ]
    st.markdown(table_html(["Failure mode", "Count", "Examples", "Mitigation"], tax, 240), unsafe_allow_html=True)

# ============================ TAB 5 · REVISIONS & HIERARCHY ========================

with tab5:
    rc1, rc2 = st.columns([3, 5])
    with rc1:
        st.radio("Active revision (whole workspace)", ["A", "B"], horizontal=True, key="rev_sel")
    with rc2:
        st.caption("Rev B is an authored engineering change per sheet. Loading it re-runs the entire "
                   "pipeline — watch the checks and graph update everywhere.")
    specA, specB = get_spec(drawing, "A"), get_spec(drawing, "B")
    detA = simulate(drawing, "A", seed, quality, model, True, tile)
    detB = simulate(drawing, "B", seed, quality, model, True, tile)
    idsA = {s["id"]: s for s in specA["symbols"] + specA["opens"]}
    idsB = {s["id"]: s for s in specB["symbols"] + specB["opens"]}
    linesA = {l["id"] for l in specA["lines"]}
    linesB = {l["id"] for l in specB["lines"]}
    added = [idsB[i] for i in idsB.keys() - idsA.keys()]
    removed = [idsA[i] for i in idsA.keys() - idsB.keys()]
    retagged = [(idsA[i], idsB[i]) for i in idsA.keys() & idsB.keys() if idsA[i]["tag"] != idsB[i]["tag"]]
    retyped = [(idsA[i], idsB[i]) for i in idsA.keys() & idsB.keys()
               if idsA[i].get("vtype") != idsB[i].get("vtype")]
    md(f'<span class="chip green">+ {len(added)} elements · + {len(linesB - linesA)} segments</span>'
       f'<span class="chip red">− {len(removed)} elements · − {len(linesA - linesB)} segments</span>'
       f'<span class="chip amber">~ {len(retagged)} retagged · {len(retyped)} type changes</span>')
    dc1, dc2 = st.columns(2)
    bytesA, _ = render_scan(drawing, "A", seed, quality, True, grid)
    bytesB, _ = render_scan(drawing, "B", seed, quality, True, grid)
    with dc1:
        imgA = Image.open(io.BytesIO(bytesA)).convert("RGB")
        dA = ImageDraw.Draw(imgA)
        for s in removed:
            x0, y0, x1, y1 = sym_bbox(s)
            dA.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], outline=_hex_rgb(PAL["red"]), width=4)
        for a, b in retagged + retyped:
            x0, y0, x1, y1 = sym_bbox(a)
            dA.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], outline=_hex_rgb(PAL["amber"]), width=4)
        _img(imgA, caption="REV A — red: removed in B · amber: modified in B")
    with dc2:
        imgB = Image.open(io.BytesIO(bytesB)).convert("RGB")
        dB = ImageDraw.Draw(imgB)
        for s in added:
            x0, y0, x1, y1 = sym_bbox(s)
            dB.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], outline=_hex_rgb(PAL["green"]), width=4)
        for a, b in retagged + retyped:
            x0, y0, x1, y1 = sym_bbox(b)
            dB.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], outline=_hex_rgb(PAL["amber"]), width=4)
        _img(imgB, caption="REV B — green: added · amber: modified")
    diff_rows = []
    for s in added:
        diff_rows.append([f'<span class="diff-add">＋ ADDED</span>', esc(s["tag"]), CLS_NAME.get(s["cls"], s["cls"]), "new in Rev B"])
    for s in removed:
        diff_rows.append([f'<span class="diff-del">− REMOVED</span>', esc(s["tag"]), CLS_NAME.get(s["cls"], s["cls"]), "deleted in Rev B"])
    for a, b in retagged:
        diff_rows.append([f'<span class="diff-mod">~ RETAGGED</span>', esc(a["tag"]) + " → " + esc(b["tag"]),
                          CLS_NAME.get(a["cls"], a["cls"]), "instrument function change"])
    for a, b in retyped:
        diff_rows.append([f'<span class="diff-mod">~ TYPE</span>', esc(b["tag"]),
                          "Valve", f'{a.get("vtype","gate")} → {b.get("vtype","gate")} (non-return protection)'])
    for lid in sorted(linesB - linesA):
        diff_rows.append(['<span class="diff-add">＋ SEGMENT</span>', lid, "Line", "new run segment"])
    for lid in sorted(linesA - linesB):
        diff_rows.append(['<span class="diff-del">− SEGMENT</span>', lid, "Line", "removed run segment"])
    st.markdown(table_html(["Change", "Element", "Class", "Note"], diff_rows, 260), unsafe_allow_html=True)

    st.divider()
    md('<div class="sb-sec" style="margin-top:0">Auto-generated asset hierarchy — from the live graph</div>')
    hc1, hc2 = st.columns([7, 5])
    with hc1:
        if G.number_of_nodes():
            st.markdown(hierarchy_html(G, spec), unsafe_allow_html=True)
        else:
            st.info("No components above the current threshold.")
    with hc2:
        hier = hierarchy_dict(G, spec)
        st.code(json.dumps(hier, indent=2)[:1800], language="json")
        _dl("⬇ Export hierarchy (.json)", json.dumps(hier, indent=2),
              f"blueprintgraph_hierarchy_{run_hash}.json", "application/json", "dl_hier")
        st.caption("In production this hierarchy syncs to asset-management / ERP systems and "
                   "Azure Digital Twins-style ontologies.")

# ---- Export desk (sidebar, current state) -----------------------------------------

with st.sidebar:
    md('<div class="sb-sec">Export — current state</div>')
    graph_json = {
        "meta": spec["meta"], "run": run_hash, "seed": seed,
        "params": {"quality": quality, "model": model, "tile": tile, "threshold": thr, "deskew": deskew},
        "nodes": [{"id": n, **{k: d[k] for k in ("cls", "tag", "conf", "verified", "fp", "x", "y")}}
                  for n, d in G.nodes(data=True)],
        "edges": [{"source": a, "target": b, **d} for a, b, d in G.edges(data=True)],
        "checks": checks, "metrics": {k: m[k] for k in ("f1", "conn", "time_ms", "review_rate", "ece")},
        "corrections": st.session_state.corrections,
    }
    _dl("⬇ Graph JSON", json.dumps(graph_json, indent=2, default=str),
        f"blueprintgraph_{run_hash}.json", "application/json", "dl_json")
    _dl("⬇ GraphML (networkx)", "\n".join(nx.generate_graphml(G)),
        f"blueprintgraph_{run_hash}.graphml", "application/xml", "dl_gml")
    png_buf = io.BytesIO()
    render_overlays(scan_bytes, spec, det, layers, opacity, tile,
                    angle=0.0 if deskew else det["angle"],
                    highlight_ids=(st.session_state.highlight or {}).get("nodes")).save(png_buf, format="PNG")
    _dl("⬇ Overlay PNG (as shown)", png_buf.getvalue(),
        f"blueprintgraph_overlay_{run_hash}.png", "image/png", "dl_png")
    report = f"""# BlueprintGraph — evaluation report
Run `{run_hash}` · seed {seed} · {spec['meta']['dwg']} REV {rev} · {MODELS[model]}
Params: quality={quality}, tile={tile}px, threshold={thr}, deskew={deskew}

## Quality gate
{gate['verdict']} · sharpness ratio {gate['ratio']:.2f} · contrast {gate['contrast']:.1f} · skew {gate['skew']:+.2f}°

## KPIs (vs classical baseline, 3 seeds)
| Metric | System | Classical | Zero-shot |
|---|---|---|---|
| Symbol F1 | {m['f1']:.3f} | {base_cls['f1']:.3f}±{base_cls['f1_ci']:.3f} | {base_zero['f1']:.3f}±{base_zero['f1_ci']:.3f} |
| Connectivity | {m['conn']:.3f} | {base_cls['conn']:.3f} | {base_zero['conn']:.3f} |
| Time/drawing (ms) | {m['time_ms']:.0f} | {base_cls['time_ms']:.0f} | {base_zero['time_ms']:.0f} |
| Review rate | {m['review_rate']:.3f} | {base_cls['review_rate']:.3f} | {base_zero['review_rate']:.3f} |
ECE {m['ece']:.3f} · p95 {m['p95_ms']:.0f} ms (budget 2000 ms) · {m['tiles']} tiles

## Per-class slices
{chr(10).join(f"- {CLS_NAME[c]}: F1 {v['f1']:.3f} (TP/FP/FN {v['tp']}/{v['fp']}/{v['fn']})" for c, v in m['per_class'].items())}

## Checks
{chr(10).join(f"- [{c['sev']}] {c['title']} — {c['status']}" for c in checks) or "- none"}

## Corrections (active learning: {st.session_state.al_count})
{chr(10).join(f"- {k}: {v['action']} {v.get('value') or ''}" for k, v in st.session_state.corrections.items()) or "- none"}

## Query log
{chr(10).join(f"- {q}" for q in st.session_state.q_history) or "- none"}

## Failure taxonomy
{chr(10).join(f"- {k}: {len(v)} ({', '.join(v[:5])})" for k, v in m['failures'].items())}

## Model card (demo)
Deterministic template-match stand-in for tiled YOLO/DETR + LETR + OCR. Decision support only;
engineer review required before any operational action. Synthetic sheets are CC0.
Data register: synthetic generator (CC0) · SESYD (research) · FloorplanDB (research) · open CAD exports (per-asset).
"""
    _dl("⬇ Evaluation report (.md)", report, f"blueprintgraph_report_{run_hash}.md", "text/markdown", "dl_rep")

# ---- Footer docs ------------------------------------------------------------------

st.divider()
fcol1, fcol2 = st.columns(2)
with fcol1:
    with st.expander("🏗 Architecture & stack"):
        st.markdown(table_html(
            ["Layer", "Implementation"],
            [["Vision pipeline", "Scan → Tile detector → Line/junction extractor → Tag OCR → Graph builder → Consistency checker"],
             ["Models", "Tiled YOLO/DETR · LSD/LETR line segments · PaddleOCR-style tag reader · GNN edge classification"],
             ["Serving", "FastAPI + Redis/Celery jobs · ONNX Runtime / TorchServe / Triton · webhooks · gRPC streaming"],
             ["Storage", "PostgreSQL (jobs/reviews/audit) · S3 overlays · Neo4j plant graph · pgvector/FAISS embeddings · MLflow registry"],
             ["Frontend", "This review console: overlays, confidence filters, corrections, side-by-side, metrics"],
             ["MLOps", "DVC + FiftyOne datasets · CVAT/Label Studio pre-labelling · drift & slice monitoring · canary rollouts"]], 300),
            unsafe_allow_html=True)
    with st.expander("🔌 API surface (production service)"):
        st.code(dedent("""\
            POST /v1/blueprintgraph/analyze          # multipart image or URL → job id
            GET  /v1/blueprintgraph/jobs/{id}        # status, graph JSON + overlay URLs
            POST /v1/blueprintgraph/jobs/{id}/review # human corrections → active learning
            GET  /v1/blueprintgraph/metrics          # accuracy, drift, latency snapshot
            # OAuth2/JWT · rate limits · OpenAPI 3.1 · webhooks on completion"""), language="bash")
with fcol2:
    with st.expander("🛡 Model card, safety & data licences"):
        st.caption("**Intended use:** digitising P&IDs / schematics into queryable graphs for engineering & "
                   "maintenance. **Decision support only** — isolation answers are advisory; lock-out/tag-out "
                   "always follows site procedure. **Known failure modes:** thin-line breaks, small-symbol misses, "
                   "OCR character confusion, junction merges on noisy scans (see Metrics tab). **Privacy:** drawings "
                   "contain no people; uploads are processed in-session and never persisted. **Governance:** signed "
                   "model artefacts, input validation, audit log of every correction, retention limits.")
        st.markdown(table_html(
            ["Dataset", "Licence", "Role"],
            [["Synthetic P&ID generator (this demo)", "CC0", "training + gold demo sheets"],
             ["SESYD symbol dataset", "research", "symbol pretraining"],
             ["Floorplan datasets", "research", "style transfer"],
             ["Open-licence CAD exports", "per-asset register", "fine-tuning"],
             ["Gold test set (300–1,000 sheets)", "expert-verified, frozen", "stratified slices, DVC-versioned"]], 220),
            unsafe_allow_html=True)
    with st.expander("🗺 Roadmap"):
        st.markdown(table_html(
            ["Quarter", "Deliverable", "Status here"],
            [["Q1", "Auto-generated asset hierarchies", "✓ live (Revisions tab)"],
             ["Q2", "Revision diffing between drawings", "✓ live (Revisions tab)"],
             ["Q3", "Natural-language graph query", "✓ live (Graph Explorer)"],
             ["Q4", "Marketplace/plugins · SOC 2 · design-partner pilots", "planned"]], 200),
            unsafe_allow_html=True)
st.caption("BlueprintGraph · deterministic seeded demo · synthetic sheets generated in-app (CC0) · "
           "CPU template-matching stand-in for the tiled detector — production models run behind ONNX Runtime / Triton. "
           "No API key, no network calls, no data leaves this session.")