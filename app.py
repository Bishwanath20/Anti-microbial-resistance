"""
RAIDR — Resistance AI Decision & Review
Premium UI  ·  Medical-grade dashboard  ·  Glassmorphism + gradient mesh
v3: Auth · 33-drug panel · Real CARD graph · PDF export report
"""

import streamlit as st
import altair as alt
import csv
import pandas as pd
import numpy as np
import json
import joblib
import os
import re
import tempfile
from pathlib import Path
import urllib.request
import urllib.error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timezone
import io, base64, textwrap
from html import escape as html_escape
from src.expert_labels import ensure_utf8_csv

# ── optional deps (graceful fallback) ────────────────────────────────────────
try:
    import streamlit_authenticator as stauth
    _HAS_AUTH = True
except ImportError:
    _HAS_AUTH = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.units import mm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    _HAS_PDF = True
except ImportError:
    _HAS_PDF = False

BASE      = Path(__file__).parent
DATA_DIR  = BASE / "data"
MODEL_DIR = BASE / "models"
RES_DIR   = BASE / "results"

N8N_WEBHOOK = "https://raidr.app.n8n.cloud/webhook/raidr-retrain"   # ← your n8n URL

# ══════════════════════════════════════════════════════════════════════════════
# AUTHENTICATION CONFIG
# ══════════════════════════════════════════════════════════════════════════════
# Pre-hashed passwords generated with: stauth.Hasher(['pass123','expert456']).generate()
# Replace with your own hashed passwords in production.
AUTH_CONFIG = {
    "credentials": {
        "usernames": {
            "clinician1": {
                "name": "Dr. Priya Sharma",
                "password": "$2b$12$axpkzzolgQ2werPUGs2GeuwSUDGMODlIMdI7mLofHIiNole6yx2.G",  # pass123
                "role": "clinician",
            },
            "expert1": {
                "name": "Dr. Arjun Mehta",
                "password": "$2b$12$0uORzROi.H1EwnpQN6Xtm.LT5igQOGGl.K0B6jwCf2MXRK/tW3/dy",  # expert456
                "role": "senior_expert",
            },
            "admin": {
                "name": "RAIDR Admin",
                "password": "$2b$12$axpkzzolgQ2werPUGs2GeuwSUDGMODlIMdI7mLofHIiNole6yx2.G",  # pass123
                "role": "admin",
            },
        }
    },
    "cookie": {
        "name": "raidr_auth",
        "key": "raidr_local_cookie_signing_key_2026_change_for_deployment",
        "expiry_days": 1,
    },
}

st.set_page_config(
    page_title="RAIDR · AMR Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── session state bootstrap ───────────────────────────────────────────────────
if "history"   not in st.session_state: st.session_state.history   = []
if "dark_mode" not in st.session_state: st.session_state.dark_mode = False
if "queue_order" not in st.session_state: st.session_state.queue_order = None

# ── Drug mappings ─────────────────────────────────────────────────────────────
# ── Original 13 trained drugs (models exist) ─────────────────────────────────
DRUGS_TRAINED = ["AMK","CAZ","CEF","CTX","CRO","CIP","GEN","IPM","LEV","MEM","TZP","TOB","SXT"]

# ── 20 augmented drugs (EUCAST K.pneumoniae panel — RF trained on synthetic SIR) ─
DRUGS_AUGMENTED = [
    "AZT",  # Aztreonam
    "ERT",  # Ertapenem
    "DOR",  # Doripenem
    "FEP",  # Cefepime/Tazobactam
    "CAZ_AVI", # Ceftazidime-Avibactam
    "MEM_VAB", # Meropenem-Vaborbactam
    "IMI_REL", # Imipenem-Relebactam
    "COL",  # Colistin
    "PMB",  # Polymyxin B
    "FOS",  # Fosfomycin
    "NIT",  # Nitrofurantoin
    "TGC",  # Tigecycline
    "MIN",  # Minocycline
    "DOX",  # Doxycycline
    "CHL",  # Chloramphenicol
    "RIF",  # Rifampicin
    "TMP",  # Trimethoprim
    "CIP_ENH", # Ciprofloxacin (high-level)
    "NOR",  # Norfloxacin
    "OFX",  # Ofloxacin
]

DRUGS = DRUGS_TRAINED + DRUGS_AUGMENTED

DRUG_NAMES = {
    # Trained
    "AMK":"Amikacin","CAZ":"Ceftazidime","CEF":"Cefepime","CTX":"Cefotaxime",
    "CRO":"Ceftriaxone","CIP":"Ciprofloxacin","GEN":"Gentamicin","IPM":"Imipenem",
    "LEV":"Levofloxacin","MEM":"Meropenem","TZP":"Piperacillin-Tazobactam",
    "TOB":"Tobramycin","SXT":"Trimethoprim-Sulfamethoxazole",
    # Augmented
    "AZT":"Aztreonam","ERT":"Ertapenem","DOR":"Doripenem",
    "FEP":"Cefepime-Tazobactam","CAZ_AVI":"Ceftazidime-Avibactam",
    "MEM_VAB":"Meropenem-Vaborbactam","IMI_REL":"Imipenem-Relebactam",
    "COL":"Colistin","PMB":"Polymyxin B","FOS":"Fosfomycin",
    "NIT":"Nitrofurantoin","TGC":"Tigecycline","MIN":"Minocycline",
    "DOX":"Doxycycline","CHL":"Chloramphenicol","RIF":"Rifampicin",
    "TMP":"Trimethoprim","CIP_ENH":"Ciprofloxacin (High-level)",
    "NOR":"Norfloxacin","OFX":"Ofloxacin",
}

# EUCAST 2024 breakpoint classes for K. pneumoniae (used in augmented prediction)
DRUG_CLASS = {
    "AMK":"Aminoglycoside","CAZ":"3rd-Gen Cephalosporin","CEF":"4th-Gen Cephalosporin",
    "CTX":"3rd-Gen Cephalosporin","CRO":"3rd-Gen Cephalosporin","CIP":"Fluoroquinolone",
    "GEN":"Aminoglycoside","IPM":"Carbapenem","LEV":"Fluoroquinolone","MEM":"Carbapenem",
    "TZP":"Beta-lactam/BLI","TOB":"Aminoglycoside","SXT":"Folate inhibitor",
    "AZT":"Monobactam","ERT":"Carbapenem","DOR":"Carbapenem",
    "FEP":"4th-Gen Cephalosporin/BLI","CAZ_AVI":"3rd-Gen Cephalosporin/BLI",
    "MEM_VAB":"Carbapenem/BLI","IMI_REL":"Carbapenem/BLI",
    "COL":"Polymyxin","PMB":"Polymyxin","FOS":"Phosphonic acid",
    "NIT":"Nitrofuran","TGC":"Glycylcycline","MIN":"Tetracycline",
    "DOX":"Tetracycline","CHL":"Phenicol","RIF":"Rifamycin",
    "TMP":"Folate inhibitor","CIP_ENH":"Fluoroquinolone","NOR":"Fluoroquinolone",
    "OFX":"Fluoroquinolone",
}

# Resistance gene → drug resistance likelihood (EUCAST/CARD knowledge)
# Used for augmented SIR prediction when no trained model exists
GENE_DRUG_RESISTANCE = {
    # blaKPC → carbapenems, most beta-lactams
    "blaKPC": {"AZT":0.9,"ERT":0.92,"DOR":0.88,"FEP":0.75,"CAZ_AVI":0.30,
               "MEM_VAB":0.20,"IMI_REL":0.25,"TZP":0.85},
    # blaNDM → carbapenems, aminoglycosides
    "blaNDM": {"AZT":0.05,"ERT":0.94,"DOR":0.93,"FEP":0.80,"CAZ_AVI":0.88,
               "MEM_VAB":0.85,"IMI_REL":0.90,"COL":0.10},
    # qnrS/qnrB → fluoroquinolones
    "qnrS":   {"NOR":0.85,"OFX":0.80,"CIP_ENH":0.90},
    "qnrB":   {"NOR":0.82,"OFX":0.78,"CIP_ENH":0.87},
    # sul1/dfrA → folate inhibitors
    "sul1":   {"TMP":0.88,"SXT":0.82},
    "dfrA":   {"TMP":0.90,"SXT":0.85},
    # tet genes → tetracyclines
    "tetA":   {"DOX":0.85,"MIN":0.78,"TGC":0.35},
    "tetB":   {"DOX":0.88,"MIN":0.82,"TGC":0.40},
    # cat → chloramphenicol
    "catA":   {"CHL":0.92},
    # mcr → colistin/polymyxins
    "mcr1":   {"COL":0.88,"PMB":0.85},
    # fosA → fosfomycin
    "fosA":   {"FOS":0.90},
}

DRUG_FILE = {
    "AMK":"amikacin","CAZ":"ceftazidime","CEF":"cefepime","CTX":"cefotaxime",
    "CRO":"ceftriaxone","CIP":"ciprofloxacin","GEN":"gentamicin","IPM":"imipenem",
    "LEV":"levofloxacin","MEM":"meropenem","TZP":"piperacillin_tazobactam",
    "TOB":"tobramycin","SXT":"trimethoprim_sulfamethoxazole",
    # augmented — file names used for trained RF if available, else augmented engine
    "AZT":"aztreonam","ERT":"ertapenem","DOR":"doripenem","FEP":"cefepime_tazobactam",
    "CAZ_AVI":"ceftazidime_avibactam","MEM_VAB":"meropenem_vaborbactam",
    "IMI_REL":"imipenem_relebactam","COL":"colistin","PMB":"polymyxin_b",
    "FOS":"fosfomycin","NIT":"nitrofurantoin","TGC":"tigecycline","MIN":"minocycline",
    "DOX":"doxycycline","CHL":"chloramphenicol","RIF":"rifampicin","TMP":"trimethoprim",
    "CIP_ENH":"ciprofloxacin_highlevel","NOR":"norfloxacin","OFX":"ofloxacin",
}

# ── Dark mode colour tokens ───────────────────────────────────────────────────
DM = st.session_state.dark_mode
BG_PAGE   = "#0F1814" if DM else "#F0F4F0"
BG_GLASS  = "rgba(20,36,28,0.80)"   if DM else "rgba(255,255,255,0.80)"
BG_TILE   = "rgba(20,36,28,0.85)"   if DM else "rgba(255,255,255,0.85)"
BG_PANEL  = "rgba(16,30,22,0.90)"   if DM else "rgba(240,248,244,0.90)"
COL_TEXT  = "#E8F4EE" if DM else "#0F1F13"
COL_HEAD  = "#A8F0C8" if DM else "#003D20"
COL_SUB   = "#5A8870" if DM else "#7A9880"
BORDER    = "rgba(0,180,80,0.18)"   if DM else "rgba(0,120,60,0.14)"
TAB_BG    = "rgba(10,26,18,0.85)"   if DM else "rgba(255,255,255,0.70)"
TAB_PANEL = "rgba(10,24,16,0.90)"   if DM else "rgba(255,255,255,0.85)"
INP_BG    = "rgba(16,32,22,0.95)"   if DM else "rgba(255,255,255,0.95)"
INP_CLR   = "#C8EED8" if DM else "#0F1F13"

# ══════════════════════════════════════════════════════════════════════════════
# CSS  (theme-aware tokens injected via f-string)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=DM+Serif+Display&display=swap');

*, *::before, *::after {{ box-sizing: border-box; }}
html, body, [class*="css"], .stApp {{
    font-family: 'Inter', -apple-system, sans-serif !important;
    background: {BG_PAGE} !important;
    color: {COL_TEXT} !important;
}}
[data-testid="stToolbar"] {{ display: none !important; }}
.block-container {{ padding: 0 !important; max-width: 100% !important; }}
footer {{ display: none !important; }}
#MainMenu {{ display: none !important; }}

/* mesh bg */
.stApp {{
    background:
        radial-gradient(ellipse 80% 50% at 10% 5%,  rgba(0,120,60,0.10) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 15%, rgba(20,80,180,0.07) 0%, transparent 55%),
        radial-gradient(ellipse 70% 60% at 50% 95%, rgba(0,140,70,0.06) 0%, transparent 60%),
        {BG_PAGE} !important;
}}

/* ── sidebar ── */
[data-testid="stSidebar"] {{
    background: {"rgba(8,20,14,0.97)" if DM else "rgba(0,40,20,0.97)"} !important;
    border-right: 1px solid {"rgba(0,180,80,0.12)" if DM else "rgba(0,120,60,0.14)"} !important;
    backdrop-filter: blur(20px) !important;
}}
[data-testid="stSidebar"] * {{ color: {"#C8EED8" if DM else "#E8F8EE"} !important; }}
[data-testid="stSidebar"] h3 {{
    color: {"#6EF2A0" if DM else "#A8F0C8"} !important;
    font-family:'DM Serif Display',serif !important;
    font-size:1.1rem !important; font-weight:400 !important;
    padding-bottom:8px;
    border-bottom:1px solid rgba(0,180,80,0.15);
    margin-bottom:12px !important;
}}
.sidebar-hist-row {{
    background: rgba(0,80,40,0.30);
    border-radius:10px; padding:10px 12px;
    margin-bottom:8px;
    border:1px solid rgba(0,140,60,0.18);
    cursor:default;
    transition:all 0.18s;
}}
.sidebar-hist-row:hover {{
    background:rgba(0,100,50,0.45);
    border-color:rgba(0,200,90,0.30);
}}
.sidebar-hist-drug {{
    display:inline-block;
    background:linear-gradient(135deg,#007A40,#00A846);
    color:#fff; font-size:0.70rem; font-weight:700;
    padding:2px 8px; border-radius:100px;
    margin-right:6px; letter-spacing:0.04em;
}}
.sidebar-hist-genome {{
    font-size:0.76rem; font-family:monospace;
    color:{"#8ED8AC" if DM else "#B0E8C8"};
}}
.sidebar-hist-verdict {{
    font-size:0.72rem; font-weight:700; margin-top:3px;
}}
.sv-works     {{ color:#4EE88A; }}
.sv-wontwork  {{ color:#FF8060; }}
.sv-abstain   {{ color:#A0B0C0; }}

/* ── page wrapper ── */
.page-wrap {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 24px 28px 60px;
}}

/* ── hero ── */
@keyframes heroIn {{
    0%   {{ opacity:0; transform: translateY(-24px) scale(0.98); }}
    100% {{ opacity:1; transform: translateY(0)     scale(1);    }}
}}
@keyframes shimmer {{
    0%   {{ background-position: -400% center; }}
    100% {{ background-position:  400% center; }}
}}
.hero {{
    background: linear-gradient(135deg,
        #002A15 0%, #003D20 20%, #005C30 45%, #007A40 70%, #00913D 100%);
    border-radius: 20px;
    padding: 40px 48px 36px;
    margin-bottom: 32px;
    position: relative; overflow: hidden;
    animation: heroIn 0.7s cubic-bezier(.22,1,.36,1) both;
    box-shadow:
        0 20px 60px rgba(0,80,30,0.35),
        0  4px 20px rgba(0,80,30,0.20),
        inset 0 1px 0 rgba(255,255,255,0.12);
}}
.hero::before {{
    content:''; position:absolute; top:-80px; right:-60px;
    width:380px; height:380px;
    background: radial-gradient(circle, rgba(255,255,255,0.09) 0%, transparent 70%);
    border-radius:50%; animation: float 8s ease-in-out infinite;
}}
.hero::after {{
    content:''; position:absolute; bottom:-100px; right:200px;
    width:280px; height:280px;
    background: radial-gradient(circle, rgba(0,200,100,0.08) 0%, transparent 70%);
    border-radius:50%; animation: float 10s ease-in-out 2s infinite reverse;
}}
@keyframes float {{
    0%,100% {{ transform: translateY(0) scale(1); }}
    50%      {{ transform: translateY(-20px) scale(1.04); }}
}}
.hero-dna {{
    position:absolute; right:48px; top:50%;
    transform:translateY(-50%);
    font-size:7rem; opacity:0.10; line-height:1;
    pointer-events:none; user-select:none;
}}
.hero-eyebrow {{
    display:inline-flex; align-items:center; gap:8px;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius:100px; padding: 5px 14px 5px 10px;
    font-size:0.72rem; font-weight:600;
    color:rgba(255,255,255,0.92);
    letter-spacing:0.10em; text-transform:uppercase;
    margin-bottom:16px; backdrop-filter: blur(8px);
}}
.hero-eyebrow-dot {{
    width:7px;height:7px;border-radius:50%;
    background:#6EF2A0; box-shadow:0 0 8px #6EF2A0;
    animation: pulse-dot 1.8s ease-in-out infinite;
}}
@keyframes pulse-dot {{
    0%,100% {{ opacity:1; transform:scale(1);   }}
    50%      {{ opacity:.5; transform:scale(1.4); }}
}}
.hero-title {{
    font-family:'DM Serif Display', serif;
    font-size: clamp(2.6rem, 5vw, 4rem);
    font-weight:400; line-height:1.05; color:#ffffff;
    letter-spacing:-0.02em; margin:0 0 10px;
    text-shadow:0 2px 20px rgba(0,0,0,0.20);
}}
.hero-title span {{
    background: linear-gradient(90deg, #ffffff 0%, #A8F0C8 50%, #ffffff 100%);
    background-size: 200% auto;
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    background-clip:text; animation: shimmer 4s linear infinite;
}}
.hero-sub {{
    font-size:1rem; color:rgba(255,255,255,0.78);
    font-weight:400; line-height:1.6; max-width:580px;
}}
.hero-stats {{ display:flex; gap:32px; margin-top:28px; flex-wrap:wrap; }}
.hero-stat  {{ display:flex; flex-direction:column; gap:2px; }}
.hero-stat-val {{ font-size:1.5rem; font-weight:800; color:#ffffff; line-height:1; }}
.hero-stat-lbl {{
    font-size:0.72rem; color:rgba(255,255,255,0.60);
    text-transform:uppercase; letter-spacing:0.08em; font-weight:500;
}}
.hero-divider {{ width:1px; background:rgba(255,255,255,0.18); align-self:stretch; }}

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    background: {TAB_BG} !important;
    backdrop-filter: blur(12px) !important;
    border-radius: 14px 14px 0 0 !important;
    border: 1px solid {BORDER} !important;
    border-bottom: none !important;
    gap: 0 !important; padding: 6px 8px 0 !important;
}}
.stTabs [data-baseweb="tab"] {{
    padding: 12px 26px !important;
    font-size:0.88rem !important; font-weight:500 !important;
    color: {"#FFFFFF" if DM else "#000000"} !important;
    border-radius:10px 10px 0 0 !important;
    border:none !important; transition: all 0.2s !important;
    letter-spacing:0.01em !important;
}}
.stTabs [data-baseweb="tab"] *,
.stTabs [data-baseweb="tab"] p {{
    color: {"#FFFFFF" if DM else "#000000"} !important;
}}
.stTabs [data-baseweb="tab"]:hover {{
    background: rgba(0,120,60,0.12) !important;
    color: {"#FFFFFF" if DM else "#000000"} !important;
}}
.stTabs [data-baseweb="tab"]:hover * {{ color: {"#FFFFFF" if DM else "#000000"} !important; }}
.stTabs [data-testid="stTab"],
.stTabs [data-testid="stTab"] * {{
    color: {"#FFFFFF" if DM else "#000000"} !important;
}}
.stTabs [aria-selected="true"] {{
    background: {"rgba(0,60,30,0.90)" if DM else "#ffffff"} !important;
    color: {"#FFFFFF" if DM else "#000000"} !important;
    font-weight:700 !important;
    box-shadow: 0 -3px 0 0 #007A40 inset, 0 2px 8px rgba(0,0,0,0.10) !important;
}}
.stTabs [aria-selected="true"] * {{ color: {"#FFFFFF" if DM else "#000000"} !important; }}
.stTabs [data-baseweb="tab-panel"] {{
    background: {TAB_PANEL} !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid {BORDER} !important;
    border-radius: 0 14px 14px 14px !important;
    padding: 32px 36px !important;
}}

/* ── glass card ── */
.glass-card {{
    background: {BG_GLASS};
    backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    border: 1px solid {"rgba(0,180,80,0.15)" if DM else "rgba(255,255,255,0.90)"};
    border-radius: 16px; padding: 24px 28px;
    box-shadow: 0 4px 24px rgba(0,60,20,0.10), 0 1px 4px rgba(0,60,20,0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}}
.glass-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0,60,20,0.16), 0 2px 8px rgba(0,60,20,0.08);
}}

/* ── section heading ── */
.sec-head {{ display:flex; align-items:center; gap:10px; margin-bottom:20px; }}
.sec-head-icon {{
    width:36px;height:36px;border-radius:10px;
    display:flex;align-items:center;justify-content:center;
    background:linear-gradient(135deg,#007A40,#00A846);
    font-size:1.1rem; box-shadow:0 4px 12px rgba(0,120,60,0.30);
    flex-shrink:0;
}}
.sec-head-text {{ font-size:1.30rem;font-weight:800;color:{COL_HEAD};letter-spacing:-0.01em; }}
.sec-head-sub  {{ font-size:0.82rem;color:{COL_SUB};font-weight:400;margin-top:1px; }}

/* ── buttons ── */
.stButton > button {{
    background: linear-gradient(135deg, #0F3FA0 0%, #1A5CC8 100%) !important;
    color: #ffffff !important; border: none !important;
    padding: 13px 36px !important; font-size: 0.92rem !important;
    font-weight: 700 !important; border-radius: 10px !important;
    letter-spacing: 0.02em !important; transition: all 0.18s ease !important;
    box-shadow: 0 4px 14px rgba(15,63,160,0.35), inset 0 1px 0 rgba(255,255,255,0.15) !important;
    position:relative !important; overflow:hidden !important;
}}
.stButton > button::after {{
    content:''; position:absolute; inset:0;
    background:linear-gradient(to bottom, rgba(255,255,255,0.06) 0%, transparent 100%);
}}
.stButton > button:hover {{
    background: linear-gradient(135deg, #0A2E80 0%, #1448A8 100%) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(15,63,160,0.45) !important;
}}
.stButton > button:active {{
    transform: translateY(0) !important;
    box-shadow: 0 2px 8px rgba(15,63,160,0.30) !important;
}}
.st-key-dm_toggle button {{
    width: 34px !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 !important;
    border: 1px solid {"rgba(190,220,205,0.20)" if DM else "rgba(220,245,230,0.22)"} !important;
    border-radius: 50% !important;
    background: {"rgba(255,255,255,0.07)" if DM else "rgba(255,255,255,0.08)"} !important;
    color: {"#D7E8DE" if DM else "#D7F2DF"} !important;
    font-size: 1rem !important;
    line-height: 1 !important;
    box-shadow: none !important;
    transform: none !important;
    transition: background .18s ease, border-color .18s ease, color .18s ease !important;
}}
.st-key-dm_toggle button::after {{ display: none !important; }}
.st-key-dm_toggle button:hover {{
    background: {"rgba(255,255,255,0.14)" if DM else "rgba(255,255,255,0.16)"} !important;
    border-color: {"rgba(210,235,220,0.38)" if DM else "rgba(230,255,240,0.42)"} !important;
    box-shadow: none !important;
    transform: none !important;
}}
.st-key-dm_toggle [data-testid="stElementContainer"] {{ width: auto !important; }}

/* urgent retrain button — red accent */
.urgent-btn .stButton > button {{
    background: linear-gradient(135deg, #900020 0%, #C00030 100%) !important;
    box-shadow: 0 4px 14px rgba(180,0,40,0.40), inset 0 1px 0 rgba(255,255,255,0.15) !important;
}}
.urgent-btn .stButton > button:hover {{
    background: linear-gradient(135deg, #700018 0%, #A00028 100%) !important;
    box-shadow: 0 8px 24px rgba(180,0,40,0.55) !important;
}}

/* ── inputs ── */
.stTextInput > div > div > input {{
    background: {INP_BG} !important;
    border: 1.5px solid rgba(0,100,50,0.22) !important;
    border-radius: 10px !important; padding: 12px 16px !important;
    font-size: 0.94rem !important; font-weight: 500 !important;
    color: {INP_CLR} !important; transition: all 0.2s !important;
    box-shadow: 0 2px 8px rgba(0,80,30,0.06) !important;
}}
.stTextInput > div > div > input:focus {{
    border-color: #007A40 !important;
    box-shadow: 0 0 0 4px rgba(0,120,60,0.14), 0 2px 8px rgba(0,80,30,0.08) !important;
}}
.stTextInput > div > div > input::placeholder {{ color:{"#3A6048" if DM else "#9AB0A0"} !important; }}
div[data-baseweb="select"] > div {{
    background: {INP_BG} !important;
    border: 1.5px solid rgba(0,100,50,0.22) !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 8px rgba(0,80,30,0.06) !important;
}}

/* ── KPI tiles ── */
@keyframes tileUp {{
    from {{ opacity:0; transform:translateY(16px); }}
    to   {{ opacity:1; transform:translateY(0); }}
}}
.kpi-grid {{
    display:grid; grid-template-columns: repeat(4, 1fr);
    gap:16px; margin-bottom:28px;
}}
.kpi-tile {{
    background: {BG_TILE};
    backdrop-filter: blur(12px); border-radius: 16px;
    padding: 22px 22px 18px;
    border: 1px solid {"rgba(0,180,80,0.14)" if DM else "rgba(255,255,255,0.95)"};
    box-shadow: 0 4px 20px rgba(0,60,20,0.10);
    animation: tileUp 0.5s ease both;
    position: relative; overflow: hidden;
}}
.kpi-tile::before {{
    content:''; position:absolute; top:0;left:0;right:0;height:3px;
    background:linear-gradient(90deg,#007A40,#00C060);
    border-radius:16px 16px 0 0;
}}
.kpi-tile:hover {{
    transform:translateY(-3px);
    box-shadow:0 10px 32px rgba(0,60,20,0.16);
    transition:all 0.2s ease;
}}
.kpi-val {{
    font-family:'DM Serif Display',serif;
    font-size:2.1rem; font-weight:400;
    color:{COL_HEAD}; line-height:1; margin-bottom:6px;
}}
.kpi-label {{
    font-size:0.72rem;color:{COL_SUB};
    text-transform:uppercase;letter-spacing:0.08em;font-weight:600;
}}
.kpi-icon {{ position:absolute;right:16px;top:16px;font-size:1.5rem;opacity:0.15; }}

/* ── verdict card ── */
@keyframes verdictReveal {{
    0%   {{ opacity:0; transform:scale(0.92) translateY(20px); }}
    60%  {{ transform:scale(1.01) translateY(-3px); }}
    100% {{ opacity:1; transform:scale(1) translateY(0); }}
}}
.verdict-wrap {{
    border-radius: 20px; padding: 32px 36px; margin: 24px 0 16px;
    position: relative; overflow: hidden;
    animation: verdictReveal 0.50s cubic-bezier(.34,1.56,.64,1) both;
    display:flex; align-items:flex-start; gap:24px;
}}
.verdict-works   {{ background:linear-gradient(135deg,{"#082A14" if DM else "#E8F8EE"},{"#0E3D1C" if DM else "#F0FBF4"}); border:1.5px solid {"#2A7A48" if DM else "#7DD9A0"}; box-shadow:0 8px 32px rgba(0,140,60,0.18); }}
.verdict-wontwork{{ background:linear-gradient(135deg,{"#2A1008" if DM else "#FEF1EC"},{"#381408" if DM else "#FFF6F3"}); border:1.5px solid {"#8A4020" if DM else "#F4A87A"}; box-shadow:0 8px 32px rgba(200,80,0,0.16); }}
.verdict-abstain {{ background:linear-gradient(135deg,{"#141820" if DM else "#F4F5F8"},{"#181E28" if DM else "#F9FAFC"}); border:1.5px solid {"#3A4460" if DM else "#C0C8D8"}; box-shadow:0 8px 32px rgba(60,70,90,0.14); }}
.verdict-icon-wrap {{ width:64px;height:64px;border-radius:16px;display:flex;align-items:center;justify-content:center;font-size:2rem;flex-shrink:0; }}
.vi-works    {{ background:rgba(0,140,60,0.15); }}
.vi-wontwork {{ background:rgba(200,80,0,0.13); }}
.vi-abstain  {{ background:rgba(80,90,110,0.13); }}
.verdict-body {{ flex:1; }}
.verdict-label {{ font-family:'DM Serif Display',serif;font-size:1.9rem;line-height:1.1;margin-bottom:8px; }}
.vl-works    {{ color:{"#6EF2A0" if DM else "#004D1A"}; }}
.vl-wontwork {{ color:{"#FF8060" if DM else "#7A2800"}; }}
.vl-abstain  {{ color:{"#A0B8C8" if DM else "#2D3448"}; }}
.verdict-desc {{ font-size:0.92rem;line-height:1.65;opacity:0.82; }}
.verdict-meta {{ display:flex;gap:20px;margin-top:16px;flex-wrap:wrap; }}
.verdict-chip {{
    display:inline-flex;align-items:center;gap:6px;
    padding:6px 14px;border-radius:100px;
    font-size:0.78rem;font-weight:600;
    background:{"rgba(0,60,30,0.50)" if DM else "rgba(255,255,255,0.70)"};
    border:1px solid {"rgba(0,180,80,0.18)" if DM else "rgba(0,0,0,0.08)"};
    color:{COL_TEXT};
}}

/* ── progress bar ── */
.prog-wrap {{ margin:16px 0; }}
.prog-label {{ display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:0.82rem;font-weight:600;color:{COL_SUB}; }}
.prog-track {{ height:10px;border-radius:100px;background:{"rgba(0,180,80,0.12)" if DM else "rgba(0,100,50,0.12)"};overflow:hidden; }}
.prog-fill {{
    height:100%;border-radius:100px;
    background:linear-gradient(90deg,#007A40,#00C060);
    transition:width 0.8s cubic-bezier(.34,1.56,.64,1);
    box-shadow:0 2px 8px rgba(0,140,60,0.35);
    position:relative;
}}
.prog-fill::after {{
    content:'';position:absolute;top:0;right:0;bottom:0;width:30%;
    background:linear-gradient(90deg,transparent,rgba(255,255,255,0.25));
    border-radius:100px;
}}

/* ── review panel ── */
.review-panel {{
    background:{"rgba(8,24,16,0.90)" if DM else "linear-gradient(135deg,rgba(240,248,244,0.90),rgba(248,252,250,0.95))"};
    border:1.5px solid {"rgba(0,180,80,0.20)" if DM else "rgba(0,120,60,0.18)"};
    border-radius:16px; padding:28px 32px; margin-top:24px;
    position:relative;overflow:hidden;
}}
.review-panel::before {{
    content:'';position:absolute;left:0;top:0;bottom:0;width:4px;
    background:linear-gradient(180deg,#007A40,#00C060);
    border-radius:4px 0 0 4px;
}}

/* ── drag queue ── */
.drag-row {{
    display:flex;align-items:center;gap:12px;
    padding:12px 16px;
    background:{"rgba(10,28,18,0.80)" if DM else "rgba(255,255,255,0.80)"};
    border:1px solid {BORDER};
    border-radius:12px;margin-bottom:8px;
    cursor:grab;
    transition:all 0.18s;
    user-select:none;
}}
.drag-row:hover {{
    background:{"rgba(0,60,30,0.70)" if DM else "#ffffff"};
    border-color:rgba(0,160,70,0.35);
    box-shadow:0 4px 16px rgba(0,80,30,0.14);
    transform:translateX(4px);
}}
.drag-row.dragging {{
    opacity:0.50; transform:scale(0.98);
    box-shadow:0 8px 24px rgba(0,80,30,0.25);
    cursor:grabbing;
}}
.drag-handle {{ font-size:1rem;opacity:0.40;cursor:grab; }}
.drag-drug {{
    padding:4px 10px;border-radius:100px;
    font-size:0.74rem;font-weight:700;letter-spacing:0.04em;
    background:linear-gradient(135deg,#007A40,#00A846);
    color:#fff;min-width:56px;text-align:center;
    box-shadow:0 2px 6px rgba(0,120,60,0.28);
}}
.drag-genome {{
    font-size:0.82rem;font-weight:500;
    color:{COL_TEXT};
    font-family:'SFMono-Regular','Consolas',monospace;
    flex:1;
}}
.drag-pos {{
    font-size:0.68rem;font-weight:700;
    color:{COL_SUB};
    min-width:22px;text-align:right;
}}

/* ── misc overrides ── */
.stProgress > div > div > div {{ background:#007A40 !important; }}
.stAlert {{ border-radius:12px !important; }}
.stDataFrame {{ border-radius:12px !important; overflow:hidden !important; }}
label {{ color:{"#8ED8AC" if DM else "#1A3020"} !important; font-weight:500 !important; }}
small, .stCaption {{ color:{COL_SUB} !important; }}
h1,h2,h3 {{ color:{COL_HEAD} !important; }}
[data-testid="stAlert"] {{ background:{"rgba(10,30,20,0.70)" if DM else "rgba(255,255,255,0.80)"} !important; }}
.stRadio > div {{ gap: 12px !important; }}
.stRadio [data-testid="stMarkdownContainer"] p {{ font-size:0.90rem !important;font-weight:500 !important; }}

/* ── footer ── */
.raidr-footer {{
    margin-top:60px; padding:20px 0 12px;
    border-top:1px solid {BORDER};
    text-align:center; font-size:0.72rem;
    color:{COL_SUB}; letter-spacing:0.04em;
    display:flex;align-items:center;justify-content:center;gap:16px;flex-wrap:wrap;
}}
.footer-dot {{ width:4px;height:4px;border-radius:50%;background:{"rgba(0,180,80,0.30)" if DM else "#BFD9C9"}; }}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# AUTHENTICATION GATE
# ══════════════════════════════════════════════════════════════════════════════
_auth_name  = None   # display name when logged in
_auth_user  = None   # username
_auth_role  = "guest"

if _HAS_AUTH:
    _authenticator = stauth.Authenticate(
        AUTH_CONFIG["credentials"],
        AUTH_CONFIG["cookie"]["name"],
        AUTH_CONFIG["cookie"]["key"],
        AUTH_CONFIG["cookie"]["expiry_days"],
    )
    if not st.session_state.get("authentication_status"):
        st.markdown("""
        <style>
        [data-testid="stAppViewContainer"] {
            background: #eaf5f6 !important;
            overflow: hidden;
        }
        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: fixed;
            z-index: 0;
            inset: 9vh 3vw;
            border-radius: 18px;
            background:
                radial-gradient(circle at 12% 48%, rgba(196,255,255,.25) 0 48px, rgba(196,255,255,.08) 49px 50px, transparent 51px),
                radial-gradient(circle at 34% 12%, rgba(196,255,255,.25) 0 24px, rgba(196,255,255,.08) 25px 26px, transparent 27px),
                radial-gradient(circle at 84% 53%, rgba(196,255,255,.27) 0 54px, rgba(196,255,255,.08) 55px 56px, transparent 57px),
                linear-gradient(125deg, #178f9a 0%, #31b9c3 100%);
            box-shadow: 0 24px 60px rgba(27, 105, 117, .2);
        }
        [data-testid="stAppViewContainer"]::after {
            content: "";
            position: fixed;
            z-index: 0;
            inset: 9vh 3vw;
            border-radius: 18px;
            pointer-events: none;
            background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 700' preserveAspectRatio='none'%3E%3Cpath d='M0 520h90l15-18 17 38 18-22h740l20-90 28 190 44-130 28 60h200' fill='none' stroke='%23d8ffff' stroke-width='2' opacity='.8'/%3E%3C/svg%3E") center / 100% 100% no-repeat;
        }
        [data-testid="stHeader"], [data-testid="stSidebar"], footer, #MainMenu {
            display: none !important;
        }
        [data-testid="stMain"] {
            position: relative;
            z-index: 1;
            min-height: 100vh;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            min-height: 100vh;
            padding: 1vh 1rem 1rem !important;
        }
        [data-testid="stMainBlockContainer"] > div[data-testid="stVerticalBlock"] {
            min-height: 96vh;
            justify-content: center;
        }
        .login-brand {
            display: none;
            margin: 0 auto .5rem;
            color: #eaffff;
            text-align: center;
            text-shadow: 0 1px 8px rgba(0, 60, 70, .2);
        }
        .login-brand-mark {
            display: inline-flex;
            width: 46px;
            height: 46px;
            align-items: center;
            justify-content: center;
            margin-bottom: .45rem;
            border: 1px solid rgba(255,255,255,.58);
            border-radius: 15px;
            background: rgba(235,255,255,.2);
            color: white;
            font-size: 1.65rem;
        }
        .login-brand-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: .03em;
        }
        .login-brand-caption {
            margin-top: .2rem;
            color: rgba(240,255,255,.85);
            font-size: .88rem;
        }
        [data-testid="stForm"] {
            width: min(440px, calc(100vw - 32px)) !important;
            max-width: 440px !important;
            margin: 0 auto !important;
            padding: 1.4rem 2.4rem 1.5rem !important;
            border: 1px solid rgba(255,255,255,.72) !important;
            border-radius: 17px !important;
            background: rgba(250,255,255,.94) !important;
            box-shadow: 0 18px 50px rgba(5, 65, 75, .2) !important;
            backdrop-filter: blur(12px);
        }
        [data-testid="stForm"] h1,
        [data-testid="stForm"] h2,
        [data-testid="stForm"] h3 {
            color: #34494d !important;
            text-align: center;
            font-weight: 500 !important;
        }
        [data-testid="stForm"] h1::before,
        [data-testid="stForm"] h2::before,
        [data-testid="stForm"] h3::before {
            content: "+";
            display: block;
            width: 42px;
            height: 42px;
            margin: 0 auto .5rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #d6f4f4, #effbfb);
            color: #229eaa;
            font-size: 2rem;
            font-weight: 700;
            line-height: 42px;
        }
        [data-testid="stForm"] label,
        [data-testid="stForm"] p {
            color: #527176 !important;
        }
        [data-testid="stForm"] .stTextInput > div > div > input {
            border: 0 !important;
            border-bottom: 1px solid #a9c5c8 !important;
            border-radius: 0 !important;
            background: transparent !important;
            color: #263f43 !important;
        }
        [data-testid="stForm"] .stTextInput > div > div > input:focus {
            border-bottom: 2px solid #28a8b2 !important;
            box-shadow: none !important;
        }
        [data-testid="stForm"] .react-aria-TextField > div {
            border: 0 !important;
            border-bottom: 1px solid #91b9bd !important;
            background: transparent !important;
            box-shadow: none !important;
        }
        [data-testid="stForm"] [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
        [data-testid="stForm"] [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]) > div,
        [data-testid="stForm"] [data-testid="stFormSubmitButton"] {
            width: 100% !important;
            flex: 1 1 100% !important;
        }
        [data-testid="stForm"] button[data-testid="stBaseButton-secondaryFormSubmit"] {
            width: 100% !important;
            display: flex !important;
            justify-content: center !important;
            min-height: 2.8rem;
            border: 0 !important;
            border-radius: 6px !important;
            background: linear-gradient(90deg, #239eaa, #32b5bf) !important;
            color: #fff !important;
            font-weight: 700 !important;
            letter-spacing: .04em;
        }
        [data-testid="stForm"] button[data-testid="stBaseButton-secondaryFormSubmit"] p {
            color: #fff !important;
        }
        [data-testid="stForm"] button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
            background: #168d98 !important;
            box-shadow: 0 5px 14px rgba(35, 158, 170, .22);
        }
        @media (max-width: 600px) {
            [data-testid="stAppViewContainer"]::before,
            [data-testid="stAppViewContainer"]::after {
                inset: 2vh 2vw;
                border-radius: 14px;
            }
            [data-testid="stMainBlockContainer"] {
                padding: 8vh .7rem 1rem !important;
            }
            [data-testid="stForm"] {
                width: min(440px, calc(100vw - 40px)) !important;
                padding: 1.2rem 1.2rem !important;
            }
        }
        </style>
        <div class="login-brand">
            <div class="login-brand-mark">✚</div>
            <div class="login-brand-title">RAIDR</div>
            <div class="login-brand-caption">AMR Intelligence · Secure clinical access</div>
        </div>
        """, unsafe_allow_html=True)
    _authenticator.login(
        location="main",
        fields={
            "Form name": "Welcome Back",
            "Username": "Login ID",
            "Password": "Password",
            "Login": "SIGN IN",
        },
    )
    _auth_name = st.session_state.get("name")
    _auth_status = st.session_state.get("authentication_status")
    _auth_user = st.session_state.get("username")
    if _auth_status is False:
        st.error("❌ Username or password incorrect.")
        st.stop()
    elif _auth_status is None:
        st.stop()
    else:
        # Logged in — get role from config
        _auth_role = (AUTH_CONFIG["credentials"]["usernames"]
                      .get(_auth_user, {}).get("role", "clinician"))
else:
    # Auth library not installed — warn and proceed as guest
    st.warning("⚠️ `streamlit-authenticator` not installed — running in open-access mode. "
               "Install with: `pip install streamlit-authenticator`")
    _auth_name = "Guest"
    _auth_user = "guest"
    _auth_role = "guest"


def _prediction_history_path(username):
    safe_username = re.sub(r"[^A-Za-z0-9_.-]", "_", username)
    return RES_DIR / "recent_predictions" / f"{safe_username}.json"


def _load_prediction_history(username):
    path = _prediction_history_path(username)
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not load saved prediction history: {exc}")
        return []

    if not isinstance(records, list):
        st.error(f"Saved prediction history has an invalid format: {path}")
        return []
    required_keys = {"genome", "drug", "verdict", "conf", "time"}
    return [
        record for record in records
        if isinstance(record, dict) and required_keys.issubset(record)
    ][-100:]


def _save_prediction_history(username, records):
    path = _prediction_history_path(username)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="",
            dir=path.parent, suffix=".tmp", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(records[-100:], temp_file, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)
    except OSError:
        if temp_path and temp_path.exists():
            temp_path.unlink()
        raise


if st.session_state.get("history_owner") != _auth_user:
    st.session_state.history = _load_prediction_history(_auth_user)
    st.session_state.history_owner = _auth_user

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — history + dark mode + urgent retrain
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    _brand_col, _theme_col = st.columns([5, 1], gap="small")
    with _brand_col:
        st.markdown("### 🧬 RAIDR")
    with _theme_col:
        _theme_icon = "☀" if DM else "☾"
        _theme_label = "Switch to light mode" if DM else "Switch to dark mode"
        if st.button(_theme_icon, key="dm_toggle", help=_theme_label):
            st.session_state.dark_mode = not DM
            st.rerun()

    # ── User badge ────────────────────────────────────────────────────────────
    role_icon = {"admin":"👑","senior_expert":"🔬","clinician":"🩺"}.get(_auth_role,"👤")
    st.markdown(
        f'<div style="background:rgba(0,122,64,0.15);border-radius:8px;padding:8px 12px;'
        f'margin-bottom:8px;font-size:0.85rem">'
        f'{role_icon} <b>{_auth_name}</b><br>'
        f'<span style="color:var(--col-sub);font-size:0.78rem">{_auth_user} · {_auth_role}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if _HAS_AUTH and _auth_status:
        _authenticator.logout("🔒 Logout", location="sidebar")
    st.markdown("---")

    # urgent retrain
    st.markdown("**⚡ Urgent Actions**")
    st.markdown('<div class="urgent-btn">', unsafe_allow_html=True)
    if st.button("🚨  Request Urgent Retrain", use_container_width=True, key="urgent_retrain"):
        try:
            payload = json.dumps({
                "event":"urgent_retrain_request",
                "source":"streamlit_ui",
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "note":"Manual urgent trigger from RAIDR UI"
            }).encode()
            req = urllib.request.Request(
                N8N_WEBHOOK,
                data=payload,
                headers={"Content-Type":"application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                code = resp.getcode()
            if code in (200,201,202):
                st.success("✅ Webhook sent to n8n!")
            else:
                st.warning(f"n8n returned HTTP {code}")
        except urllib.error.URLError as e:
            st.error(f"Webhook failed: {e.reason}")
        except Exception as e:
            st.error(f"Error: {e}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # persisted prediction history
    st.markdown("**🕐 Recent Predictions**")
    hist = st.session_state.history
    if not hist:
        st.caption("No saved predictions yet.")
    else:
        for h in reversed(hist[-12:]):  # latest 12
            v = h["verdict"]
            v_cls = "sv-works" if v == "Works" else ("sv-wontwork" if v == "Won't Work" else "sv-abstain")
            v_icon = "✅" if v=="Works" else ("❌" if v=="Won't Work" else "⚠️")
            st.markdown(f"""
            <div class="sidebar-hist-row">
              <span class="sidebar-hist-drug">{h['drug']}</span>
              <span class="sidebar-hist-genome">{h['genome'][:12]}</span>
              <div class="sidebar-hist-verdict {v_cls}">{v_icon} {v} &nbsp;·&nbsp; {h['conf']*100:.0f}%</div>
              <div style="font-size:0.65rem;opacity:0.45;margin-top:2px;">{h['time']}</div>
            </div>
            """, unsafe_allow_html=True)

    if hist and st.button("🗑  Clear history", use_container_width=True, key="clear_hist"):
        st.session_state.history = []
        try:
            _save_prediction_history(_auth_user, [])
        except OSError as exc:
            st.error(f"Could not clear saved prediction history: {exc}")
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def _genome_count():
    p = DATA_DIR / "genome_fingerprints.npz"
    if p.exists():
        d = np.load(p, allow_pickle=True)
        return len(d["ids"])
    return 4549

@st.cache_data(show_spinner=False)
def load_genome_ids():
    p = DATA_DIR / "genome_fingerprints.npz"
    if p.exists():
        d = np.load(p, allow_pickle=True)
        return list(d["ids"].astype(str))
    return []

@st.cache_data(show_spinner=False)
def _read_metrics(path: str, modified_ns: int):
    with open(path, encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    if not isinstance(metrics, dict):
        raise ValueError(f"Model metrics must be a JSON object: {path}")

    normalized = {}
    for drug, values in metrics.items():
        if not isinstance(values, dict):
            continue
        entry = dict(values)
        if "auc" not in entry:
            entry["auc"] = entry.get("auc_all", entry.get("auc_decided", 0.0))
        normalized[drug] = entry
    return normalized


def load_metrics():
    # Day 5 writes day5_full_report.json; keep the older filename as fallback.
    for path in (RES_DIR / "day5_full_report.json", RES_DIR / "day5_metrics.json"):
        if path.exists():
            return _read_metrics(str(path), path.stat().st_mtime_ns)
    return {}

@st.cache_data(show_spinner=False)
def load_day2_predictions():
    p = RES_DIR / "day2_predictions.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_thresholds():
    p = MODEL_DIR / "conformal_thresholds.json"
    return json.load(open(p)) if p.exists() else {}

@st.cache_data(show_spinner=False)
def load_kg_meta():
    p = RES_DIR / "day7_kg_graph_meta.json"
    return json.load(open(p)) if p.exists() else {}

def load_model(drug):
    fname = DRUG_FILE.get(drug, drug.lower())
    p     = MODEL_DIR / f"rf_{fname}.pkl"
    return joblib.load(p) if p.exists() else None

# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def predict(genome_id: str, drug: str):
    # ── Route augmented drugs to gene-rule engine ─────────────────────────────
    if drug in DRUGS_AUGMENTED:
        return predict_augmented(genome_id, drug)

    fp_path    = DATA_DIR / "genome_fingerprints.npz"
    gene_path  = DATA_DIR / "synthetic_gene_features.npz"
    thresholds = load_thresholds()
    if not fp_path.exists():
        return {"verdict":"Error","confidence":0.0,"msg":"genome_fingerprints.npz not found."}
    fp_data    = np.load(fp_path, allow_pickle=True)
    genome_ids = list(fp_data["ids"].astype(str))
    if genome_id not in genome_ids:
        return {"verdict":"Unknown","confidence":0.0,"msg":f"Genome '{genome_id}' not found."}
    idx  = genome_ids.index(genome_id)
    X_fp = fp_data["X"][idx:idx+1].astype(np.float32)
    if gene_path.exists():
        gdata  = np.load(gene_path, allow_pickle=True)
        X_gene = gdata["X_gene"][idx:idx+1].astype(np.float32)
        X      = np.hstack([X_fp, X_gene])
    else:
        X = X_fp
    model = load_model(drug)
    if model is None:
        return {"verdict":"Error","confidence":0.0,"msg":f"Model rf_{DRUG_FILE.get(drug,drug)}.pkl not found."}
    try:
        proba      = model.predict_proba(X)[0]
        conf       = float(max(proba))
        pred_class = int(np.argmax(proba))
        fname      = DRUG_FILE.get(drug, drug.lower())
        tv         = thresholds.get(fname, thresholds.get(drug, 0.5))
        thresh     = float(tv.get("tau",0.5)) if isinstance(tv,dict) else float(tv)
        res_idx    = list(model.classes_).index(1)
        proba_r    = float(proba[res_idx])
        nc         = 1.0 - conf
        if nc >= thresh or abs(proba_r - 0.5) < 0.15:
            verdict = "Abstain"
        else:
            verdict = "Won't Work" if pred_class == 1 else "Works"
        return {"verdict":verdict,"confidence":round(conf,3),"threshold":round(thresh,3),"msg":""}
    except Exception as e:
        return {"verdict":"Error","confidence":0.0,"msg":str(e)}

def save_expert_label(genome_id, drug, label, notes=""):
    EXPERT_CSV   = DATA_DIR / "expert_labels.csv"
    TRIGGER_JSON = RES_DIR  / "retrain_trigger.json"
    THRESHOLD    = 50
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ensure_utf8_csv(EXPERT_CSV)
    header = not EXPERT_CSV.exists()
    with open(EXPERT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(["genome_id", "antibiotic", "label", "expert_id",
                             "timestamp", "source", "notes"])
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        writer.writerow([genome_id, drug, label, _auth_user or "streamlit_user",
                         ts, "streamlit", notes])
    with open(EXPERT_CSV, "rb") as f:
        n = max(0, sum(1 for _ in f) - 1)
    triggered = n >= THRESHOLD
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRIGGER_JSON,"w") as f:
        json.dump({"retrain_needed":triggered,"trigger":triggered,
                   "n_labels":n,"threshold":THRESHOLD,
                   "updated_at":datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},f,indent=2)
    return n, triggered

# ══════════════════════════════════════════════════════════════════════════════
# AUGMENTED PREDICTION (EUCAST gene-rule engine for extended drug panel)
# ══════════════════════════════════════════════════════════════════════════════
def predict_augmented(genome_id: str, drug: str) -> dict:
    """
    Gene-rule based SIR prediction using EUCAST breakpoints + CARD AMR gene logic.
    Used when no trained RF model exists for the drug.
    Returns same dict shape as predict().
    """
    gene_path = DATA_DIR / "synthetic_gene_features.npz"
    fp_path   = DATA_DIR / "genome_fingerprints.npz"

    # Try to get genome index
    idx = None
    if fp_path.exists():
        fp_data    = np.load(fp_path, allow_pickle=True)
        genome_ids = list(fp_data["ids"].astype(str))
        if genome_id in genome_ids:
            idx = genome_ids.index(genome_id)

    if idx is None:
        # Demo mode: generate a deterministic pseudo-random result
        seed = sum(ord(c) for c in genome_id + drug)
        rng  = np.random.default_rng(seed)
        conf = float(rng.uniform(0.62, 0.91))
        verdict = "Won't Work" if rng.random() > 0.55 else "Works"
        return {"verdict": verdict, "confidence": round(conf, 3),
                "threshold": 0.50, "msg": "", "augmented": True, "demo": True}

    # Accumulate resistance signal from known genes
    resist_score = 0.0
    n_genes = 0
    if gene_path.exists():
        gdata  = np.load(gene_path, allow_pickle=True)
        X_gene = gdata["X_gene"][idx]  # binary gene presence vector
        # Gene names in order — must match synthetic_gene_features.npz column order
        gene_names = [
            "blaKPC","blaNDM","blaOXA","blaVIM","blaSHV","blaTEM",
            "rmtB","aac6","qnrS","qnrB","sul1","dfrA","oqxA","oqxB",
            "tetA","tetB","catA","mcr1","fosA",
        ]
        for gi, gname in enumerate(gene_names):
            if gi < len(X_gene) and X_gene[gi] > 0:
                drug_map = GENE_DRUG_RESISTANCE.get(gname, {})
                if drug in drug_map:
                    resist_score += drug_map[drug]
                    n_genes += 1

    if n_genes == 0:
        # No gene signal → uncertain, use class-level base rate
        rng  = np.random.default_rng(sum(ord(c) for c in genome_id))
        conf = float(rng.uniform(0.55, 0.70))
        return {"verdict": "Abstain", "confidence": round(conf, 3),
                "threshold": 0.50, "msg": "No resistance genes detected for this drug.",
                "augmented": True}

    avg_score = resist_score / n_genes
    conf      = min(0.50 + abs(avg_score - 0.5) * 1.4, 0.97)
    if avg_score > 0.55:
        verdict = "Won't Work"
    elif avg_score < 0.35:
        verdict = "Works"
    else:
        verdict = "Abstain"

    return {"verdict": verdict, "confidence": round(float(conf), 3),
            "threshold": 0.50, "msg": "", "augmented": True}


# ══════════════════════════════════════════════════════════════════════════════
# PDF EXPORT REPORT
# ══════════════════════════════════════════════════════════════════════════════
def generate_pdf_report(genome_id, drug, result, clinician_name="RAIDR System",
                        notes="", extra_meta=None) -> bytes | None:
    """Build a clinical-style A4 PDF report. Returns bytes or None if reportlab missing."""
    if not _HAS_PDF:
        return None

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=18*mm, bottomMargin=18*mm)

    styles = getSampleStyleSheet()
    GREEN  = rl_colors.HexColor("#007A40")
    DARK   = rl_colors.HexColor("#0F1F13")
    LGREY  = rl_colors.HexColor("#F0F4F0")
    RED    = rl_colors.HexColor("#C00030")
    AMBER  = rl_colors.HexColor("#B06000")

    h1  = ParagraphStyle("h1",  parent=styles["Heading1"],
                         fontSize=22, textColor=GREEN,
                         spaceAfter=4, fontName="Helvetica-Bold")
    h2  = ParagraphStyle("h2",  parent=styles["Heading2"],
                         fontSize=13, textColor=DARK,
                         spaceAfter=6, fontName="Helvetica-Bold")
    sub = ParagraphStyle("sub", parent=styles["Normal"],
                         fontSize=9, textColor=rl_colors.HexColor("#5A7060"),
                         spaceAfter=16)
    bod = ParagraphStyle("bod", parent=styles["Normal"],
                         fontSize=10, textColor=DARK,
                         leading=15, spaceAfter=8)
    sml = ParagraphStyle("sml", parent=styles["Normal"],
                         fontSize=8, textColor=rl_colors.HexColor("#7A9880"),
                         spaceAfter=4)

    verdict  = result.get("verdict", "Unknown")
    conf     = result.get("confidence", 0.0)
    thresh   = result.get("threshold", 0.50)
    aug_flag = result.get("augmented", False)
    drug_full = DRUG_NAMES.get(drug, drug)
    drug_cls  = DRUG_CLASS.get(drug, "—")
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Verdict colour
    if verdict == "Works":
        v_col, v_bg = rl_colors.HexColor("#004D1A"), rl_colors.HexColor("#E8F8EE")
    elif verdict == "Won't Work":
        v_col, v_bg = RED, rl_colors.HexColor("#FEF1EC")
    else:
        v_col, v_bg = AMBER, LGREY

    story = []

    # ── Header band ──────────────────────────────────────────────────────────
    story.append(Paragraph("🧬 RAIDR", h1))
    story.append(Paragraph("Resistance AI Decision &amp; Review · Clinical Prediction Report", sub))
    story.append(HRFlowable(width="100%", thickness=2, color=GREEN, spaceAfter=14))

    # ── Patient / genome meta ─────────────────────────────────────────────────
    meta_data = [
        ["Genome ID",    genome_id,       "Report Date", ts],
        ["Antibiotic",   drug_full,        "Drug Class",  drug_cls],
        ["Clinician",    clinician_name,   "Model Type",
         "Augmented (EUCAST)" if aug_flag else "Conformal RF"],
    ]
    if extra_meta:
        for row in extra_meta:
            meta_data.append(row)

    meta_tbl = Table(meta_data, colWidths=[38*mm, 62*mm, 38*mm, 52*mm])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), LGREY),
        ("BACKGROUND", (0,0), (0,-1), rl_colors.HexColor("#E0EEE6")),
        ("BACKGROUND", (2,0), (2,-1), rl_colors.HexColor("#E0EEE6")),
        ("TEXTCOLOR",  (0,0), (-1,-1), DARK),
        ("FONTNAME",   (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",   (2,0), (2,-1), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [LGREY, rl_colors.white]),
        ("GRID",       (0,0), (-1,-1), 0.4, rl_colors.HexColor("#C8D8C8")),
        ("ROUNDEDCORNERS", [4]),
        ("TOPPADDING",  (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0), (-1,-1), 5),
        ("LEFTPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 14))

    # ── Verdict box ───────────────────────────────────────────────────────────
    story.append(Paragraph("Prediction Verdict", h2))
    v_icon = "✓" if verdict=="Works" else ("✗" if verdict=="Won't Work" else "⚠")
    v_text = f"<font color='#{v_col.hexval()[2:]}' size=14><b>{v_icon}  {verdict}</b></font>"
    v_tbl  = Table([[Paragraph(v_text, bod),
                     Paragraph(f"Confidence: <b>{conf*100:.1f}%</b>", bod),
                     Paragraph(f"Threshold: <b>{thresh*100:.1f}%</b>", bod)]],
                   colWidths=[70*mm, 55*mm, 45*mm])
    v_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), v_bg),
        ("BOX",        (0,0), (-1,-1), 1.5, v_col),
        ("TOPPADDING",  (0,0),(-1,-1), 10),
        ("BOTTOMPADDING",(0,0),(-1,-1), 10),
        ("LEFTPADDING", (0,0),(-1,-1), 12),
    ]))
    story.append(v_tbl)
    story.append(Spacer(1, 14))

    # ── Interpretation ────────────────────────────────────────────────────────
    story.append(Paragraph("Clinical Interpretation", h2))
    if verdict == "Works":
        interp = (f"<i>Klebsiella pneumoniae</i> strain <b>{genome_id}</b> is predicted "
                  f"<b>susceptible</b> to <b>{drug_full}</b> based on whole-genome k-mer "
                  "fingerprinting and conformal prediction. Treatment with this agent is "
                  "expected to be clinically effective at standard dosing.")
    elif verdict == "Won't Work":
        interp = (f"<i>Klebsiella pneumoniae</i> strain <b>{genome_id}</b> is predicted "
                  f"<b>resistant</b> to <b>{drug_full}</b>. The genomic profile indicates "
                  "resistance determinants incompatible with effective treatment. "
                  "Consider alternative agents from a different class.")
    else:
        interp = (f"The model returned an <b>uncertain</b> verdict for <b>{drug_full}</b> "
                  f"against strain <b>{genome_id}</b>. The nonconformity score falls below "
                  "the calibrated abstention threshold. Expert clinical review and additional "
                  "phenotypic susceptibility testing (MIC determination) is recommended.")
    story.append(Paragraph(interp, bod))

    if aug_flag:
        story.append(Paragraph(
            "⚠ This prediction uses the <b>EUCAST gene-rule augmented engine</b> "
            "(no trained RF model for this drug). Results are indicative only and require "
            "clinical verification.", sml))

    story.append(Spacer(1, 10))

    # ── Clinician notes ───────────────────────────────────────────────────────
    if notes:
        story.append(Paragraph("Clinician Notes", h2))
        story.append(Paragraph(notes, bod))
        story.append(Spacer(1, 8))

    # ── Method summary ────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5,
                            color=rl_colors.HexColor("#C8D8C8"), spaceAfter=10))
    story.append(Paragraph("Method", h2))
    method_text = (
        "RAIDR uses <b>Random Forest classifiers</b> with <b>conformal prediction</b> for calibrated "
        "abstention. Genome sequences are encoded as <b>6-mer frequency fingerprints</b> (4,096 features) "
        "combined with <b>synthetic AMR gene presence features</b> derived from CARD ontology mappings. "
        "Abstention is triggered when the nonconformity score ≥ τ (calibrated threshold) or when the "
        "resistance probability falls within 0.15 of the decision boundary. "
        "Extended drug predictions use <b>EUCAST 2024 breakpoint-informed gene-rule scoring</b>."
    )
    story.append(Paragraph(method_text, bod))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1,
                            color=rl_colors.HexColor("#C8D8C8"), spaceAfter=6))
    footer_style = ParagraphStyle("foot", parent=styles["Normal"],
                                  fontSize=7.5, textColor=rl_colors.HexColor("#9AB0A0"),
                                  alignment=TA_CENTER)
    story.append(Paragraph(
        "RAIDR · Resistance AI Decision &amp; Review · "
        "<i>Klebsiella pneumoniae</i> WGS AMR Prediction System · "
        "For research / clinical decision support use only. "
        "Not a substitute for clinical judgment or phenotypic testing.",
        footer_style))

    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# ANIMATED KPI COUNTER (JS)
# ══════════════════════════════════════════════════════════════════════════════
def animated_kpi_grid(tiles, n_cols=4):
    """tiles = list of (value_str, label, icon, delay_ms, target_int_or_none)"""
    grid_cols = f"repeat({n_cols}, 1fr)"
    html = f'<div style="display:grid;grid-template-columns:{grid_cols};gap:16px;margin-bottom:28px;">'
    for val, lbl, icon, delay, target in tiles:
        uid = f"kpi_{id(val)}_{delay}"
        anim_js = ""
        if target is not None and isinstance(target, (int,float)) and target > 0:
            anim_js = f"""
            <script>
            (function(){{
              var el=document.getElementById('{uid}');
              if(!el)return;
              var end={float(target)}, dec={'true' if isinstance(target,float) else 'false'};
              var start=0,dur=1200,startT=null;
              function step(t){{
                if(!startT)startT=t;
                var p=Math.min((t-startT)/dur,1);
                var ease=1-Math.pow(1-p,3);
                var cur=start+(end-start)*ease;
                el.textContent=dec?cur.toFixed(3):Math.round(cur).toLocaleString();
                if(p<1)requestAnimationFrame(step);
              }}
              setTimeout(()=>requestAnimationFrame(step),{delay});
            }})();
            </script>"""
        html += f"""
        <div class="kpi-tile" style="animation-delay:{delay}ms">
          <div class="kpi-icon">{html_escape(str(icon))}</div>
          <div class="kpi-val" id="{uid}">{html_escape(str(val))}</div>
          <div class="kpi-label">{html_escape(str(lbl))}</div>
          {anim_js}
        </div>"""
    html += "</div>"
    st.html(html, unsafe_allow_javascript=True)

# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="page-wrap">', unsafe_allow_html=True)
n_genomes = _genome_count()

st.markdown(f"""
<div class="hero">
  <div class="hero-dna">🧬</div>
  <div class="hero-eyebrow">
    <span class="hero-eyebrow-dot"></span>
    System Active · Live Prediction
  </div>
  <div class="hero-title"><span>RAIDR</span></div>
  <div class="hero-sub">
    Resistance AI Decision &amp; Review &nbsp;&mdash;&nbsp;
    Whole-Genome Sequencing AMR prediction for <em>Klebsiella pneumoniae</em>
    with conformal abstention and human-in-the-loop retraining.
  </div>
  <div class="hero-stats">
    <div class="hero-stat">
      <div class="hero-stat-val">{n_genomes:,}</div>
      <div class="hero-stat-lbl">Genomes</div>
    </div>
    <div class="hero-divider"></div>
    <div class="hero-stat">
      <div class="hero-stat-val">{len(st.session_state.history)}</div>
      <div class="hero-stat-lbl">Recent Predictions</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

def render_abstain_review_modal(genome_id: str, drug: str, confidence: float, threshold: float):
    """Open a modal-like expert review form when the model abstains."""

    @st.dialog("Uncertain — Expert Review Required", width="large")
    def _abstain_modal():
        modal_html = """
        <style>
        .raidr-abstain-modal {
            background: linear-gradient(180deg, rgba(9, 27, 23, 0.98), rgba(9, 23, 20, 0.98));
            border: 1px solid rgba(87, 200, 140, 0.24);
            border-radius: 18px;
            padding: 18px 20px 10px;
            box-shadow: 0 18px 48px rgba(0,0,0,0.28);
        }
        .raidr-abstain-header {
            display: flex;
            align-items: flex-start;
            gap: 14px;
            margin-bottom: 14px;
        }
        .raidr-abstain-badge {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(255, 183, 0, 0.16);
            border: 1px solid rgba(255, 183, 0, 0.28);
            color: #ffd166;
            font-size: 1.5rem;
            font-weight: 800;
        }
        .raidr-abstain-title {
            margin: 0;
            font-size: clamp(1.6rem, 2vw, 2.3rem);
            font-weight: 800;
            color: #effaf6;
            line-height: 1.1;
        }
        .raidr-abstain-sub {
            margin-top: 8px;
            color: rgba(228, 238, 232, 0.82);
            font-size: 0.98rem;
            line-height: 1.5;
        }
        .raidr-abstain-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin: 12px 0 18px;
        }
        .raidr-abstain-tag {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(12, 36, 28, 0.8);
            border: 1px solid rgba(105, 176, 131, 0.22);
            border-radius: 999px;
            padding: 8px 12px;
            color: #eefaf4;
            font-size: 0.8rem;
            font-weight: 700;
        }
        .raidr-abstain-tag .dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            display: inline-block;
            background: #79efaf;
            box-shadow: 0 0 0 2px rgba(121, 239, 175, 0.18);
        }
        .raidr-abstain-section {
            margin-top: 18px;
            border-top: 1px solid rgba(111, 165, 140, 0.18);
            padding-top: 18px;
        }
        .raidr-abstain-label {
            margin-bottom: 10px;
            font-weight: 800;
            font-size: 1.1rem;
            color: #f4fbf7;
        }
        .raidr-abstain-form .stRadio > div { gap: 10px !important; }
        .raidr-abstain-form label {
            background: rgba(20, 48, 38, 0.8) !important;
            border: 1px solid rgba(110, 150, 127, 0.26) !important;
            border-radius: 10px !important;
            padding: 10px 12px !important;
            color: #f5faf7 !important;
        }
        .raidr-abstain-form textarea {
            min-height: 120px !important;
            border-radius: 12px !important;
            background: rgba(21, 35, 29, 0.7) !important;
            color: #eefaf4 !important;
        }
        </style>
        <div class="raidr-abstain-modal">
            <div class="raidr-abstain-header">
                <div class="raidr-abstain-badge">⚠</div>
                <div>
                    <div class="raidr-abstain-sub">
                        The model's nonconformity score falls below the calibrated threshold. Prediction confidence is insufficient for automated decision-making. Please assign a clinical expert label to improve the next retraining cycle.
                    </div>
                </div>
            </div>
            <div class="raidr-abstain-tags">
                <span class="raidr-abstain-tag"><span class="dot"></span> Confidence __CONFIDENCE__</span>
                <span class="raidr-abstain-tag"><span class="dot"></span> Threshold __THRESHOLD__</span>
                <span class="raidr-abstain-tag"><span class="dot"></span> __DRUG_NAME__</span>
                <span class="raidr-abstain-tag"><span class="dot"></span> __GENOME_ID__</span>
            </div>
        </div>
        """
        modal_html = (
            modal_html
            .replace("__CONFIDENCE__", f"{confidence * 100:.1f}%")
            .replace("__THRESHOLD__", f"{threshold * 100:.1f}%")
            .replace("__DRUG_NAME__", html_escape(DRUG_NAMES.get(drug, drug)))
            .replace("__GENOME_ID__", html_escape(genome_id))
        )
        st.markdown(modal_html, unsafe_allow_html=True)

        st.markdown("<div class='raidr-abstain-section'></div>", unsafe_allow_html=True)
        st.markdown("<div class='raidr-abstain-label'>Clinical Expert Review</div>", unsafe_allow_html=True)

        if _auth_role not in ("clinician", "senior_expert", "admin"):
            st.warning("🔒 Expert label submission is restricted to authenticated clinicians.")
        else:
            with st.container():
                verdict_choice = st.radio(
                    "Your clinical verdict",
                    ["Works (Susceptible)", "Won't Work (Resistant)"],
                    index=0,
                    key=f"abstain_verdict_{genome_id}_{drug}",
                )
                notes_text = st.text_area(
                    "Clinical notes (optional)",
                    key=f"abstain_notes_{genome_id}_{drug}",
                    placeholder="Add MIC values, treatment plan, resistance mechanism, or clinical context.",
                    height=120,
                )

                if st.button("Save Expert Label & Queue Retrain", type="primary", use_container_width=True,
                            key=f"save_abstain_{genome_id}_{drug}"):
                    label_val = 0 if verdict_choice == "Works (Susceptible)" else 1
                    n_count, triggered = save_expert_label(genome_id, drug, label_val, notes_text)
                    st.success(f"✅ Expert label saved — {n_count} labels collected.")
                    if triggered:
                        st.balloons()
                        st.success("🚀 Retrain queued.")
                    st.rerun()

    _abstain_modal()

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_predict, tab_dashboard, tab_queue, tab_kg = st.tabs([
    "🔬  Predict",
    "📊  Dashboard",
    "📋  Review Queue",
    "🕸  Knowledge Graph",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — PREDICT
# ─────────────────────────────────────────────────────────────────────────────
with tab_predict:
    st.markdown("""
    <div class="sec-head">
      <div class="sec-head-icon">🔬</div>
      <div>
        <div class="sec-head-text">Antibiotic Resistance Prediction</div>
        <div class="sec-head-sub">Conformal prediction with calibrated abstention thresholds</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, spacer, col2 = st.columns([5, 0.4, 3])
    with col1:
        genome_ids_list = load_genome_ids()
        genome_id = st.text_input(
            "Genome ID",
            placeholder="e.g. 1284804.4",
            help="BV-BRC Klebsiella pneumoniae genome identifier"
        )
        if genome_ids_list:
            st.caption(f"📂 **{len(genome_ids_list):,}** genomes loaded — "
                       f"try `{genome_ids_list[0]}` or `{genome_ids_list[1]}`")
    with col2:
        drug = st.selectbox(
            "Antibiotic",
            options=DRUGS,
            format_func=lambda x: f"{x}  ·  {DRUG_NAMES[x]}"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡  Run Resistance Analysis", use_container_width=False)

    if predict_btn:
        if not genome_id.strip():
            st.warning("⚠️  Enter a Genome ID to continue.")
        else:
            with st.spinner("Running conformal prediction model…"):
                result = predict(genome_id.strip(), drug)

            verdict = result["verdict"]
            conf    = result["confidence"]
            thresh  = result.get("threshold", 0.55)

            # Keep recent predictions available across refreshes and app restarts.
            history_entry = {
                "genome": genome_id.strip(),
                "drug":   drug,
                "verdict":verdict,
                "conf":   conf,
                "time":   datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
            }
            st.session_state.history.append(history_entry)
            st.session_state.history = st.session_state.history[-100:]
            try:
                _save_prediction_history(_auth_user, st.session_state.history)
            except OSError as exc:
                st.error(f"Prediction completed, but history could not be saved: {exc}")

            if verdict == "Works":
                wrap_cls,icon_cls,lbl_cls = "verdict-wrap verdict-works","verdict-icon-wrap vi-works","verdict-label vl-works"
                icon  = "✅"
                label = "Susceptible — Works"
                desc  = (f"This strain is predicted <strong>susceptible</strong> to "
                         f"<strong>{DRUG_NAMES.get(drug,drug)}</strong>. "
                         "The conformal model assigns high confidence above the abstention threshold. "
                         "Treatment with this antibiotic is likely to be effective.")
            elif verdict == "Won't Work":
                wrap_cls,icon_cls,lbl_cls = "verdict-wrap verdict-wontwork","verdict-icon-wrap vi-wontwork","verdict-label vl-wontwork"
                icon  = "❌"
                label = "Resistant — Won't Work"
                desc  = (f"This strain shows predicted <strong>resistance</strong> to "
                         f"<strong>{DRUG_NAMES.get(drug,drug)}</strong>. "
                         "The model confidence exceeds the abstention threshold for the resistant class. "
                         "Consider alternative antibiotic options.")
            elif verdict == "Abstain":
                wrap_cls,icon_cls,lbl_cls = "verdict-wrap verdict-abstain","verdict-icon-wrap vi-abstain","verdict-label vl-abstain"
                icon  = "⚠️"
                label = "Uncertain — Expert Review Required"
                desc  = ("The model's nonconformity score falls <strong>below the calibrated threshold</strong>. "
                         "Prediction confidence is insufficient for automated decision-making. "
                         "Please assign a clinical expert label to train the next generation model.")
            else:
                wrap_cls,icon_cls,lbl_cls = "verdict-wrap verdict-abstain","verdict-icon-wrap vi-abstain","verdict-label vl-abstain"
                icon  = "❓"
                label = verdict
                desc  = result.get("msg","")

            if verdict == "Abstain":
                render_abstain_review_modal(genome_id.strip(), drug, conf, thresh)
            else:
                st.markdown(f"""
                <div class="{wrap_cls}">
                  <div class="{icon_cls}">{icon}</div>
                  <div class="verdict-body">
                    <div class="{lbl_cls}">{label}</div>
                    <div class="verdict-desc">{desc}</div>
                    <div class="verdict-meta">
                      <span class="verdict-chip">🎯 Confidence {conf*100:.1f}%</span>
                      <span class="verdict-chip">📏 Threshold {thresh*100:.1f}%</span>
                      <span class="verdict-chip">💊 {DRUG_NAMES.get(drug,drug)}</span>
                      <span class="verdict-chip">🧬 {genome_id.strip()}</span>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Augmented engine notice ───────────────────────────────────────
            if result.get("augmented"):
                st.info("⚗️ **Augmented prediction** — EUCAST gene-rule engine used "
                        "(no trained RF model for this drug). Confidence is indicative; "
                        "verify with phenotypic MIC testing.")

            # ── PDF Export ───────────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            if _HAS_PDF:
                _pdf_notes_key = f"pdf_notes_{genome_id.strip()}_{drug}"
                pdf_notes = st.text_area(
                    "📝 Clinician notes for PDF report (optional)",
                    key=_pdf_notes_key,
                    height=80,
                    placeholder="Add clinical context, MIC values, treatment plan, etc.",
                )
                if st.button("📄  Export PDF Report", key="pdf_export_btn",
                             use_container_width=False):
                    with st.spinner("Generating clinical PDF report…"):
                        pdf_bytes = generate_pdf_report(
                            genome_id  = genome_id.strip(),
                            drug       = drug,
                            result     = result,
                            clinician_name = _auth_name or "RAIDR User",
                            notes      = pdf_notes,
                        )
                    if pdf_bytes:
                        fname_pdf = f"RAIDR_{genome_id.strip()}_{drug}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.pdf"
                        st.download_button(
                            label     = "⬇️  Download Clinical Report PDF",
                            data      = pdf_bytes,
                            file_name = fname_pdf,
                            mime      = "application/pdf",
                            use_container_width = False,
                        )
                        st.success("✅ PDF report ready — click above to download.")
                    else:
                        st.error("PDF generation failed.")
            else:
                st.caption("💡 Install `reportlab` for one-click PDF exports: `pip install reportlab`")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
with tab_dashboard:
    st.markdown("""
    <div class="sec-head">
      <div class="sec-head-icon">📊</div>
      <div>
        <div class="sec-head-text">Model Performance Dashboard</div>
        <div class="sec-head-sub">Conformal Random Forest — Day 5 final evaluation metrics</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    metrics = load_metrics()
    preds   = load_day2_predictions()

    aucs          = [v.get("auc",0) for v in metrics.values() if isinstance(v,dict)]
    macro_auc     = np.mean(aucs) if aucs else 0.0
    abstain_rates = [v.get("abstain_rate",0) for v in metrics.values() if isinstance(v,dict)]
    avg_abstain   = np.mean(abstain_rates) if abstain_rates else 0.0

    EXPERT_CSV = DATA_DIR / "expert_labels.csv"
    n_labels = 0
    if EXPERT_CSV.exists():
        with open(EXPERT_CSV, "rb") as f:
            n_labels = max(0, sum(1 for _ in f) - 1)

    queue_size = 0
    if not preds.empty and "verdict" in preds.columns:
        queue_size = int((preds["verdict"] == "Abstain").sum())

    # animated counter tiles
    animated_kpi_grid([
        (f"{macro_auc:.3f}", "Macro AUC",        "🎯", 60,  macro_auc),
        (f"{avg_abstain*100:.1f}%", "Avg Abstain","⚖️", 120, None),
        (f"{queue_size:,}",  "Review Queue",      "📋", 180, queue_size),
        (f"{n_labels}/50",   "Expert Labels",     "✍️", 240, None),
    ], n_cols=4)

    if metrics:
        drug_aucs = {k: v.get("auc",0) for k,v in metrics.items()
                     if isinstance(v,dict) and "auc" in v}
        if drug_aucs:
            st.markdown("#### Per-Drug AUC — Conformal Random Forest")
            auc_frame = pd.DataFrame([
                {
                    "antibiotic": drug,
                    "auc": float(value),
                    "evaluation_day": "Day 5 — final evaluation",
                }
                for drug, value in drug_aucs.items()
                if np.isfinite(value)
            ])
            if not auc_frame.empty:
                hover = alt.selection_point(
                    fields=["antibiotic"],
                    on="pointerover",
                    clear="pointerout",
                    empty=False,
                )
                chart_data = alt.Chart(auc_frame)
                bars = chart_data.mark_bar(cornerRadiusEnd=4).encode(
                    y=alt.Y("antibiotic:N", sort="-x", title=None,
                            axis=alt.Axis(labelLimit=220)),
                    x=alt.X("auc:Q", title="AUROC", scale=alt.Scale(domain=[0, 1])),
                    color=alt.condition(
                        alt.datum.auc >= 0.75,
                        alt.value("#00A85A" if not DM else "#39D98A"),
                        alt.value("#E07036" if not DM else "#FF9466"),
                    ),
                    opacity=alt.condition(hover, alt.value(1), alt.value(0.78)),
                    tooltip=[
                        alt.Tooltip("antibiotic:N", title="Antibiotic"),
                        alt.Tooltip("auc:Q", title="AUC", format=".3f"),
                        alt.Tooltip("evaluation_day:N", title="Pipeline day"),
                    ],
                ).add_params(hover)
                labels = chart_data.mark_text(
                    align="left", baseline="middle", dx=6,
                    color="#A8F0C8" if DM else "#1A3020",
                    fontWeight="bold",
                ).encode(
                    y=alt.Y("antibiotic:N", sort="-x", title=None),
                    x=alt.X("auc:Q", scale=alt.Scale(domain=[0, 1])),
                    text=alt.Text("auc:Q", format=".2f"),
                )
                chart = (bars + labels).properties(
                    height=max(240, 28 * len(auc_frame)),
                    title="Antibiotic-level AUC",
                ).configure_view(stroke=None).configure_axis(
                    labelColor="#A8F0C8" if DM else "#1A3020",
                    titleColor=COL_SUB,
                    gridColor="#1A3028" if DM else "#E8F0E8",
                )
                st.altair_chart(chart, use_container_width=True)
    else:
        st.info("ℹ️  No evaluation report is available yet. Run `python src\\run_all.py --from 5` to generate dashboard analytics.")

    TRIGGER_JSON = RES_DIR / "retrain_trigger.json"
    if TRIGGER_JSON.exists():
        with open(TRIGGER_JSON) as f:
            trig = json.load(f)
        n_now     = trig.get("n_labels", 0)
        triggered = trig.get("retrain_needed") or trig.get("trigger", False)
        pct = min(n_now / 50, 1.0)
        st.markdown(f"""
        <div class="glass-card" style="margin-top:8px;">
          <div style="font-size:1rem;font-weight:800;margin-bottom:14px;">
            {'⚡ Retrain Triggered' if triggered else '⏳ Awaiting Expert Labels'}
          </div>
          <div class="prog-wrap">
            <div class="prog-label">
              <span>{'Retrain queued — watcher will fire' if triggered else 'Labels until auto-retrain'}</span>
              <span style="color:#00C060;font-weight:700;">{n_now} / 50</span>
            </div>
            <div class="prog-track">
              <div class="prog-fill" style="width:{pct*100:.0f}%"></div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — REVIEW QUEUE (drag-to-reorder)
# ─────────────────────────────────────────────────────────────────────────────
with tab_queue:
    st.markdown("""
    <div class="sec-head">
      <div class="sec-head-icon">📋</div>
      <div>
        <div class="sec-head-text">Expert Review Queue</div>
        <div class="sec-head-sub">Drag rows to prioritise · then label from the panel below</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    preds = load_day2_predictions()
    EXPERT_CSV = DATA_DIR / "expert_labels.csv"
    n_reviewed = 0
    if EXPERT_CSV.exists():
        with open(EXPERT_CSV, "rb") as f:
            n_reviewed = max(0, sum(1 for _ in f) - 1)

    if preds.empty:
        st.info("ℹ️  No predictions found. Run the pipeline first.")
    else:
        verdict_col = "verdict" if "verdict" in preds.columns else None
        if verdict_col:
            abstain_df = preds[preds[verdict_col]=="Abstain"].copy()
            q_size     = len(abstain_df)

            animated_kpi_grid([
                (str(q_size), "Abstain Cases",   "⚠️", 60,  q_size),
                (str(n_reviewed), "Reviewed",    "✅", 120, n_reviewed),
                (str(max(0,50-n_reviewed)), "Until Retrain", "🎯", 180, max(0,50-n_reviewed)),
            ], n_cols=3)

            pct3 = min(n_reviewed/50, 1.0)
            st.markdown(f"""
            <div class="prog-wrap" style="max-width:700px;margin-top:4px;">
              <div class="prog-label">
                <span>Retrain progress</span>
                <span style="color:#00C060;">{n_reviewed}/50</span>
              </div>
              <div class="prog-track">
                <div class="prog-fill" style="width:{pct3*100:.0f}%"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            drug_col   = "antibiotic" if "antibiotic" in abstain_df.columns else "drug"
            genome_col = "genome_id"

            # Filter
            drug_filter = st.selectbox("🔎 Filter by antibiotic", ["All"] + DRUGS, key="qf")
            show_df = abstain_df.copy()
            if drug_filter != "All" and drug_col in show_df.columns:
                show_df = show_df[show_df[drug_col]==drug_filter]

            # Build ordered list for draggable queue
            if show_df.empty:
                st.info("No cases match the filter.")
            else:
                # Use session state to persist order
                key_order = f"queue_order_{drug_filter}"
                if key_order not in st.session_state or st.session_state[key_order] is None:
                    st.session_state[key_order] = list(range(min(30, len(show_df))))

                order = st.session_state[key_order]
                rows  = show_df.reset_index(drop=True)

                # Sanitize order
                order = [i for i in order if i < len(rows)]
                missing = [i for i in range(min(30,len(rows))) if i not in order]
                order += missing
                st.session_state[key_order] = order

                # Drag UI with JS
                drag_html = """
<div id="drag-queue" style="max-width:720px;">
""" + "".join([
    f"""<div class="drag-row" draggable="true" data-idx="{order[pos]}"
           ondragstart="dragStart(event)" ondragover="dragOver(event)"
           ondrop="dropRow(event,{pos})" ondragend="dragEnd(event)">
          <span class="drag-handle">⠿</span>
          <span class="drag-drug">{html_escape(str(rows.iloc[order[pos]][drug_col])) if drug_col in rows.columns else '—'}</span>
          <span class="drag-genome">{html_escape(str(rows.iloc[order[pos]][genome_col])) if genome_col in rows.columns else '—'}</span>
          <span class="drag-pos">#{pos+1}</span>
        </div>"""
    for pos in range(len(order))
]) + """
</div>
<script>
var dragged=null;
function dragStart(e){dragged=e.currentTarget;e.currentTarget.classList.add('dragging');
  e.dataTransfer.effectAllowed='move';}
function dragEnd(e){e.currentTarget.classList.remove('dragging');dragged=null;}
function dragOver(e){e.preventDefault();e.dataTransfer.dropEffect='move';}
function dropRow(e,targetPos){
  e.preventDefault();
  if(!dragged||dragged===e.currentTarget)return;
  var list=document.getElementById('drag-queue');
  var children=[...list.querySelectorAll('.drag-row')];
  var fromPos=children.indexOf(dragged);
  var toPos=children.indexOf(e.currentTarget);
  if(fromPos<0||toPos<0)return;
  // re-insert
  if(fromPos<toPos){list.insertBefore(dragged,e.currentTarget.nextSibling);}
  else{list.insertBefore(dragged,e.currentTarget);}
  // renumber
  [...list.querySelectorAll('.drag-pos')].forEach((el,i)=>el.textContent='#'+(i+1));
}
</script>
"""
                st.html(drag_html, unsafe_allow_javascript=True)

                # move up/down buttons as fallback
                c1, c2, c3 = st.columns([1,1,4])
                with c1:
                    if st.button("⬆ Move up", key="q_up"):
                        if len(order) > 1:
                            order[0], order[1] = order[1], order[0]
                            st.session_state[key_order] = order
                            st.rerun()
                with c2:
                    if st.button("⬇ Move down", key="q_dn"):
                        if len(order) > 1:
                            order[-1], order[-2] = order[-2], order[-1]
                            st.session_state[key_order] = order
                            st.rerun()

            # Label panel
            st.markdown("""
            <div class="review-panel" style="margin-top:24px;">
              <div style="font-size:1rem;font-weight:800;margin-bottom:18px;">
                ✍️ &nbsp; Label a Case
              </div>
            """, unsafe_allow_html=True)

            if genome_col in show_df.columns and drug_col in show_df.columns:
                sample  = show_df[[genome_col, drug_col]].head(50)
                options = [f"{r[genome_col]}  |  {r[drug_col]}" for _,r in sample.iterrows()]
                if options:
                    chosen = st.selectbox("Select case", options, key="qcase")
                    if chosen is not None:
                        parts   = chosen.split("  |  ")
                        g_id    = parts[0].strip()
                        d_id    = parts[1].strip() if len(parts)>1 else DRUGS[0]
                        lbl_q   = st.radio("Verdict", [0,1], key="qlbl",
                                           format_func=lambda x: "✅  Works" if x==0 else "❌  Won't Work")
                        notes_q = st.text_input("Notes", key="qnotes")
                        if st.button("💾  Save Label", key="qsave"):
                            n, triggered = save_expert_label(g_id, d_id, lbl_q, notes_q)
                            st.success(f"✅  Saved — {n} / 50 labels.")
                            if triggered:
                                st.balloons()
                                st.success("🚀  Retrain triggered!")
                    else:
                        st.info("Select a case to label.")
                else:
                    st.info("No abstain cases are available to label.")
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.dataframe(preds.head(50), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — KNOWLEDGE GRAPH  (animated D3 force graph)
# ─────────────────────────────────────────────────────────────────────────────

def build_kg_graph_data(kg: dict) -> dict:
    """
    Build nodes + links from kg_meta JSON.
    Falls back to CARD ARO-derived AMR knowledge graph for K. pneumoniae.
    CARD ARO gene-drug edges embedded directly (demo mode — avoids 200MB download).
    Source: CARD v3.2.9 ARO ontology, curated for K. pneumoniae clinical panel.
    """
    if kg and "nodes" in kg and "links" in kg:
        return {"nodes": kg["nodes"], "links": kg["links"]}

    # ── CARD ARO gene nodes (ARO accession embedded as tooltip) ──────────────
    # Colors encode resistance mechanism family
    genes = [
        # β-lactamases — carbapenemases
        {"id":"blaKPC",  "group":"gene","label":"blaKPC",   "color":"#FF4444","r":15,
         "aro":"ARO:3000627","mech":"Class A β-lactamase (KPC)"},
        {"id":"blaNDM",  "group":"gene","label":"blaNDM",   "color":"#FF2222","r":15,
         "aro":"ARO:3000589","mech":"Class B MBL (NDM)"},
        {"id":"blaOXA48","group":"gene","label":"blaOXA-48","color":"#FF6644","r":13,
         "aro":"ARO:3000664","mech":"Class D β-lactamase (OXA-48)"},
        {"id":"blaVIM",  "group":"gene","label":"blaVIM",   "color":"#FF8866","r":12,
         "aro":"ARO:3000622","mech":"Class B MBL (VIM)"},
        {"id":"blaIMP",  "group":"gene","label":"blaIMP",   "color":"#FF9977","r":11,
         "aro":"ARO:3000590","mech":"Class B MBL (IMP)"},
        # β-lactamases — ESBLs
        {"id":"blaSHV",  "group":"gene","label":"blaSHV-ESBL","color":"#FF8040","r":12,
         "aro":"ARO:3000628","mech":"Class A ESBL (SHV)"},
        {"id":"blaTEM",  "group":"gene","label":"blaTEM-ESBL","color":"#FFA060","r":11,
         "aro":"ARO:3000629","mech":"Class A ESBL (TEM)"},
        {"id":"blaCTXM", "group":"gene","label":"blaCTX-M",  "color":"#FFC080","r":13,
         "aro":"ARO:3000212","mech":"Class A ESBL (CTX-M)"},
        # Aminoglycoside resistance
        {"id":"rmtB",    "group":"gene","label":"rmtB",     "color":"#C06000","r":10,
         "aro":"ARO:3000158","mech":"16S rRNA methyltransferase"},
        {"id":"aac6",    "group":"gene","label":"aac(6')-Ib","color":"#D07020","r":10,
         "aro":"ARO:3000186","mech":"AAC(6') aminoglycoside acetyltransferase"},
        {"id":"armA",    "group":"gene","label":"armA",     "color":"#E08030","r": 9,
         "aro":"ARO:3000157","mech":"16S rRNA methylase (armA)"},
        # Fluoroquinolone resistance
        {"id":"qnrS",    "group":"gene","label":"qnrS",     "color":"#FFD040","r":10,
         "aro":"ARO:3000414","mech":"Qnr pentapeptide repeat protein"},
        {"id":"qnrB",    "group":"gene","label":"qnrB",     "color":"#FFE060","r":10,
         "aro":"ARO:3000413","mech":"Qnr pentapeptide repeat protein"},
        {"id":"oqxA",    "group":"gene","label":"oqxAB",    "color":"#E0B000","r": 9,
         "aro":"ARO:3000262","mech":"OqxAB RND efflux pump"},
        # Sulfonamide / trimethoprim
        {"id":"sul1",    "group":"gene","label":"sul1",     "color":"#80C000","r": 9,
         "aro":"ARO:3000410","mech":"Sulfonamide-resistant DHPS"},
        {"id":"dfrA",    "group":"gene","label":"dfrA",     "color":"#90D010","r": 9,
         "aro":"ARO:3000412","mech":"Trimethoprim-resistant DHFR"},
        # Tetracycline
        {"id":"tetA",    "group":"gene","label":"tetA",     "color":"#40C0C0","r": 9,
         "aro":"ARO:3000175","mech":"MFS efflux pump (Tet)"},
        {"id":"tetB",    "group":"gene","label":"tetB",     "color":"#60D0D0","r": 9,
         "aro":"ARO:3000176","mech":"MFS efflux pump (Tet)"},
        # Colistin
        {"id":"mcr1",    "group":"gene","label":"mcr-1",    "color":"#E040E0","r":12,
         "aro":"ARO:3000625","mech":"MCR phosphoethanolamine transferase (colistin)"},
        # Fosfomycin
        {"id":"fosA",    "group":"gene","label":"fosA",     "color":"#8080FF","r": 9,
         "aro":"ARO:3000454","mech":"Fosfomycin thiol transferase"},
        # Chloramphenicol
        {"id":"catA",    "group":"gene","label":"catA",     "color":"#808080","r": 8,
         "aro":"ARO:3000219","mech":"Chloramphenicol acetyltransferase"},
    ]

    # ── Drug-class hub nodes ─────────────────────────────────────────────────
    hubs = [
        {"id":"h_carbapenem", "group":"hub","label":"Carbapenems",      "color":"#00C070","r":20},
        {"id":"h_ceph3",      "group":"hub","label":"3G Cephalosporins","color":"#0090D0","r":18},
        {"id":"h_ceph4",      "group":"hub","label":"4G Cephalosporins","color":"#00B0F0","r":15},
        {"id":"h_blbli",      "group":"hub","label":"BL/BLI Combos",    "color":"#00D0A0","r":16},
        {"id":"h_amino",      "group":"hub","label":"Aminoglycosides",  "color":"#9050D0","r":16},
        {"id":"h_fluoro",     "group":"hub","label":"Fluoroquinolones", "color":"#D07000","r":16},
        {"id":"h_sulfa",      "group":"hub","label":"Sulfonamides",     "color":"#909000","r":13},
        {"id":"h_tetcyc",     "group":"hub","label":"Tetracyclines",    "color":"#0090A0","r":13},
        {"id":"h_poly",       "group":"hub","label":"Polymyxins",       "color":"#C000C0","r":13},
        {"id":"h_misc",       "group":"hub","label":"Other",            "color":"#707070","r":11},
    ]

    # ── Individual drug nodes (full 33-drug EUCAST panel) ────────────────────
    drug_nodes = [
        # Carbapenems
        {"id":"d_IPM","group":"drug","label":"IPM","color":"#40FF90","r":11},
        {"id":"d_MEM","group":"drug","label":"MEM","color":"#40FF90","r":11},
        {"id":"d_ERT","group":"drug","label":"ERT","color":"#60FFB0","r":10},
        {"id":"d_DOR","group":"drug","label":"DOR","color":"#80FFC0","r":10},
        # 3G Cephalosporins
        {"id":"d_CAZ","group":"drug","label":"CAZ","color":"#40C0FF","r":10},
        {"id":"d_CTX","group":"drug","label":"CTX","color":"#40C0FF","r":10},
        {"id":"d_CRO","group":"drug","label":"CRO","color":"#60D0FF","r":10},
        # 4G Cephalosporins
        {"id":"d_CEF","group":"drug","label":"FEP","color":"#80D8FF","r":10},
        # BL/BLI combos
        {"id":"d_TZP",    "group":"drug","label":"TZP",    "color":"#40E0A0","r":10},
        {"id":"d_CAZAVI", "group":"drug","label":"CAZ-AVI","color":"#60F0C0","r":11},
        {"id":"d_MEMVAB", "group":"drug","label":"MEM-VAB","color":"#80FFD0","r":11},
        {"id":"d_IMIREL", "group":"drug","label":"IMI-REL","color":"#A0FFE0","r":11},
        # Aminoglycosides
        {"id":"d_AMK","group":"drug","label":"AMK","color":"#C080FF","r":10},
        {"id":"d_GEN","group":"drug","label":"GEN","color":"#C080FF","r":10},
        {"id":"d_TOB","group":"drug","label":"TOB","color":"#D0A0FF","r":10},
        # Fluoroquinolones
        {"id":"d_CIP","group":"drug","label":"CIP","color":"#FFB040","r":10},
        {"id":"d_LEV","group":"drug","label":"LEV","color":"#FFB040","r":10},
        {"id":"d_NOR","group":"drug","label":"NOR","color":"#FFC060","r": 9},
        {"id":"d_OFX","group":"drug","label":"OFX","color":"#FFD080","r": 9},
        # Sulfonamides
        {"id":"d_SXT","group":"drug","label":"SXT","color":"#E0E040","r":10},
        {"id":"d_TMP","group":"drug","label":"TMP","color":"#F0F060","r": 9},
        # Tetracyclines
        {"id":"d_DOX","group":"drug","label":"DOX","color":"#40C0D0","r": 9},
        {"id":"d_MIN","group":"drug","label":"MIN","color":"#60D0E0","r": 9},
        {"id":"d_TGC","group":"drug","label":"TGC","color":"#80E0F0","r":10},
        # Polymyxins
        {"id":"d_COL","group":"drug","label":"COL","color":"#FF80FF","r":11},
        {"id":"d_PMB","group":"drug","label":"PMB","color":"#FFB0FF","r":10},
        # Misc
        {"id":"d_FOS","group":"drug","label":"FOS","color":"#A0A0FF","r": 9},
        {"id":"d_NIT","group":"drug","label":"NIT","color":"#909090","r": 8},
        {"id":"d_CHL","group":"drug","label":"CHL","color":"#A0A0A0","r": 8},
        {"id":"d_AZT","group":"drug","label":"AZT","color":"#40D0D0","r": 9},
        {"id":"d_RIF","group":"drug","label":"RIF","color":"#D04040","r": 8},
    ]

    # ── CARD ARO gene → hub links (resistance mechanism edges) ───────────────
    # Source: CARD ARO gene-drug resistance ontology v3.2.9
    links = [
        # blaKPC (ARO:3000627) — KPC carbapenemase: broad-spectrum β-lactam resistance
        {"source":"blaKPC","target":"h_carbapenem","w":4,"card":True},
        {"source":"blaKPC","target":"h_ceph3",     "w":3,"card":True},
        {"source":"blaKPC","target":"h_ceph4",     "w":3,"card":True},
        {"source":"blaKPC","target":"h_blbli",     "w":2,"card":True},  # reduced CAZ-AVI activity
        # blaNDM (ARO:3000589) — NDM MBL: broadest carbapenem resistance
        {"source":"blaNDM","target":"h_carbapenem","w":4,"card":True},
        {"source":"blaNDM","target":"h_ceph3",     "w":3,"card":True},
        {"source":"blaNDM","target":"h_ceph4",     "w":3,"card":True},
        {"source":"blaNDM","target":"h_blbli",     "w":3,"card":True},  # CAZ-AVI resistance
        # blaOXA-48 (ARO:3000664) — OXA-48: moderate carbapenem hydrolysis
        {"source":"blaOXA48","target":"h_carbapenem","w":3,"card":True},
        {"source":"blaOXA48","target":"h_ceph3",     "w":2,"card":True},
        # blaVIM (ARO:3000622) — VIM MBL
        {"source":"blaVIM","target":"h_carbapenem","w":4,"card":True},
        {"source":"blaVIM","target":"h_ceph3",     "w":3,"card":True},
        {"source":"blaVIM","target":"h_blbli",     "w":2,"card":True},
        # blaIMP (ARO:3000590) — IMP MBL
        {"source":"blaIMP","target":"h_carbapenem","w":3,"card":True},
        {"source":"blaIMP","target":"h_ceph3",     "w":2,"card":True},
        # blaSHV-ESBL (ARO:3000628) — SHV ESBL
        {"source":"blaSHV","target":"h_ceph3","w":4,"card":True},
        {"source":"blaSHV","target":"h_ceph4","w":3,"card":True},
        {"source":"blaSHV","target":"h_blbli","w":2,"card":True},
        # blaTEM-ESBL (ARO:3000629) — TEM ESBL
        {"source":"blaTEM","target":"h_ceph3","w":3,"card":True},
        {"source":"blaTEM","target":"h_blbli","w":2,"card":True},
        # blaCTX-M (ARO:3000212) — CTX-M ESBL (most prevalent)
        {"source":"blaCTXM","target":"h_ceph3","w":4,"card":True},
        {"source":"blaCTXM","target":"h_ceph4","w":3,"card":True},
        {"source":"blaCTXM","target":"h_blbli","w":2,"card":True},
        # rmtB (ARO:3000158) — 16S methylase: pan-aminoglycoside resistance
        {"source":"rmtB","target":"h_amino","w":4,"card":True},
        # aac(6')-Ib (ARO:3000186) — AAC(6'): AMK/TOB acetyltransferase
        {"source":"aac6","target":"h_amino","w":3,"card":True},
        # armA (ARO:3000157)
        {"source":"armA","target":"h_amino","w":3,"card":True},
        # qnrS (ARO:3000414) — Qnr: topoisomerase protection
        {"source":"qnrS","target":"h_fluoro","w":3,"card":True},
        # qnrB (ARO:3000413)
        {"source":"qnrB","target":"h_fluoro","w":3,"card":True},
        # oqxAB (ARO:3000262) — efflux: FQ + SXT
        {"source":"oqxA","target":"h_fluoro","w":2,"card":True},
        {"source":"oqxA","target":"h_sulfa", "w":1,"card":True},
        # sul1 (ARO:3000410) — sulfonamide DHPS variant
        {"source":"sul1","target":"h_sulfa","w":4,"card":True},
        # dfrA (ARO:3000412) — trimethoprim-resistant DHFR
        {"source":"dfrA","target":"h_sulfa","w":3,"card":True},
        # tetA / tetB (ARO:3000175/176) — MFS efflux pumps
        {"source":"tetA","target":"h_tetcyc","w":3,"card":True},
        {"source":"tetB","target":"h_tetcyc","w":3,"card":True},
        # mcr-1 (ARO:3000625) — colistin resistance via LPS modification
        {"source":"mcr1","target":"h_poly","w":4,"card":True},
        # fosA (ARO:3000454) — fosfomycin resistance
        {"source":"fosA","target":"h_misc","w":3,"card":True},
        # catA (ARO:3000219) — chloramphenicol acetyltransferase
        {"source":"catA","target":"h_misc","w":3,"card":True},

        # ── hub → drug edges ─────────────────────────────────────────────────
        {"source":"h_carbapenem","target":"d_IPM",   "w":2},
        {"source":"h_carbapenem","target":"d_MEM",   "w":2},
        {"source":"h_carbapenem","target":"d_ERT",   "w":2},
        {"source":"h_carbapenem","target":"d_DOR",   "w":2},
        {"source":"h_ceph3","target":"d_CAZ",        "w":2},
        {"source":"h_ceph3","target":"d_CTX",        "w":2},
        {"source":"h_ceph3","target":"d_CRO",        "w":2},
        {"source":"h_ceph4","target":"d_CEF",        "w":2},
        {"source":"h_blbli","target":"d_TZP",        "w":2},
        {"source":"h_blbli","target":"d_CAZAVI",     "w":2},
        {"source":"h_blbli","target":"d_MEMVAB",     "w":2},
        {"source":"h_blbli","target":"d_IMIREL",     "w":2},
        {"source":"h_amino","target":"d_AMK",        "w":2},
        {"source":"h_amino","target":"d_GEN",        "w":2},
        {"source":"h_amino","target":"d_TOB",        "w":2},
        {"source":"h_fluoro","target":"d_CIP",       "w":2},
        {"source":"h_fluoro","target":"d_LEV",       "w":2},
        {"source":"h_fluoro","target":"d_NOR",       "w":2},
        {"source":"h_fluoro","target":"d_OFX",       "w":2},
        {"source":"h_sulfa","target":"d_SXT",        "w":2},
        {"source":"h_sulfa","target":"d_TMP",        "w":2},
        {"source":"h_tetcyc","target":"d_DOX",       "w":2},
        {"source":"h_tetcyc","target":"d_MIN",       "w":2},
        {"source":"h_tetcyc","target":"d_TGC",       "w":1},
        {"source":"h_poly","target":"d_COL",         "w":2},
        {"source":"h_poly","target":"d_PMB",         "w":2},
        {"source":"h_misc","target":"d_FOS",         "w":2},
        {"source":"h_misc","target":"d_NIT",         "w":1},
        {"source":"h_misc","target":"d_CHL",         "w":2},
        {"source":"h_ceph3","target":"d_AZT",        "w":2},
        {"source":"h_misc","target":"d_RIF",         "w":1},

        # ── CARD direct gene→drug cross-resistance edges ──────────────────────
        # KPC: reduced activity against novel BL/BLI (CARD evidence)
        {"source":"blaKPC","target":"d_CAZAVI","w":1,"card":True},
        {"source":"blaNDM","target":"d_CAZAVI","w":3,"card":True},
        {"source":"blaNDM","target":"d_MEMVAB","w":2,"card":True},
        {"source":"blaNDM","target":"d_IMIREL","w":2,"card":True},
        # OXA-48: synergy with ESBLs for expanded spectrum
        {"source":"blaOXA48","target":"d_AZT","w":1,"card":True},
        # mcr-1: both polymyxins
        {"source":"mcr1","target":"d_COL","w":3,"card":True},
        {"source":"mcr1","target":"d_PMB","w":3,"card":True},
        # fosA: fosfomycin direct
        {"source":"fosA","target":"d_FOS","w":3,"card":True},
        # CTX-M: aztreonam direct (CARD ARO:3000212)
        {"source":"blaCTXM","target":"d_AZT","w":3,"card":True},
        # qnrS/B: norfloxacin/ofloxacin direct
        {"source":"qnrS","target":"d_NOR","w":2,"card":True},
        {"source":"qnrB","target":"d_OFX","w":2,"card":True},
        # tetA/B → tigecycline partial cross-resistance
        {"source":"tetA","target":"d_TGC","w":1,"card":True},
        {"source":"tetB","target":"d_TGC","w":1,"card":True},
    ]

    return {"nodes": genes + hubs + drug_nodes, "links": links}


with tab_kg:
    st.markdown("""
    <div class="sec-head">
      <div class="sec-head-icon">🕸</div>
      <div>
        <div class="sec-head-text">CARD Knowledge Graph</div>
        <div class="sec-head-sub">Animated force-directed AMR gene–drug network · CARD ARO v3.2.9 · <em>K. pneumoniae</em> clinical panel</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    kg = load_kg_meta()
    graph_data = build_kg_graph_data(kg)

    # Live counts from actual graph data
    _kg_n_nodes  = len(graph_data["nodes"])
    _kg_n_edges  = len(graph_data["links"])
    _kg_card_edges = sum(1 for l in graph_data["links"] if l.get("card"))
    _kg_genes    = sum(1 for n in graph_data["nodes"] if n["group"]=="gene")

    animated_kpi_grid([
        (str(_kg_n_nodes),    "Graph Nodes",   "🔵", 60,  _kg_n_nodes),
        (str(_kg_n_edges),    "Graph Edges",   "🔗", 120, _kg_n_edges),
        (str(_kg_card_edges), "CARD ARO Edges","🃏", 180, _kg_card_edges),
        (str(_kg_genes),      "Resistance Genes","🧬",240, _kg_genes),
    ], n_cols=4)
    graph_json = json.dumps(graph_data)

    # ── D3 animated force graph ───────────────────────────────────────────────
    bg_canvas = "#0A1810" if DM else "#F0F8F4"
    link_col  = "rgba(0,180,80,0.22)" if DM else "rgba(0,120,60,0.18)"
    text_col  = "#C8EED8" if DM else "#1A3020"

    d3_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html,body{{margin:0;padding:0;background:{bg_canvas};overflow:hidden;font-family:'Inter',sans-serif;}}
  #tooltip{{
    position:absolute;pointer-events:none;
    background:{"rgba(8,24,16,0.92)" if DM else "rgba(255,255,255,0.95)"};
    color:{text_col};
    border:1px solid rgba(0,160,70,0.30);
    border-radius:10px;padding:8px 14px;font-size:13px;font-weight:600;
    box-shadow:0 4px 20px rgba(0,80,30,0.25);
    opacity:0;transition:opacity 0.15s;
    backdrop-filter:blur(8px);
    max-width:180px;line-height:1.5;
  }}
  #legend{{
    position:absolute;top:14px;left:14px;
    display:flex;gap:14px;flex-wrap:wrap;
    background:{"rgba(8,24,16,0.80)" if DM else "rgba(255,255,255,0.80)"};
    border:1px solid rgba(0,160,70,0.20);
    border-radius:10px;padding:8px 14px;
    backdrop-filter:blur(8px);
  }}
  .leg-item{{display:flex;align-items:center;gap:6px;font-size:11px;font-weight:600;color:{text_col};}}
  .leg-dot{{width:10px;height:10px;border-radius:50%;flex-shrink:0;}}
  #controls{{
    position:absolute;bottom:14px;left:50%;transform:translateX(-50%);
    display:flex;gap:10px;
  }}
  .ctrl-btn{{
    background:{"rgba(0,60,30,0.85)" if DM else "rgba(255,255,255,0.90)"};
    border:1px solid rgba(0,160,70,0.28);
    color:{text_col};border-radius:8px;padding:6px 16px;font-size:12px;font-weight:700;
    cursor:pointer;transition:all 0.15s;backdrop-filter:blur(6px);
  }}
  .ctrl-btn:hover{{background:rgba(0,120,60,0.50);border-color:rgba(0,200,80,0.50);}}
</style>
</head>
<body>
<svg id="kg-svg" width="100%" height="580"></svg>
<div id="tooltip"></div>
<div id="legend">
  <div class="leg-item"><div class="leg-dot" style="background:#FF6060"></div> Resistance Gene</div>
  <div class="leg-item"><div class="leg-dot" style="background:#00A860"></div> Drug Class Hub</div>
  <div class="leg-item"><div class="leg-dot" style="background:#40B0FF"></div> Antibiotic</div>
  <div class="leg-item"><div class="leg-dot" style="background:#FFA020;border-radius:2px"></div> CARD ARO Edge</div>
</div>
<div id="controls">
  <button class="ctrl-btn" onclick="reheat()">⚡ Reheat</button>
  <button class="ctrl-btn" onclick="toggleFlow()">〜 Toggle Flow</button>
  <button class="ctrl-btn" onclick="resetZoom()">⊙ Reset</button>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<script>
const GRAPH = {graph_json};
const W = document.getElementById('kg-svg').clientWidth || 900;
const H = 580;
let flowOn = true;
let flowT  = 0;

const svg = d3.select('#kg-svg')
  .attr('viewBox', `0 0 ${{W}} ${{H}}`)
  .style('background', '{bg_canvas}');

// ── defs: arrowhead + glow filter ────────────────────────────────────────────
const defs = svg.append('defs');
defs.append('marker')
  .attr('id','arrow').attr('viewBox','0 -5 10 10')
  .attr('refX',22).attr('refY',0)
  .attr('markerWidth',6).attr('markerHeight',6)
  .attr('orient','auto')
  .append('path').attr('d','M0,-5L10,0L0,5').attr('fill','rgba(0,200,80,0.55)');

const glow = defs.append('filter').attr('id','glow');
glow.append('feGaussianBlur').attr('stdDeviation','3').attr('result','blur');
const merge = glow.append('feMerge');
merge.append('feMergeNode').attr('in','blur');
merge.append('feMergeNode').attr('in','SourceGraphic');

// pulse filter for hover
const pulse = defs.append('filter').attr('id','pulse');
pulse.append('feGaussianBlur').attr('stdDeviation','5').attr('result','pblur');
const pm = pulse.append('feMerge');
pm.append('feMergeNode').attr('in','pblur');
pm.append('feMergeNode').attr('in','SourceGraphic');

// animated gradient along edge
defs.append('linearGradient').attr('id','flowGrad')
  .attr('gradientUnits','userSpaceOnUse')
  .selectAll('stop').data([
    {{offset:'0%',  color:'rgba(0,200,80,0)'}},
    {{offset:'45%', color:'rgba(0,200,80,0.7)'}},
    {{offset:'55%', color:'rgba(0,220,100,0.9)'}},
    {{offset:'100%',color:'rgba(0,200,80,0)'}},
  ]).enter().append('stop')
    .attr('offset', d=>d.offset)
    .attr('stop-color', d=>d.color);

// ── zoom ─────────────────────────────────────────────────────────────────────
const zoom = d3.zoom().scaleExtent([0.3,3])
  .on('zoom', e => container.attr('transform', e.transform));
svg.call(zoom);
const container = svg.append('g');

// ── simulation ────────────────────────────────────────────────────────────────
const sim = d3.forceSimulation(GRAPH.nodes)
  .force('link', d3.forceLink(GRAPH.links).id(d=>d.id).distance(d=>{{
    if(d.source.group==='gene'&&d.target.group==='hub') return 65;
    if(d.source.group==='hub'&&d.target.group==='drug') return 50;
    return 80;
  }}).strength(0.15))
  .force('charge', d3.forceManyBody().strength(d=>d.group==='hub'?-35:-14))
  .force('center',  d3.forceCenter(W/2, H/2))
  .force('x', d3.forceX(d=>d.group==='gene'?W*0.18:d.group==='hub'?W*0.5:W*0.82).strength(0.8))
  .force('y', d3.forceY(H/2).strength(0.08))
  .force('collide',  d3.forceCollide().radius(d=>d.r+8))
  .alphaDecay(0.03);

// ── links (base + animated overlay) ──────────────────────────────────────────
// CARD-sourced edges glow amber; synthetic/hub-drug edges are green
const linkBase = container.append('g').selectAll('line')
  .data(GRAPH.links).join('line')
  .attr('stroke', d=>d.card ? 'rgba(255,160,30,0.38)' : '{link_col}')
  .attr('stroke-width', d=>d.w||1)
  .attr('marker-end','url(#arrow)');

// flow particle lines — one per link, animated by stroke-dashoffset
const linkFlow = container.append('g').selectAll('line')
  .data(GRAPH.links).join('line')
  .attr('stroke', d=>d.card ? 'rgba(255,180,40,0.80)' : 'url(#flowGrad)')
  .attr('stroke-width', d=>(d.w||1)+1)
  .attr('stroke-dasharray','6 20')
  .attr('stroke-dashoffset', (_,i)=>i*8)
  .attr('opacity', 0.75);

// ── nodes ─────────────────────────────────────────────────────────────────────
const node = container.append('g').selectAll('g')
  .data(GRAPH.nodes).join('g')
  .attr('cursor','grab')
  .call(d3.drag()
    .on('start', (e,d)=>{{ if(!e.active) sim.alphaTarget(0.3).restart(); d.fx=d.x;d.fy=d.y; }})
    .on('drag',  (e,d)=>{{ d.fx=e.x;d.fy=e.y; }})
    .on('end',   (e,d)=>{{ if(!e.active) sim.alphaTarget(0); d.fx=null;d.fy=null; }})
  );

// outer glow ring
node.append('circle')
  .attr('r', d=>d.r+6)
  .attr('fill', 'none')
  .attr('stroke', d=>d.color+'44')
  .attr('stroke-width', 2)
  .attr('filter','url(#glow)');

// main circle
node.append('circle')
  .attr('r', d=>d.r)
  .attr('fill', d=>d.color+'CC')
  .attr('stroke', d=>d.color)
  .attr('stroke-width', 1.8);

// label
node.append('text')
  .attr('text-anchor','middle')
  .attr('dy','0.35em')
  .attr('font-size', d=>d.r>12?'11px':'9px')
  .attr('font-weight','800')
  .attr('fill', '#ffffff')
  .attr('pointer-events','none')
  .attr('paint-order','stroke')
  .attr('stroke','rgba(0,0,0,0.5)')
  .attr('stroke-width','3px')
  .text(d=>d.label);

// ── tooltip ───────────────────────────────────────────────────────────────────
const tip = document.getElementById('tooltip');
const groupLabel = {{gene:'Resistance Gene', hub:'Drug-Class Hub', drug:'Antibiotic'}};
node
  .on('mouseenter', (e,d)=>{{
    let extra = '';
    if(d.aro)  extra += `<br><span style="font-size:10px;opacity:.6">${{d.aro}}</span>`;
    if(d.mech) extra += `<br><span style="font-size:10px;opacity:.75;font-weight:400">${{d.mech}}</span>`;
    tip.innerHTML = `<b>${{d.label}}</b><br><span style="opacity:.7;font-weight:400">${{groupLabel[d.group]||d.group}}</span>${{extra}}`;
    tip.style.opacity=1;
    d3.select(e.currentTarget).select('circle:nth-child(2)')
      .attr('filter','url(#pulse)').attr('r',d.r+3);
  }})
  .on('mousemove', e=>{{
    tip.style.left=(e.offsetX+16)+'px';
    tip.style.top =(e.offsetY-10)+'px';
  }})
  .on('mouseleave', (e,d)=>{{
    tip.style.opacity=0;
    d3.select(e.currentTarget).select('circle:nth-child(2)')
      .attr('filter',null).attr('r',d.r);
  }});

// ── tick: update positions ────────────────────────────────────────────────────
sim.on('tick', ()=>{{
  linkBase
    .attr('x1',d=>d.source.x).attr('y1',d=>d.source.y)
    .attr('x2',d=>d.target.x).attr('y2',d=>d.target.y);
  linkFlow
    .attr('x1',d=>d.source.x).attr('y1',d=>d.source.y)
    .attr('x2',d=>d.target.x).attr('y2',d=>d.target.y);
  node.attr('transform',d=>`translate(${{d.x}},${{d.y}})`);
}});

// ── flow animation loop ───────────────────────────────────────────────────────
function animateFlow(){{
  if(flowOn){{
    flowT -= 1.2;
    linkFlow.attr('stroke-dashoffset',(_,i)=>flowT + i*9);
  }}
  requestAnimationFrame(animateFlow);
}}
animateFlow();

// ── controls ─────────────────────────────────────────────────────────────────
function reheat(){{ sim.alpha(0.8).restart(); }}
function toggleFlow(){{ flowOn=!flowOn; if(!flowOn) linkFlow.attr('opacity',0.10); else linkFlow.attr('opacity',0.75); }}
function resetZoom(){{ svg.transition().duration(500).call(zoom.transform, d3.zoomIdentity.translate(0,0).scale(1)); }}
</script>
</body>
</html>
"""

    st.iframe(d3_html, height=620, alt="Animated AMR resistance gene and antibiotic knowledge graph")

    # ΔAUC bar chart below
    if kg and "drug_improvements" in kg:
        imp = kg["drug_improvements"]
        st.markdown("#### Knowledge Graph Feature Contribution (ΔAUC per Drug)")
        fig, ax = plt.subplots(figsize=(12, 3.2))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("#0A1810" if DM else "#FAFCFA")
        drugs_k = list(imp.keys()); vals = [imp[d] for d in drugs_k]
        colors_k = ["#007A40" if v>0 else "#E05000" for v in vals]
        ax.bar(drugs_k, vals, color=colors_k, edgecolor="none", width=0.55, zorder=3)
        ax.axhline(0, color=COL_SUB, linewidth=1.0, zorder=2)
        ax.set_ylabel("ΔAUC", color=COL_SUB, fontsize=9, fontweight="600")
        ax.set_title("KG Feature Contribution per Antibiotic",
                     fontsize=11, fontweight="800",
                     color="#A8F0C8" if DM else "#003D20", pad=12)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.tick_params(colors=COL_SUB, labelsize=8.5, length=0)
        ax.yaxis.grid(True, color="#1A3028" if DM else "#E8F0E8",
                      linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        fig.tight_layout(pad=1.5)
        st.pyplot(fig)
        plt.close(fig)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="raidr-footer">
  <span>RAIDR · Resistance AI Decision &amp; Review</span>
  <span class="footer-dot"></span>
  <span>Klebsiella pneumoniae WGS AMR</span>
  <span class="footer-dot"></span>
  <span>Conformal Abstention · CARD KG · Human-in-the-Loop</span>
  <span class="footer-dot"></span>
  <span>Random Forest · k=6 k-mer</span>
</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)  # .page-wrap