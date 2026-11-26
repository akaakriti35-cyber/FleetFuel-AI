"""
FLEETFUEL AI — EARTHBOUND EDITION
=================================================================
Academic prototype: machine-learning fuel-economy estimation and
historical CO2 emissions analytics.

IMPLEMENTED   : Random Forest MPG regression (saved artifact), historical
                Auto MPG + CO2 Emissions Canada exploration, session logs.
NOT IMPLEMENTED (future work): live telematics, GPS, real-time fuel
                monitoring, route optimisation, measured carbon savings.

Run with:  streamlit run app.py
Needs beside it: mpg_model.joblib, cleaned_mpg.csv, cleaned_co2.csv
(optional: auto-mpg.csv, CO2 Emissions Canada.csv for raw-vs-clean facts)
"""
from __future__ import annotations

import base64
import html as _html
import math
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

# =========================================================
# 0. PALETTE, CONSTANTS, PAGE CONFIG
# =========================================================
NAVY, OCEAN, TEAL = "#172B36", "#203E48", "#286C72"
TEAL2, SKY, SAGE = "#3A9AA3", "#79B9C3", "#B5D99C"
CREAM, GOLD, FOREST = "#E9E5D8", "#E5C47B", "#244B3C"
INK, LINE = "#0E1A21", "#3C7F86"
FONT = "VT323, ui-monospace, Menlo, Consolas, monospace"

MODEL_FILE = "mpg_model.joblib"
KM_PER_L_PER_MPG = 0.425144      # US mpg -> km/L
L100_NUMERATOR = 235.2146        # US mpg -> L/100 km

# Previously obtained evaluation results (NOT recomputed by this dashboard)
METRICS = {
    "r2": 0.915, "mae": 1.58, "rmse": 2.14,
    "cv_mae": 1.96, "cv_sd": 0.20, "baseline_mae": 5.96,
}

ORIGIN_CODES = {"USA": 1, "Europe": 2, "Japan": 3}
ORIGIN_NAMES = {v: k for k, v in ORIGIN_CODES.items()}
ORIGIN_COLORS = {"USA": GOLD, "Europe": SKY, "Japan": SAGE}
CYL_COLORS = {3: CREAM, 4: SAGE, 5: SKY, 6: GOLD, 8: TEAL2}
FUEL_NAMES = {"X": "Regular gasoline", "Z": "Premium gasoline", "D": "Diesel",
              "E": "Ethanol (E85)", "N": "Natural gas"}
LABELS = {
    "mpg": "MPG (US)", "cylinders": "Cylinders", "displacement": "Displacement (cu in)",
    "horsepower": "Horsepower (hp)", "weight": "Weight (lbs)",
    "acceleration": "Acceleration (0-60 mph, s)", "model year": "Model year (19xx)",
    "origin": "Origin",
}

st.set_page_config(
    page_title="FleetFuel AI | Earthbound Edition",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_TOML = f"""[theme]
base = "dark"
primaryColor = "{SAGE}"
backgroundColor = "{NAVY}"
secondaryBackgroundColor = "{OCEAN}"
textColor = "{CREAM}"
font = "monospace"
"""


def ensure_theme_config() -> None:
    """Create .streamlit/config.toml (dark theme) if none exists. Never overwrites."""
    try:
        if Path.cwd().resolve() != BASE_DIR:
            return
        cfg = BASE_DIR / ".streamlit" / "config.toml"
        if cfg.exists() or (Path.home() / ".streamlit" / "config.toml").exists():
            return
        cfg.parent.mkdir(exist_ok=True)
        cfg.write_text(THEME_TOML, encoding="utf-8")
    except Exception:
        pass


ensure_theme_config()

# =========================================================
# 1. PIXEL ART: SPRITES, EARTH, STARFIELD  (pure Python -> SVG data URIs)
# =========================================================
TONES = {
    "K": INK, "N": NAVY, "O": OCEAN, "T": TEAL, "B": TEAL2, "S": SKY,
    "A": SAGE, "L": "#5E9B6B", "F": FOREST, "C": CREAM, "Y": GOLD,
}

SPRITES = {
    "leaf": [
        "..........KK",
        ".......KKKAK",
        ".....KKAAAAK",
        "....KAAAAAAK",
        "...KAAALAAAK",
        "..KAAALAAAK.",
        "..KAALAAAAK.",
        ".KAALAAAAK..",
        ".KALAAAAK...",
        "KKLAAAKK....",
        "KLKKKK......",
        "KK.........."],
    "tree": [
        ".....KK.....",
        "....KAAK....",
        "...KAAAAK...",
        "....KLLK....",
        "...KALLAK...",
        "..KAALLAAK..",
        "...KLLLLK...",
        "..KALLLLAK..",
        ".KAALLLLAAK.",
        "KKKKKYYKKKKK",
        ".....KYK....",
        ".....KKK...."],
    "pump": [
        "..KKKKKKK...",
        ".KSSSSSSSK..",
        ".KSKKKKKSK.K",
        ".KSKAAAKSKYK",
        ".KSKKKKKSKYK",
        ".KSSSSSSSKYK",
        ".KSSYYYSSKYK",
        ".KSSSSSSSKK.",
        ".KSSSSSSSK..",
        ".KSSSSSSSK..",
        "KKKKKKKKKKK.",
        "KSSSSSSSSSK."],
    "bus": [
        "..KKKKKKKKKKKK..",
        ".KAAAAAAAAAAAAK.",
        ".KASSKSSKSSKSSK.",
        ".KASSKSSKSSKSSK.",
        ".KAAAAAAAAAAAAK.",
        ".KAAAAAAAAAAAAYK",
        ".KKKKKKKKKKKKKKK",
        "..KCCK....KCCK..",
        "...KK......KK..."],
    "cloud": [
        "....KKKK......",
        "...KCCCCK.KK..",
        "..KCCCCCCKCCK.",
        ".KCCCCCCCCCCCK",
        "KCCCCCCCCCCCCK",
        "KCSSCCCCCCSSCK",
        ".KKKKKKKKKKKK."],
    "wave": [
        "..............",
        "...KK....KK...",
        "..KSSK..KSSK..",
        ".KSKKSKKSKKSK.",
        "KSK..KSSK..KSK",
        "KK....KK....KK",
        "BBBBBBBBBBBBBB",
        "TTTTTTTTTTTTTT"],
    "chart": [
        "............",
        "........KKK.",
        "........KSK.",
        "....KKK.KSK.",
        "....KAK.KSK.",
        "KKK.KAK.KSK.",
        "KYK.KAK.KSK.",
        "KYK.KAK.KSK.",
        "KYK.KAK.KSK.",
        "KKKKKKKKKKKK"],
    "log": [
        "..KKKKKK....",
        ".KCCCCCCKK..",
        ".KCKKKKCCKK.",
        ".KCCCCCCCCCK",
        ".KCKKKKKKCCK",
        ".KCCCCCCCCCK",
        ".KCKKKKCCCCK",
        ".KCCCCCCCCCK",
        ".KCKKKKKCCCK",
        ".KCCCCCCCCCK",
        ".KKKKKKKKKKK"],
    "spark": [
        "...K...",
        "...Y...",
        "..KYK..",
        "KYYYYYK",
        "..KYK..",
        "...Y...",
        "...K..."],
    "check": [
        "......KK",
        ".....KAK",
        "K...KAK.",
        "KK.KAK..",
        "KAKAK...",
        ".KAK....",
        "..K....."],
    "flag": [
        "KKKKKK..",
        "KYYYYKK.",
        "KYYYYYYK",
        "KYYYYKK.",
        "KKKKKK..",
        "K.......",
        "K.......",
        "K......."],
}


def _svg_uri(w: int, h: int, rects: list, extra: str = "") -> str:
    body = "".join(
        f'<rect x="{x}" y="{y}" width="{rw}" height="1" fill="{c}"'
        + (f' fill-opacity="{o}"' if o < 1 else "") + "/>"
        for (x, y, rw, c, o) in rects
    )
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
           f'shape-rendering="crispEdges">{extra}{body}</svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def _runs(grid: list) -> list:
    """grid: rows of (color, opacity) or None -> merged horizontal rects."""
    rects = []
    for y, row in enumerate(grid):
        x = 0
        while x < len(row):
            cell = row[x]
            if cell is None:
                x += 1
                continue
            e = x
            while e + 1 < len(row) and row[e + 1] == cell:
                e += 1
            rects.append((x, y, e - x + 1, cell[0], cell[1]))
            x = e + 1
    return rects


@st.cache_data(show_spinner=False)
def sprite_uri(name: str) -> str:
    rows = SPRITES[name]
    grid = [[(TONES[ch], 1) if ch in TONES else None for ch in r] for r in rows]
    return _svg_uri(len(rows[0]), len(rows), _runs(grid))


def sprite_img(name: str, px: int = 36, cls: str = "") -> str:
    h = round(px * len(SPRITES[name]) / len(SPRITES[name][0]))
    return (f'<img class="ff-spr {cls}" src="{sprite_uri(name)}" '
            f'width="{px}" height="{h}" alt=""/>')


# Very coarse continent outlines (lon, lat) - decorative only
LAND = {
    "africa": [(-17, 21), (-10, 30), (-5, 36), (10, 37), (20, 32), (32, 31), (35, 28), (43, 12),
               (51, 12), (44, 2), (40, -10), (40, -16), (33, -26), (20, -35), (15, -28), (12, -15),
               (13, -5), (9, 3), (-8, 4), (-17, 14)],
    "eurasia": [(-10, 36), (-9, 43), (-2, 48), (5, 52), (10, 58), (5, 62), (15, 69), (30, 71),
                (60, 70), (100, 77), (140, 73), (180, 68), (170, 60), (155, 58), (142, 52),
                (135, 43), (128, 35), (122, 30), (122, 22), (108, 21), (105, 10), (100, 13),
                (103, 1), (98, 8), (94, 17), (88, 22), (80, 15), (77, 8), (73, 18), (67, 25),
                (57, 25), (57, 27), (48, 30), (50, 25), (56, 24), (59, 22), (52, 16), (43, 13),
                (35, 28), (32, 31), (36, 36), (27, 37), (26, 41), (20, 40), (18, 40), (12, 44),
                (8, 44), (3, 43), (-2, 37)],
    "n_america": [(-168, 66), (-141, 70), (-95, 72), (-80, 68), (-62, 58), (-55, 50), (-67, 44),
                  (-76, 36), (-81, 30), (-80, 25), (-90, 29), (-97, 26), (-97, 19), (-88, 21),
                  (-84, 15), (-80, 8), (-92, 15), (-105, 22), (-112, 30), (-117, 33), (-124, 40),
                  (-125, 49), (-135, 58), (-152, 60), (-165, 62)],
    "s_america": [(-80, 8), (-72, 12), (-62, 10), (-50, 0), (-35, -6), (-39, -15), (-48, -26),
                  (-58, -38), (-65, -42), (-68, -52), (-72, -50), (-73, -40), (-71, -28),
                  (-70, -18), (-76, -14), (-81, -5), (-79, 2)],
    "australia": [(114, -22), (122, -18), (130, -12), (137, -12), (142, -11), (146, -19),
                  (153, -26), (150, -37), (141, -38), (131, -31), (116, -35), (113, -26)],
    "greenland": [(-55, 60), (-45, 60), (-20, 70), (-20, 80), (-60, 82), (-70, 76)],
    "japan": [(130, 31), (135, 34), (140, 36), (142, 40), (141, 45), (138, 38), (132, 34)],
    "uk": [(-5, 50), (1, 51), (0, 55), (-3, 58), (-6, 56)],
    "indonesia": [(95, 5), (105, -6), (115, -8), (120, -9), (110, -2), (100, 2)],
}

RAMPS = {
    "ocean":  ["#17404C", "#1F5A66", "#286C72", "#3A9AA3"],
    "forest": ["#1C3A2E", "#244B3C", "#3F7A55", "#6FA77C"],
    "green":  ["#244B3C", "#3F7A55", "#6FA77C", "#B5D99C"],
    "desert": ["#8A7340", "#B39A58", "#D2B96E", "#E5C47B"],
    "ice":    ["#9DB3B5", "#C9D3CC", "#E9E5D8", "#F5F2E8"],
}


def _in_poly(lon: float, lat: float, poly: list) -> bool:
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


@st.cache_data(show_spinner=False)
def earth_uri(n: int = 48, lon0: float = 72.0, lat0: float = 18.0) -> str:
    """Pixel-art planet Earth: orthographic projection, dithered shading, clouds, atmosphere."""
    margin = 4
    total = n + 2 * margin
    radius = n / 2
    phi0, lam0 = math.radians(lat0), math.radians(lon0)
    light = np.array([-0.55, 0.55, 0.62])
    light = light / np.linalg.norm(light)
    bayer = [[0, 2], [3, 1]]
    grid = [[None] * total for _ in range(total)]
    for j in range(total):
        for i in range(total):
            x = (i + 0.5 - total / 2) / radius
            y = -(j + 0.5 - total / 2) / radius
            r2 = x * x + y * y
            r = math.sqrt(r2)
            if r > 1.0:
                if r <= 1.07:
                    grid[j][i] = (SKY, 0.6)
                elif r <= 1.14:
                    grid[j][i] = (SKY, 0.25)
                continue
            z = math.sqrt(max(0.0, 1 - r2))
            c = math.asin(min(1.0, r))
            if r < 1e-9:
                lat, lon = phi0, lam0
            else:
                lat = math.asin(max(-1, min(1, math.cos(c) * math.sin(phi0)
                                            + y * math.sin(c) * math.cos(phi0) / r)))
                lon = lam0 + math.atan2(x * math.sin(c),
                                        r * math.cos(phi0) * math.cos(c)
                                        - y * math.sin(phi0) * math.sin(c))
            dlon = (math.degrees(lon) + 180) % 360 - 180
            dlat = math.degrees(lat)
            lam = max(0.0, min(1.0, x * light[0] + y * light[1] + z * light[2]))
            shade = lam + (bayer[j % 2][i % 2] - 1.5) * 0.08
            level = 0 if shade < 0.30 else 1 if shade < 0.52 else 2 if shade < 0.74 else 3
            land = any(_in_poly(dlon, dlat, p) for p in LAND.values())
            if abs(dlat) > 70:
                ramp = "ice"
            elif land:
                if 14 < dlat < 32 and -17 < dlon < 62:
                    ramp = "desert"
                elif abs(dlat) < 14:
                    ramp = "forest"
                else:
                    ramp = "green"
            else:
                ramp = "ocean"
            colour = RAMPS[ramp][level]
            cloud = (math.sin(lon * 3.0 + math.sin(lat * 4.0) * 1.6)
                     * math.sin(lat * 5.0 + lon * 1.3))
            if cloud > 0.66 and ramp != "ice" and lam > 0.12:
                colour = CREAM if lam > 0.45 else "#9DB3B5"
            grid[j][i] = (colour, 1)
    return _svg_uri(total, total, _runs(grid))


@st.cache_data(show_spinner=False)
def star_tile_uri() -> str:
    rng = np.random.RandomState(11)
    rects, cols = [], [CREAM, SKY, GOLD, CREAM, SKY]
    for _ in range(40):
        x, y = int(rng.randint(0, 60)), int(rng.randint(0, 60))
        rects.append((x, y, 1, cols[int(rng.randint(0, len(cols)))], float(rng.choice([0.25, 0.4, 0.6]))))
    return _svg_uri(60, 60, rects)


# =========================================================
# 2. THEME (CSS)
# =========================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');
:root{
  --navy:#172B36; --ocean:#203E48; --teal:#286C72; --teal2:#3A9AA3; --sky:#79B9C3;
  --sage:#B5D99C; --cream:#E9E5D8; --gold:#E5C47B; --forest:#244B3C; --ink:#0E1A21; --line:#3C7F86;
  --px:'Press Start 2P',ui-monospace,monospace; --vt:'VT323',ui-monospace,Menlo,Consolas,monospace;
}
.stApp{
  background:
    radial-gradient(ellipse at 92% 0%, rgba(40,108,114,.50) 0, transparent 42%),
    radial-gradient(ellipse at 0% 100%, rgba(36,75,60,.60) 0, transparent 40%),
    url("__STARS__"),
    #172B36;
  background-size:auto,auto,360px 360px,auto;
  background-attachment:fixed;
  color:var(--cream); font-family:var(--vt);
}
.stApp::after{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background:repeating-linear-gradient(0deg,rgba(0,0,0,.035) 0 1px,transparent 1px 3px);}
[data-testid="stHeader"]{background:transparent;}
footer,#MainMenu{visibility:hidden;}
.block-container{max-width:1400px;padding:2.6rem 2rem 3rem;}
[data-testid="stAppViewContainer"],[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{color:var(--cream);}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{font-family:var(--vt);font-size:22px;line-height:1.2;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--sky)!important;font-family:var(--vt);font-size:19px!important;}
hr{border-color:#2f5963!important;}
.ff-spr{image-rendering:pixelated;display:inline-block;vertical-align:middle;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#1b3340 0%,#172B36 100%);border-right:3px solid var(--teal);}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{font-size:20px;}
.ff-logo{text-align:center;padding:10px 4px 6px;}
.ff-logo-t{font-family:var(--px);font-size:13px;color:var(--sage);margin-top:10px;line-height:1.8;text-shadow:2px 2px 0 var(--teal);}
.ff-logo-s{font-family:var(--vt);font-size:21px;color:var(--gold);letter-spacing:2px;}
.ff-side-h{font-family:var(--px);font-size:9px;color:var(--sky);margin:16px 0 8px;letter-spacing:1px;}
[data-testid="stSidebar"] [role="radiogroup"]{gap:6px;}
[data-testid="stSidebar"] label[data-baseweb="radio"]{
  background:rgba(32,62,72,.55);border:2px solid #2f5963;border-left:6px solid #2f5963;
  padding:8px 12px;margin:0;width:100%;transition:all .12s;}
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child{display:none;}
[data-testid="stSidebar"] label[data-baseweb="radio"] p{font-family:var(--vt)!important;font-size:23px!important;color:var(--cream)!important;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover{border-color:var(--sky);border-left-color:var(--sky);}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked){
  background:linear-gradient(90deg,rgba(181,217,156,.22),rgba(32,62,72,.55));
  border-color:var(--sage);border-left-color:var(--gold);}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p{color:var(--sage)!important;}
.ff-status{background:rgba(14,26,33,.55);border:2px solid #2f5963;padding:10px 12px;}
.ff-status-row{display:flex;justify-content:space-between;gap:8px;font-size:19px;line-height:1.45;color:var(--cream);}
.ff-status-row span:first-child{color:var(--sky);}
.ff-dot{display:inline-block;width:10px;height:10px;margin-right:6px;background:var(--sage);box-shadow:0 0 0 2px var(--forest);}
.ff-dot.off{background:var(--gold);box-shadow:0 0 0 2px #6b5524;}

/* ---------- hero ---------- */
.ff-hero{position:relative;overflow:hidden;display:flex;flex-wrap:wrap;align-items:center;gap:8px 28px;
  padding:34px 38px;margin:0 0 22px;
  background:radial-gradient(ellipse at 78% 55%,rgba(40,108,114,.55) 0,transparent 55%),
             linear-gradient(135deg,#1a3340 0%,#142630 60%,#11212a 100%);
  border:3px solid var(--sky);box-shadow:inset 0 0 0 3px var(--navy),inset 0 0 0 5px var(--line),8px 8px 0 var(--ink);}
.ff-hero::before{content:"";position:absolute;inset:0;background:url("__STARS__");background-size:300px 300px;opacity:.9;pointer-events:none;}
.ff-hero-text{position:relative;flex:1 1 380px;min-width:260px;z-index:1;}
.ff-kicker{font-family:var(--px);font-size:9px;color:var(--sky);letter-spacing:1px;line-height:2;}
.ff-title{font-family:var(--px);font-size:clamp(24px,4.2vw,46px);color:var(--sage);line-height:1.5;margin:10px 0 4px;text-shadow:4px 4px 0 var(--teal);}
.ff-edition{font-family:var(--px);font-size:clamp(10px,1.5vw,14px);color:var(--gold);letter-spacing:3px;line-height:2;}
.ff-lede{font-size:clamp(21px,2vw,25px);line-height:1.15;max-width:640px;margin:14px 0 16px;color:var(--cream);}
.ff-pills{display:flex;flex-wrap:wrap;gap:8px;}
.ff-pill{font-family:var(--vt);font-size:20px;padding:2px 12px;color:var(--cream);background:rgba(40,108,114,.45);border:2px solid var(--line);}
.ff-pill.gold{color:var(--gold);border-color:#9c8441;background:rgba(229,196,123,.10);}
.ff-hero-art{position:relative;flex:0 1 330px;min-width:240px;text-align:center;z-index:1;}
.ff-earth{width:min(100%,330px);height:auto;image-rendering:pixelated;filter:drop-shadow(0 0 22px rgba(121,185,195,.45));}
.ff-float{position:absolute;}
.ff-strip{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 6px;}

/* ---------- headings ---------- */
.ff-banner{display:flex;align-items:center;gap:18px;padding:16px 20px;margin:0 0 20px;
  background:linear-gradient(90deg,rgba(40,108,114,.55),rgba(32,62,72,.35));
  border:3px solid var(--accent,var(--sky));box-shadow:inset 0 0 0 3px var(--navy),6px 6px 0 var(--ink);}
.ff-banner-t{font-family:var(--px);font-size:clamp(13px,1.8vw,19px);color:var(--accent,var(--sky));line-height:1.7;}
.ff-banner-s{font-size:23px;color:var(--cream);margin-top:2px;line-height:1.1;}
.ff-sec{display:flex;align-items:center;gap:12px;margin:30px 0 14px;}
.ff-sec-t{font-family:var(--px);font-size:12px;color:var(--accent,var(--sky));line-height:1.8;}
.ff-sec-s{font-size:20px;color:#9fc5cb;line-height:1.1;}
.ff-sec::after{content:"";flex:1;height:6px;margin-left:8px;
  background:repeating-linear-gradient(90deg,var(--line) 0 6px,transparent 6px 12px);opacity:.7;}
.ff-sage{--accent:#B5D99C}.ff-sky{--accent:#79B9C3}.ff-gold{--accent:#E5C47B}
.ff-cream{--accent:#E9E5D8}.ff-teal{--accent:#3A9AA3}

/* ---------- cards & panels ---------- */
.ff-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin:6px 0 4px;}
.ff-grid.wide{grid-template-columns:repeat(auto-fit,minmax(215px,1fr));}
.ff-card{position:relative;background:linear-gradient(145deg,#27454f,#1d343c);
  border:2px solid #2f5963;border-left:6px solid var(--accent,var(--sage));
  box-shadow:5px 5px 0 var(--ink);padding:14px 16px 12px;min-height:128px;}
.ff-card-top{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;}
.ff-card-label{font-family:var(--px);font-size:9px;line-height:1.9;color:var(--sky);}
.ff-card-value{font-family:var(--vt);font-size:46px;line-height:1;color:var(--cream);margin-top:6px;}
.ff-card-value small{font-size:24px;color:var(--accent,var(--sage));margin-left:4px;}
.ff-card-note{font-size:19px;color:var(--gold);margin-top:4px;line-height:1.1;}
.ff-module{background:linear-gradient(160deg,#25424c,#1b3039);border:2px solid #2f5963;box-shadow:5px 5px 0 var(--ink);padding:16px;display:flex;flex-direction:column;gap:8px;}
.ff-module-n{font-family:var(--px);font-size:9px;color:var(--accent,var(--sky));}
.ff-module-t{font-family:var(--px);font-size:11px;color:var(--cream);line-height:1.8;}
.ff-module-d{font-size:20px;color:#bcd2d6;line-height:1.1;flex:1;}
.ff-badge{align-self:flex-start;font-family:var(--px);font-size:8px;padding:6px 8px;line-height:1;}
.ff-badge.impl{background:var(--forest);color:var(--sage);border:2px solid #3F7A55;}
.ff-badge.future{background:transparent;color:var(--gold);border:2px dashed #9c8441;}
.ff-panel{background:rgba(32,62,72,.62);border:2px solid #2f5963;box-shadow:5px 5px 0 var(--ink);padding:18px 20px;height:100%;}
.ff-panel-t{font-family:var(--px);font-size:10px;line-height:1.9;color:var(--accent,var(--sage));margin-bottom:10px;}
.ff-list{list-style:none;margin:0;padding:0;}
.ff-list li{display:flex;gap:10px;align-items:flex-start;font-size:21px;line-height:1.1;margin:0 0 9px;color:var(--cream);}
.ff-list li img{margin-top:3px;flex:none;}
.ff-callout{display:flex;gap:12px;align-items:flex-start;margin:12px 0;padding:12px 16px;font-size:21px;line-height:1.15;
  background:rgba(14,26,33,.45);border:2px solid #2f5963;border-left:6px solid var(--sky);color:var(--cream);}
.ff-callout.warn{border-left-color:var(--gold);}
.ff-callout.ok{border-left-color:var(--sage);}
.ff-key{font-family:var(--px);font-size:9px;color:var(--gold);}
.ff-callout b{font-family:var(--px);font-size:9px;font-weight:normal;color:var(--gold);display:block;margin-bottom:6px;line-height:1.6;}
.ff-empty{text-align:center;padding:42px 16px;background:rgba(32,62,72,.5);border:2px dashed var(--line);margin:10px 0;}
.ff-empty-t{font-family:var(--px);font-size:12px;color:var(--sky);margin:14px 0 6px;line-height:1.8;}
.ff-verdict{font-size:25px;line-height:1.15;padding:16px 18px;background:rgba(14,26,33,.45);border:2px solid var(--gold);box-shadow:5px 5px 0 var(--ink);}
.ff-verdict b{color:var(--sage);font-weight:normal;}
.ff-foot{text-align:center;padding:28px 10px 6px;}
.ff-foot-t{font-family:var(--px);font-size:11px;color:var(--sage);line-height:2.2;}
.ff-foot-s{font-size:20px;color:var(--gold);}
.ff-foot-n{font-size:18px;color:#8fb3b9;max-width:900px;margin:8px auto 0;line-height:1.1;}

/* ---------- tables ---------- */
.ff-table-wrap{overflow:auto;border:2px solid #2f5963;background:rgba(14,26,33,.45);margin:6px 0 10px;max-height:460px;}
.ff-table{border-collapse:collapse;width:100%;font-family:var(--vt);font-size:20px;color:var(--cream);}
.ff-table th{position:sticky;top:0;background:#1d4550;color:var(--sky);font-weight:normal;text-align:right;padding:6px 12px;border-bottom:2px solid var(--line);white-space:nowrap;}
.ff-table td{padding:4px 12px;text-align:right;border-bottom:1px solid #264852;white-space:nowrap;}
.ff-table td.t,.ff-table th.t,.ff-table th.ff-rowh{text-align:left;}
.ff-table th.ff-rowh{position:static;background:transparent;color:var(--gold);}
.ff-table tbody tr:nth-child(even){background:rgba(40,108,114,.14);}
.ff-table tbody tr:hover{background:rgba(121,185,195,.16);}

/* ---------- widgets ---------- */
[data-testid="stWidgetLabel"] p{font-family:var(--vt)!important;font-size:21px!important;color:var(--cream)!important;text-transform:uppercase;letter-spacing:.04em;}
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{background:var(--navy)!important;color:var(--sage)!important;border-radius:0!important;font-family:var(--vt)!important;font-size:24px!important;}
[data-testid="stNumberInput"] div[data-baseweb="input"],[data-testid="stTextInput"] div[data-baseweb="input"]{background:var(--navy)!important;border:2px solid var(--line)!important;border-radius:0!important;}
[data-testid="stNumberInput"] button{background:#1d4550!important;color:var(--cream)!important;border-radius:0!important;}
div[data-baseweb="select"] > div{background:var(--navy)!important;border:2px solid var(--line)!important;border-radius:0!important;color:var(--cream)!important;}
div[data-baseweb="select"] *{font-family:var(--vt)!important;font-size:22px!important;color:var(--cream)!important;}
div[data-baseweb="select"] span[data-baseweb="tag"]{background:var(--teal)!important;border-radius:0!important;}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] div[data-baseweb="menu"]{background:var(--navy)!important;}
div[data-baseweb="popover"] li{background:var(--navy)!important;color:var(--cream)!important;font-family:var(--vt)!important;font-size:21px!important;}
div[data-baseweb="popover"] li:hover{background:var(--teal)!important;}
div[data-baseweb="slider"] [role="slider"]{background:var(--gold)!important;border-radius:0!important;box-shadow:3px 3px 0 var(--ink)!important;}
[data-testid="stSliderThumbValue"],[data-testid="stThumbValue"]{color:var(--gold)!important;font-family:var(--vt)!important;font-size:21px!important;}
[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"],[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--sky)!important;font-family:var(--vt)!important;font-size:18px!important;}
[data-testid="stCheckbox"] p,[data-testid="stRadio"] p{font-family:var(--vt)!important;font-size:21px!important;}

.stButton > button,.stDownloadButton > button,[data-testid="stFormSubmitButton"] > button{
  border-radius:0!important;border:2px solid var(--line)!important;min-height:46px;
  box-shadow:4px 4px 0 var(--ink);transition:transform .08s,box-shadow .08s;}
.stButton > button[kind="primary"],.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button,[data-testid="stFormSubmitButton"] > button{background:var(--sage)!important;color:var(--navy)!important;}
.stButton > button[kind="secondary"],.stButton > button[data-testid="stBaseButton-secondary"]{background:rgba(32,62,72,.8)!important;color:var(--cream)!important;}
.stButton > button:hover,.stDownloadButton > button:hover{background:var(--gold)!important;color:var(--navy)!important;border-color:var(--gold)!important;}
.stButton > button:active,.stDownloadButton > button:active{transform:translate(3px,3px);box-shadow:1px 1px 0 var(--ink);}
.stButton > button p,.stDownloadButton > button p,[data-testid="stFormSubmitButton"] > button p{font-family:var(--px)!important;font-size:10px!important;line-height:1.6!important;color:inherit!important;text-transform:uppercase;}

button[data-baseweb="tab"]{background:transparent!important;font-family:var(--px)!important;}
button[data-baseweb="tab"] p{font-family:var(--px)!important;font-size:10px!important;color:var(--sky)!important;line-height:1.8;}
button[data-baseweb="tab"][aria-selected="true"] p{color:var(--gold)!important;}
div[data-baseweb="tab-highlight"]{background:var(--gold)!important;height:4px!important;}
div[data-baseweb="tab-border"]{background:#2f5963!important;}
[data-testid="stExpander"]{border:2px solid #2f5963!important;border-radius:0!important;background:rgba(32,62,72,.4);}
[data-testid="stExpander"] summary p{font-family:var(--px)!important;font-size:10px!important;color:var(--sky)!important;}
[data-testid="stPlotlyChart"]{background:rgba(32,62,72,.50);border:2px solid #2f5963;box-shadow:5px 5px 0 var(--ink);padding:6px 4px 0;margin-bottom:10px;}
[data-testid="stDataFrame"]{border:2px solid #2f5963;}
[data-testid="stAlert"]{border-radius:0!important;}
.stSpinner p{font-family:var(--vt)!important;}

@media (max-width:720px){
  .block-container{padding:2.2rem 1rem 2rem;}
  .ff-hero{padding:22px 18px;}
  .ff-card-value{font-size:38px;}
}
</style>
"""
st.markdown(
    CSS.replace("__STARS__", star_tile_uri()),
    unsafe_allow_html=True,
)

# =========================================================
# 3. SMALL HELPERS (HTML rendering, tables, widths)
# =========================================================
esc = _html.escape

try:
    ST_VER = tuple(int(p) for p in re.findall(r"\d+", st.__version__)[:2])
except Exception:
    ST_VER = (1, 40)


def H(markup: str) -> str:
    """Flatten HTML so Markdown never treats indented lines as a code block."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render(markup: str) -> None:
    st.markdown(H(markup), unsafe_allow_html=True)


def wide(fn, *args, **kwargs):
    """Call a Streamlit element full-width across old and new Streamlit versions."""
    attempts = ({"width": "stretch"}, {"use_container_width": True}) if ST_VER >= (1, 50) \
        else ({"use_container_width": True}, {"width": "stretch"})
    for extra in attempts:
        try:
            return fn(*args, **kwargs, **extra)
        except TypeError:
            continue
        except Exception as err:  # unsupported-argument errors raised as StreamlitAPIException
            if "width" in str(err).lower():
                continue
            raise
    return fn(*args, **kwargs)


_chart_counter = 0
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def show_chart(fig) -> None:
    global _chart_counter
    _chart_counter += 1
    wide(st.plotly_chart, fig, key=f"ff_chart_{_chart_counter}", config=PLOT_CONFIG)


def banner(title: str, subtitle: str, icon: str, accent: str = "sky") -> None:
    render(f"""<div class="ff-banner ff-{accent}">
        <div>{sprite_img(icon, 52)}</div>
        <div><div class="ff-banner-t">{esc(title)}</div><div class="ff-banner-s">{esc(subtitle)}</div></div>
    </div>""")


def section(title: str, subtitle: str = "", icon: str = "spark", accent: str = "sky") -> None:
    sub = f'<div class="ff-sec-s">{esc(subtitle)}</div>' if subtitle else ""
    render(f"""<div class="ff-sec ff-{accent}">{sprite_img(icon, 26)}
        <div><div class="ff-sec-t">{esc(title)}</div>{sub}</div></div>""")


def callout(text: str, kind: str = "info", title: str = "") -> None:
    cls = {"info": "", "warn": " warn", "ok": " ok"}[kind]
    head = f"<b>{esc(title)}</b>" if title else ""
    icon = {"info": "spark", "warn": "flag", "ok": "check"}[kind]
    render(f'<div class="ff-callout{cls}">{sprite_img(icon, 22)}<div>{head}{text}</div></div>')


def render_cards(cards: list, wide_grid: bool = False) -> None:
    items = []
    for c in cards:
        unit = f"<small>{esc(c['unit'])}</small>" if c.get("unit") else ""
        items.append(f"""<div class="ff-card ff-{c.get('accent', 'sage')}">
            <div class="ff-card-top"><span class="ff-card-label">{esc(c['label'])}</span>{sprite_img(c.get('icon', 'leaf'), 30)}</div>
            <div class="ff-card-value">{esc(str(c['value']))}{unit}</div>
            <div class="ff-card-note">{esc(c.get('note', ''))}</div></div>""")
    render(f'<div class="ff-grid{" wide" if wide_grid else ""}">{"".join(items)}</div>')


def _fmt_cell(v, decimals: int):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—", "t"
    if isinstance(v, (bool, np.bool_)):
        return esc(str(v)), "t"
    if isinstance(v, (int, np.integer)):
        return str(int(v)), ""
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{decimals}f}", ""
    return esc(str(v)), "t"


def html_table(df: pd.DataFrame, index: bool = False, decimals: int = 2, max_height: int = 0) -> str:
    head = ("<th></th>" if index else "") + "".join(f"<th>{esc(str(c))}</th>" for c in df.columns)
    rows = []
    for idx, row in df.astype(object).iterrows():
        cells = f'<th class="ff-rowh">{esc(str(idx))}</th>' if index else ""
        for v in row:
            text, cls = _fmt_cell(v, decimals)
            cells += f'<td class="{cls}">{text}</td>'
        rows.append(f"<tr>{cells}</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    return (f'<div class="ff-table-wrap"{style}><table class="ff-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def show_table(df: pd.DataFrame, **kw) -> None:
    render(html_table(df, **kw))


def missing_file_panel(filename: str) -> None:
    render(f"""<div class="ff-empty">{sprite_img('cloud', 64)}
        <div class="ff-empty-t">FILE NOT FOUND</div>
        <div style="font-size:22px">Place <b style="color:#E5C47B">{esc(filename)}</b> in the same folder as app.py and reload.</div></div>""")


def find_column(df: pd.DataFrame, *phrases: str):
    """First column whose name contains ALL phrases (case-insensitive); exact match preferred."""
    if df is None:
        return None
    wanted = [p.lower() for p in phrases]
    if len(wanted) == 1:
        for c in df.columns:
            if str(c).lower().strip() == wanted[0]:
                return c
    for c in df.columns:
        name = str(c).lower()
        if all(p in name for p in wanted):
            return c
    return None


def fmt_int(n) -> str:
    return f"{int(n):,}"


# =========================================================
# 4. PLOTLY STYLE
# =========================================================
def style_fig(fig, height: int = 380, legend: bool = False, **layout):
    axis = dict(gridcolor="rgba(121,185,195,.14)", zerolinecolor="rgba(121,185,195,.28)",
                linecolor=LINE, tickfont=dict(family=FONT, size=16, color=CREAM),
                title_font=dict(family=FONT, size=18, color=SKY))
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(14,26,33,.38)",
        font=dict(family=FONT, size=16, color=CREAM),
        margin=dict(l=56, r=24, t=26, b=52),
        colorway=[SKY, SAGE, GOLD, TEAL2, CREAM, "#5E9B6B"],
        showlegend=legend,
        legend=dict(font=dict(family=FONT, size=16, color=CREAM), bgcolor="rgba(14,26,33,.5)",
                    bordercolor=LINE, borderwidth=1, orientation="h", y=1.1, x=0),
        hoverlabel=dict(bgcolor=NAVY, bordercolor=SKY, font=dict(family=FONT, size=17, color=CREAM)),
        xaxis=axis, yaxis=axis, **layout,
    )
    return fig


def add_trend(fig, x, y, name: str = "Linear trend"):
    """Least-squares line (numpy). Returns (slope, r) or None."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return None
    slope, intercept = np.polyfit(x[ok], y[ok], 1)
    xs = np.array([x[ok].min(), x[ok].max()])
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name=name,
                             line=dict(color=GOLD, width=3, dash="dash"), hoverinfo="skip"))
    return float(slope), float(np.corrcoef(x[ok], y[ok])[0, 1])


def histogram_fig(values, nbins: int, colour: str, x_title: str, mean_label: str = "mean"):
    values = pd.Series(values).dropna().astype(float)
    fig = go.Figure(go.Histogram(
        x=values, nbinsx=nbins, marker=dict(color=colour, line=dict(color=NAVY, width=1)),
        opacity=0.92, hovertemplate="%{x}<br>%{y} vehicles<extra></extra>"))
    fig.add_vline(x=float(values.mean()), line_dash="dash", line_color=GOLD, line_width=2,
                  annotation_text=f"{mean_label} {values.mean():.1f}", annotation_font_color=GOLD,
                  annotation_font_family=FONT, annotation_font_size=17, annotation_position="top right")
    style_fig(fig, 360, bargap=0.04)
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Number of vehicles")
    return fig


# =========================================================
# 5. LOAD MODEL AND DATA  (existing artifacts; nothing retrained)
# =========================================================
@st.cache_resource(show_spinner=False)
def load_model():
    artifact = joblib.load(BASE_DIR / MODEL_FILE)
    if isinstance(artifact, dict):
        return artifact["model"], list(artifact["features"])
    raise ValueError("Unexpected artifact format: expected a dict with 'model' and 'features'.")


@st.cache_data(show_spinner=False)
def load_csv(filename: str):
    path = BASE_DIR / filename
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


model, features, model_error = None, [], ""
try:
    model, features = load_model()
except Exception as err:
    model_error = str(err)

mpg_data = load_csv("cleaned_mpg.csv")
co2_data = load_csv("cleaned_co2.csv")
raw_mpg = load_csv("auto-mpg.csv")
raw_co2 = load_csv("CO2 Emissions Canada.csv")

if mpg_data is not None:
    for _c in mpg_data.columns:
        if _c != "car name":
            mpg_data[_c] = pd.to_numeric(mpg_data[_c], errors="coerce")
    if "origin" in mpg_data.columns:
        mpg_data["origin label"] = mpg_data["origin"].map(ORIGIN_NAMES)

NUMERIC_MPG = [c for c in ["mpg", "cylinders", "displacement", "horsepower", "weight",
                           "acceleration", "model year", "origin"]
               if mpg_data is not None and c in mpg_data.columns]

# =========================================================
# 6. SESSION STATE
# =========================================================
ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("single_result", None)
ss.setdefault("compare_result", None)

# =========================================================
# 7. PREDICTION LOGIC
# =========================================================
DEFAULT_VEHICLE = {"cyl": 4, "disp": 140.0, "hp": 90.0, "wt": 2500.0, "acc": 15.0,
                   "year": 80, "origin": "USA"}
PRESETS = {
    "Compact hatchback": {"cyl": 4, "disp": 100.0, "hp": 70.0, "wt": 2000.0, "acc": 16.0, "year": 80, "origin": "Japan"},
    "Mid-size sedan": {"cyl": 6, "disp": 230.0, "hp": 105.0, "wt": 3200.0, "acc": 16.0, "year": 76, "origin": "USA"},
    "Full-size V8": {"cyl": 8, "disp": 350.0, "hp": 165.0, "wt": 4200.0, "acc": 12.5, "year": 72, "origin": "USA"},
    "European diesel": {"cyl": 4, "disp": 90.0, "hp": 48.0, "wt": 2100.0, "acc": 21.0, "year": 80, "origin": "Europe"},
}
CUSTOM = "Custom values"
DEFAULT_PRESET = {"cmp_a": "Compact hatchback", "cmp_b": "Full-size V8"}


def init_vehicle(prefix: str, preset: str = "") -> None:
    start = PRESETS.get(preset, DEFAULT_VEHICLE)
    for suffix, value in start.items():
        ss.setdefault(f"{prefix}_{suffix}", value)
    ss.setdefault(f"{prefix}_preset", preset if preset in PRESETS else CUSTOM)


def apply_preset(prefix: str) -> None:
    name = ss.get(f"{prefix}_preset", CUSTOM)
    if name in PRESETS:
        for suffix, value in PRESETS[name].items():
            ss[f"{prefix}_{suffix}"] = value


def read_vehicle(prefix: str) -> dict:
    origin_label = ss.get(f"{prefix}_origin", "USA")
    return {
        "cylinders": int(ss.get(f"{prefix}_cyl", 4)),
        "displacement": float(ss.get(f"{prefix}_disp", 140.0)),
        "horsepower": float(ss.get(f"{prefix}_hp", 90.0)),
        "weight": float(ss.get(f"{prefix}_wt", 2500.0)),
        "acceleration": float(ss.get(f"{prefix}_acc", 15.0)),
        "model year": int(ss.get(f"{prefix}_year", 80)),
        "origin": ORIGIN_CODES.get(origin_label, 1),
        "origin_label": origin_label,
    }


def vehicle_inputs(prefix: str, two_columns: bool = True) -> dict:
    """Render the seven model inputs and return their current values."""
    init_vehicle(prefix, DEFAULT_PRESET.get(prefix, ""))
    st.selectbox("Load a preset", [CUSTOM] + list(PRESETS), key=f"{prefix}_preset",
                 on_change=apply_preset, args=(prefix,),
                 help="Fills the inputs below with a typical configuration. You can edit any value afterwards.")
    left, right = st.columns(2) if two_columns else (st.container(), st.container())
    with left:
        st.selectbox("Engine cylinders", [3, 4, 5, 6, 8], key=f"{prefix}_cyl")
        st.number_input("Displacement (cu in)", min_value=50.0, max_value=500.0, step=5.0,
                        key=f"{prefix}_disp", help="Engine displacement in cubic inches (Auto MPG units).")
        st.number_input("Horsepower (hp)", min_value=30.0, max_value=300.0, step=5.0, key=f"{prefix}_hp")
        st.number_input("Vehicle weight (lbs)", min_value=1000.0, max_value=6000.0, step=50.0, key=f"{prefix}_wt")
    with right:
        st.number_input("Acceleration (0-60 mph, s)", min_value=5.0, max_value=30.0, step=0.5,
                        key=f"{prefix}_acc", help="Seconds to accelerate from 0 to 60 mph.")
        st.slider("Model year (19xx)", 70, 82, key=f"{prefix}_year",
                  help="The Auto MPG data covers model years 1970-1982 only.")
        st.selectbox("Vehicle origin", list(ORIGIN_CODES), key=f"{prefix}_origin")
    return read_vehicle(prefix)


def predict_mpg(values: dict) -> float:
    """Predict with the saved model, using the feature order stored in the artifact."""
    if model is None:
        raise RuntimeError("The model is not loaded: " + (model_error or "unknown error"))
    missing = [f for f in features if f not in values]
    if missing:
        raise KeyError(f"Model expects features this dashboard does not supply: {missing}")
    frame = pd.DataFrame([{f: values[f] for f in features}])[features]
    result = float(model.predict(frame)[0])
    if not math.isfinite(result):
        raise ValueError("The model returned a non-finite value.")
    return result


def to_kml(mpg: float) -> float:
    return mpg * KM_PER_L_PER_MPG


def to_l100(mpg: float) -> float:
    return L100_NUMERATOR / mpg if mpg > 0 else float("nan")


def log_prediction(values: dict, mpg: float, source: str) -> None:
    ss.history.append({
        "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Source": source,
        "Cylinders": values["cylinders"],
        "Displacement": values["displacement"],
        "Horsepower": values["horsepower"],
        "Weight": values["weight"],
        "Acceleration": values["acceleration"],
        "Model Year": 1900 + values["model year"],
        "Origin": values["origin_label"],
        "Predicted MPG": round(mpg, 2),
        "Predicted km/L": round(to_kml(mpg), 2),
        "L/100 km": round(to_l100(mpg), 2),
    })


def range_warnings(values: dict) -> list:
    if mpg_data is None:
        return []
    out = []
    for col in ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model year"]:
        if col in mpg_data.columns:
            lo, hi = float(mpg_data[col].min()), float(mpg_data[col].max())
            if not lo <= float(values[col]) <= hi:
                out.append(f"{LABELS[col]} = {values[col]:g} is outside the training range ({lo:g} to {hi:g}).")
    return out


def efficiency_band(mpg: float):
    if mpg < 16:
        return "LOW", "gold", "Below most vehicles in the historical dataset."
    if mpg < 24:
        return "AVERAGE", "sky", "Close to the typical vehicle in the historical dataset."
    if mpg < 32:
        return "GOOD", "sage", "Above most vehicles in the historical dataset."
    return "VERY HIGH", "sage", "Among the most efficient vehicles in the historical dataset."


def gauge_fig(mpg: float):
    mean = float(mpg_data["mpg"].mean()) if mpg_data is not None else 23.5
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=mpg,
        number=dict(suffix=" MPG", valueformat=".1f", font=dict(family=FONT, size=46, color=CREAM)),
        gauge=dict(
            axis=dict(range=[0, 50], tickcolor=SKY, tickfont=dict(family=FONT, size=16, color=CREAM)),
            bar=dict(color=SAGE, thickness=0.30), bgcolor="rgba(0,0,0,0)", borderwidth=2, bordercolor=LINE,
            steps=[dict(range=[0, 16], color="rgba(229,196,123,.35)"),
                   dict(range=[16, 24], color="rgba(121,185,195,.25)"),
                   dict(range=[24, 32], color="rgba(121,185,195,.40)"),
                   dict(range=[32, 50], color="rgba(181,217,156,.35)")],
            threshold=dict(line=dict(color=CREAM, width=4), thickness=0.85, value=mean)),
    ))
    fig.update_layout(height=300, margin=dict(l=30, r=30, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=CREAM))
    return fig


# =========================================================
# 8. SIDEBAR
# =========================================================
PAGES = ["Command Centre", "Fuel Predictor", "Data Laboratory", "Emissions Monitor", "Prediction Logs"]


def sidebar() -> str:
    with st.sidebar:
        render(f"""<div class="ff-logo"><img class="ff-spr" src="{earth_uri(32)}" width="120" height="120" alt=""/>
            <div class="ff-logo-t">FLEETFUEL.EXE</div><div class="ff-logo-s">EARTHBOUND EDITION</div></div>""")
        render('<div class="ff-side-h">&#9654; NAVIGATION</div>')
        choice = st.radio("Navigation", PAGES, label_visibility="collapsed", key="nav_page")

        def dot(ok: bool) -> str:
            return f'<span class="ff-dot{"" if ok else " off"}"></span>'

        files = [(MODEL_FILE, model is not None), ("cleaned_mpg.csv", mpg_data is not None),
                 ("cleaned_co2.csv", co2_data is not None)]
        file_rows = "".join(
            f'<div class="ff-status-row"><span>{esc(n)}</span><span>{dot(ok)}{"OK" if ok else "MISSING"}</span></div>'
            for n, ok in files)
        render(f"""<div class="ff-side-h">&#9654; SYSTEM STATUS</div><div class="ff-status">
            <div class="ff-status-row"><span>Model</span><span>{dot(model is not None)}{"ONLINE" if model is not None else "OFFLINE"}</span></div>
            <div class="ff-status-row"><span>Algorithm</span><span>Random Forest</span></div>
            <div class="ff-status-row"><span>Task</span><span>Regression</span></div>
            <div class="ff-status-row"><span>Target</span><span>MPG (US)</span></div>
            <div class="ff-status-row"><span>Data</span><span>Historical</span></div>
            <div class="ff-status-row"><span>Mode</span><span>Offline</span></div>
            <div class="ff-status-row"><span>Session logs</span><span>{len(ss.history)}</span></div></div>
            <div class="ff-side-h">&#9654; FILES</div><div class="ff-status">{file_rows}</div>
            <div style="text-align:center;margin-top:18px">{sprite_img('tree', 34)} {sprite_img('leaf', 30)} {sprite_img('tree', 34)}
            <div style="font-size:18px;color:#8fb3b9;margin-top:6px">Academic ML prototype · 2026</div></div>""")
    return choice


# =========================================================
# 9. PAGE: COMMAND CENTRE
# =========================================================
def page_command_centre() -> None:
    n_mpg = len(mpg_data) if mpg_data is not None else None
    n_co2 = len(co2_data) if co2_data is not None else None
    pills = ['<span class="ff-pill">Random Forest regression</span>']
    if n_mpg:
        pills.append(f'<span class="ff-pill">{fmt_int(n_mpg)} Auto MPG records</span>')
    if n_co2:
        pills.append(f'<span class="ff-pill">{fmt_int(n_co2)} CO2 records</span>')
    pills.append('<span class="ff-pill gold">Historical data only</span>')

    render(f"""<div class="ff-hero">
        <div class="ff-hero-text">
            <div class="ff-kicker">&#9670; STATISTICAL MACHINE LEARNING PROJECT &middot; ACADEMIC PROTOTYPE</div>
            <div class="ff-title">FLEETFUEL AI</div>
            <div class="ff-edition">EARTHBOUND EDITION</div>
            <div class="ff-lede">A machine-learning prototype that estimates vehicle fuel economy and explores
                historical CO2 emissions data &mdash; a first step toward more fuel-efficient, lower-carbon state
                transport fleets.</div>
            <div class="ff-pills">{"".join(pills)}</div>
        </div>
        <div class="ff-hero-art">
            <img class="ff-earth" src="{earth_uri(48)}" alt="Pixel-art planet Earth"/>
            <span class="ff-float" style="left:0;top:6%">{sprite_img('cloud', 56)}</span>
            <span class="ff-float" style="right:2%;top:2%">{sprite_img('leaf', 40)}</span>
            <span class="ff-float" style="left:2%;bottom:4%">{sprite_img('bus', 64)}</span>
            <span class="ff-float" style="right:6%;bottom:8%">{sprite_img('tree', 40)}</span>
        </div></div>""")

    callout("<b>SCOPE OF THIS PROTOTYPE</b>Everything here runs on historical datasets. There is no live GPS, "
            "real-time telematics, vehicle-sensor feed or route optimisation &mdash; those are proposed future work.",
            "warn")

    # ---------- dataset statistics ----------
    section("SYSTEM OVERVIEW", "Key dataset statistics", "chart", "sky")
    render_cards([
        dict(label="AUTO MPG RECORDS", value=fmt_int(n_mpg) if n_mpg else "N/A",
             note="Vehicle specifications + MPG", icon="pump", accent="sage"),
        dict(label="CO2 RECORDS", value=fmt_int(n_co2) if n_co2 else "N/A",
             note="Canadian vehicles, de-duplicated", icon="cloud", accent="sky"),
        dict(label="MODEL INPUTS", value=str(len(features) or 7),
             note="Features per prediction", icon="leaf", accent="gold"),
        dict(label="SESSION PREDICTIONS", value=str(len(ss.history)),
             note="Made in this browser session", icon="log", accent="cream"),
    ])

    # ---------- model performance ----------
    section("MODEL PERFORMANCE", "Random Forest regressor — previously obtained evaluation results", "spark", "gold")
    left, right = st.columns([1.05, 1])
    with left:
        render_cards([
            dict(label="R-SQUARED", value=f"{METRICS['r2']:.3f}", note="Hold-out test set", icon="check", accent="sage"),
            dict(label="MAE", value=f"{METRICS['mae']:.2f}", unit="MPG", note="Mean absolute error", icon="check", accent="sky"),
            dict(label="RMSE", value=f"{METRICS['rmse']:.2f}", unit="MPG", note="Root mean squared error", icon="check", accent="gold"),
            dict(label="5-FOLD CV MAE", value=f"{METRICS['cv_mae']:.2f}", unit="MPG",
                 note=f"± {METRICS['cv_sd']:.2f} across folds", icon="check", accent="cream"),
        ])
    with right:
        names = ["Dummy baseline", "RF cross-val.", "RF test set"]
        vals = [METRICS["baseline_mae"], METRICS["cv_mae"], METRICS["mae"]]
        fig = go.Figure(go.Bar(
            x=vals, y=names, orientation="h", marker=dict(color=[GOLD, SKY, SAGE], line=dict(color=NAVY, width=2)),
            text=[f"{v:.2f}" for v in vals], textposition="outside",
            textfont=dict(family=FONT, size=19, color=CREAM), hovertemplate="%{y}: %{x:.2f} MPG<extra></extra>"))
        style_fig(fig, 250)
        fig.update_xaxes(title_text="Mean absolute error (MPG) — lower is better", range=[0, 7.4])
        fig.update_yaxes(showgrid=False)
        show_chart(fig)
    cut = (1 - METRICS["cv_mae"] / METRICS["baseline_mae"]) * 100
    st.caption(f"Cross-validated MAE is about {cut:.0f}% lower than the dummy baseline. These figures were obtained "
               "during model development and are not recalculated when the dashboard starts.")

    # ---------- modules ----------
    section("PLATFORM MODULES", "Five working modules in this prototype", "leaf", "sage")
    modules = [
        ("01", "FUEL PREDICTOR", "Estimate MPG and km/L from seven vehicle features and compare two configurations.", "pump", "sage"),
        ("02", "DATA LABORATORY", "Explore the Auto MPG data: distributions, relationships and correlations.", "chart", "sky"),
        ("03", "EMISSIONS MONITOR", "Analyse historical CO2 emissions by vehicle class, engine size and fuel type.", "cloud", "gold"),
        ("04", "PREDICTION LOGS", "Review, export and clear the predictions made during this session.", "log", "cream"),
        ("05", "COMMAND CENTRE", "Project overview, dataset statistics and model performance at a glance.", "bus", "teal"),
    ]
    cards = "".join(f"""<div class="ff-module ff-{acc}"><div style="display:flex;justify-content:space-between;align-items:center">
        <span class="ff-module-n">MODULE {num}</span>{sprite_img(icon, 34)}</div>
        <div class="ff-module-t">{title}</div><div class="ff-module-d">{desc}</div>
        <span class="ff-badge impl">IMPLEMENTED</span></div>""" for num, title, desc, icon, acc in modules)
    render(f'<div class="ff-grid wide">{cards}</div>')

    # ---------- snapshots ----------
    section("HISTORICAL SNAPSHOT", "What the two datasets show at a glance", "wave", "teal")
    a, b = st.columns(2)
    with a:
        if mpg_data is not None and {"model year", "mpg"} <= set(mpg_data.columns):
            yr = mpg_data.groupby("model year")["mpg"].mean().reset_index()
            fig = go.Figure(go.Scatter(
                x=1900 + yr["model year"], y=yr["mpg"], mode="lines+markers",
                line=dict(color=SAGE, width=3), marker=dict(size=9, color=GOLD, line=dict(color=NAVY, width=2)),
                hovertemplate="%{x}: %{y:.1f} MPG<extra></extra>"))
            style_fig(fig, 320)
            fig.update_xaxes(title_text="Model year", dtick=2)
            fig.update_yaxes(title_text="Average MPG")
            st.markdown("**Average MPG by model year (Auto MPG)**")
            show_chart(fig)
        else:
            missing_file_panel("cleaned_mpg.csv")
    with b:
        c_co2, c_fuel = (find_column(co2_data, "co2 emissions"), find_column(co2_data, "fuel type"))
        if c_co2 and c_fuel:
            g = co2_data.groupby(c_fuel)[c_co2].mean().sort_values()
            fig = go.Figure(go.Bar(
                x=g.values, y=[FUEL_NAMES.get(k, str(k)) for k in g.index], orientation="h",
                marker=dict(color=g.values, colorscale=[[0, TEAL2], [1, GOLD]], line=dict(color=NAVY, width=2)),
                text=[f"{v:.0f}" for v in g.values], textposition="outside",
                textfont=dict(family=FONT, size=18, color=CREAM), hovertemplate="%{y}: %{x:.0f} g/km<extra></extra>"))
            style_fig(fig, 320)
            fig.update_xaxes(title_text="Average CO2 emissions (g/km)", range=[0, float(g.max()) * 1.18])
            fig.update_yaxes(showgrid=False)
            st.markdown("**Average CO2 by fuel type (Canada dataset)**")
            show_chart(fig)
        else:
            missing_file_panel("cleaned_co2.csv")

    # ---------- implemented vs future ----------
    section("IMPLEMENTED VS PROPOSED", "What this project does today — and what it does not", "flag", "gold")
    done = ["Random Forest MPG regression on 398 historical records (saved model, 7 inputs)",
            "Interactive MPG / km/L estimates and two-vehicle comparison",
            "Exploratory analysis of the Auto MPG dataset",
            "Historical emissions analysis of the CO2 Emissions Canada dataset",
            "Session prediction log with CSV export"]
    future = ["Live telematics and GPS data ingestion",
              "Real-time fuel monitoring from vehicle sensors",
              "Route optimisation for state transport fleets",
              "Measured fleet-level carbon-savings reporting",
              "Validation on modern, real state-fleet vehicles"]
    li = lambda items, icon: "".join(f"<li>{sprite_img(icon, 18)}<span>{esc(t)}</span></li>" for t in items)
    x, y = st.columns(2)
    with x:
        render(f"""<div class="ff-panel ff-sage"><div class="ff-panel-t">IMPLEMENTED IN THIS PROTOTYPE</div>
            <ul class="ff-list">{li(done, 'check')}</ul><span class="ff-badge impl">WORKING</span></div>""")
    with y:
        render(f"""<div class="ff-panel ff-gold"><div class="ff-panel-t">PROPOSED FUTURE WORK &mdash; NOT IMPLEMENTED</div>
            <ul class="ff-list">{li(future, 'flag')}</ul><span class="ff-badge future">ROADMAP ONLY</span></div>""")


# =========================================================
# 10. PAGE: FUEL PREDICTOR
# =========================================================
def render_single_result(res: dict) -> None:
    mpg, v = res["mpg"], res["values"]
    band, accent, blurb = efficiency_band(mpg)
    section("PREDICTION OUTPUT", "Model estimate for the configuration above", "spark", "gold")
    render_cards([
        dict(label="FUEL ECONOMY", value=f"{mpg:.2f}", unit="MPG", note="US miles per gallon", icon="pump", accent="sage"),
        dict(label="METRIC EQUIVALENT", value=f"{to_kml(mpg):.2f}", unit="km/L", note="Kilometres per litre", icon="wave", accent="sky"),
        dict(label="FUEL PER 100 KM", value=f"{to_l100(mpg):.1f}", unit="L", note="Litres per 100 km", icon="cloud", accent="gold"),
        dict(label="EFFICIENCY BAND", value=band, note="Relative to historical data", icon="check", accent=accent),
    ])
    g, info = st.columns([1.2, 1])
    with g:
        show_chart(gauge_fig(mpg))
    with info:
        pct = None
        if mpg_data is not None and "mpg" in mpg_data.columns:
            pct = float((mpg_data["mpg"] < mpg).mean() * 100)
            mean = float(mpg_data["mpg"].mean())
        body = f"<b>HOW TO READ THIS</b>{esc(blurb)}"
        if pct is not None:
            body += (f"<br><br>Higher than <span style='color:#B5D99C'>{pct:.0f}%</span> of the "
                     f"{fmt_int(len(mpg_data))} vehicles in the Auto MPG dataset "
                     f"(dataset mean {mean:.1f} MPG, marked by the cream needle).")
        callout(body, "info")
        for msg in range_warnings(v):
            callout(esc(msg) + " Random Forests cannot extrapolate, so treat this estimate with extra caution.",
                    "warn", "OUTSIDE TRAINING RANGE")
    with st.expander("VIEW INPUT PARAMETERS USED"):
        show_table(pd.DataFrame([{
            "Cylinders": v["cylinders"], "Displacement": v["displacement"], "Horsepower": v["horsepower"],
            "Weight": v["weight"], "Acceleration": v["acceleration"], "Model year": 1900 + v["model year"],
            "Origin": v["origin_label"]}]), decimals=1)
    st.caption("Predicted values are model estimates learned from 1970-1982 vehicle records — not measured "
               "real-world fuel consumption, and not a rating for modern vehicles.")


def tab_single() -> None:
    section("VEHICLE SPECIFICATION", "Enter the seven model inputs", "pump", "sage")
    values = vehicle_inputs("main", two_columns=True)
    if wide(st.button, "Generate prediction", key="main_go", type="primary"):
        try:
            mpg = predict_mpg(values)
            log_prediction(values, mpg, "Single")
            ss.single_result = {"mpg": mpg, "values": values}
        except Exception as err:
            st.error("Prediction failed.")
            st.code(str(err))
    if ss.single_result is not None:
        render_single_result(ss.single_result)
    else:
        callout("Set the inputs above and press <span class='ff-key'>GENERATE PREDICTION</span>. "
                "Each prediction is also saved to the Prediction Logs page for this session.", "info")


def tab_compare() -> None:
    section("VEHICLE COMPARISON", "Compare two configurations side by side", "bus", "sky")
    a, b = st.columns(2)
    with a:
        render('<div class="ff-panel-t ff-sage">&#9654; VEHICLE A</div>')
        va = vehicle_inputs("cmp_a", two_columns=False)
    with b:
        render('<div class="ff-panel-t ff-gold">&#9654; VEHICLE B</div>')
        vb = vehicle_inputs("cmp_b", two_columns=False)
    if wide(st.button, "Compare vehicles", key="cmp_go", type="primary"):
        try:
            ma, mb = predict_mpg(va), predict_mpg(vb)
            log_prediction(va, ma, "Comparison A")
            log_prediction(vb, mb, "Comparison B")
            ss.compare_result = {"a": va, "b": vb, "ma": ma, "mb": mb}
        except Exception as err:
            st.error("Comparison failed.")
            st.code(str(err))
    res = ss.compare_result
    if res is None:
        callout("Configure both vehicles and press <span class='ff-key'>COMPARE VEHICLES</span>.", "info")
        return
    ma, mb = res["ma"], res["mb"]
    diff = mb - ma
    pct = diff / ma * 100 if ma else float("nan")
    section("COMPARISON RESULT", "Model estimates, not measured savings", "spark", "gold")
    render_cards([
        dict(label="VEHICLE A", value=f"{ma:.2f}", unit="MPG", note=f"{to_kml(ma):.2f} km/L · {to_l100(ma):.1f} L/100 km", icon="pump", accent="sage"),
        dict(label="VEHICLE B", value=f"{mb:.2f}", unit="MPG", note=f"{to_kml(mb):.2f} km/L · {to_l100(mb):.1f} L/100 km", icon="pump", accent="gold"),
        dict(label="DIFFERENCE (B - A)", value=f"{diff:+.2f}", unit="MPG", note=f"{pct:+.1f}% vs Vehicle A", icon="chart", accent="sky"),
    ], wide_grid=True)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        fig = go.Figure(go.Bar(
            x=["Vehicle A", "Vehicle B"], y=[ma, mb], marker=dict(color=[SAGE, GOLD], line=dict(color=NAVY, width=2)),
            text=[f"{ma:.1f}", f"{mb:.1f}"], textposition="outside", textfont=dict(family=FONT, size=22, color=CREAM),
            hovertemplate="%{x}: %{y:.2f} MPG<extra></extra>"))
        style_fig(fig, 340)
        fig.update_yaxes(title_text="Predicted MPG", range=[0, max(ma, mb) * 1.25])
        fig.update_xaxes(showgrid=False)
        show_chart(fig)
    with c2:
        rows = []
        for key, label in [("cylinders", "Cylinders"), ("displacement", "Displacement (cu in)"),
                           ("horsepower", "Horsepower"), ("weight", "Weight (lbs)"),
                           ("acceleration", "Acceleration (s)"), ("model year", "Model year")]:
            x, y = res["a"][key], res["b"][key]
            if key == "model year":
                x, y = 1900 + x, 1900 + y
            rows.append({"Specification": label, "Vehicle A": x, "Vehicle B": y,
                         "Change": ("—" if x == y else f"{y - x:+g}")})
        rows.append({"Specification": "Origin", "Vehicle A": res["a"]["origin_label"],
                     "Vehicle B": res["b"]["origin_label"],
                     "Change": "—" if res["a"]["origin"] == res["b"]["origin"] else "changed"})
        show_table(pd.DataFrame(rows), decimals=1)
    better, worse = ("B", "A") if diff > 0 else ("A", "B")
    if abs(diff) < 0.05:
        text = "The model estimates <b>virtually identical</b> fuel economy for both configurations."
    else:
        lb, lw = (to_l100(mb), to_l100(ma)) if diff > 0 else (to_l100(ma), to_l100(mb))
        text = (f"Vehicle <b>{better}</b> is estimated to achieve <b>{abs(diff):.2f} MPG</b> more than Vehicle {worse}, "
                f"about <b>{lw - lb:.1f} L less fuel per 100 km</b> ({lb:.1f} vs {lw:.1f} L/100 km).")
    render(f'<div class="ff-verdict">{text}</div>')
    st.caption("Comparison of model estimates for historical-style vehicles — not measured fuel savings.")


def tab_insight() -> None:
    section("WHAT DRIVES THE ESTIMATE", "Feature importance from the saved Random Forest", "tree", "sage")
    if model is None or not hasattr(model, "feature_importances_"):
        callout("Feature importances are not available for the loaded model.", "warn")
    else:
        imp = pd.Series(model.feature_importances_, index=features).sort_values()
        fig = go.Figure(go.Bar(
            x=imp.values, y=[LABELS.get(i, i) for i in imp.index], orientation="h",
            marker=dict(color=imp.values, colorscale=[[0, TEAL2], [1, SAGE]], line=dict(color=NAVY, width=2)),
            text=[f"{v * 100:.1f}%" for v in imp.values], textposition="outside",
            textfont=dict(family=FONT, size=18, color=CREAM), hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        style_fig(fig, 350)
        fig.update_xaxes(title_text="Relative importance (impurity-based)", range=[0, float(imp.max()) * 1.2])
        fig.update_yaxes(showgrid=False)
        show_chart(fig)
        st.caption("Importance shows how much the trained forest relied on each input — a statement about the "
                   "model, not proof of cause and effect.")

    section("WHAT-IF EXPLORER", "Vary one input and watch the estimate respond (other inputs from the Single Prediction tab)",
            "chart", "gold")
    if model is None or mpg_data is None:
        callout("Needs both the model and cleaned_mpg.csv.", "warn")
        return
    options = [c for c in ["weight", "horsepower", "displacement", "acceleration"] if c in mpg_data.columns]
    var = st.selectbox("Input to vary", options, format_func=lambda c: LABELS[c], key="whatif_var")
    base = read_vehicle("main")
    lo, hi = float(mpg_data[var].min()), float(mpg_data[var].max())
    grid = np.linspace(lo, hi, 40)
    try:
        frame = pd.DataFrame([{**{f: base[f] for f in features}, var: g} for g in grid])[features]
        preds = model.predict(frame)
        fig = go.Figure(go.Scatter(x=grid, y=preds, mode="lines+markers", line=dict(color=SKY, width=3),
                                   marker=dict(size=6, color=GOLD), hovertemplate="%{x:.0f}: %{y:.1f} MPG<extra></extra>"))
        cur = float(base[var])
        if lo <= cur <= hi:
            fig.add_vline(x=cur, line_dash="dash", line_color=SAGE, annotation_text="current input",
                          annotation_font_color=SAGE, annotation_font_family=FONT, annotation_font_size=17)
        style_fig(fig, 340)
        fig.update_xaxes(title_text=LABELS[var])
        fig.update_yaxes(title_text="Predicted MPG")
        show_chart(fig)
        st.caption("Sensitivity of the model's estimate, holding all other inputs fixed. Random Forest curves are "
                   "step-like because the model is built from decision trees.")
    except Exception as err:
        st.error("Could not compute the what-if curve.")
        st.code(str(err))


def page_predictor() -> None:
    banner("FUEL PREDICTION MODULE", "Estimate vehicle fuel economy with the saved Random Forest model", "pump", "sage")
    if model is None:
        render(f"""<div class="ff-empty">{sprite_img('cloud', 64)}<div class="ff-empty-t">MODEL NOT LOADED</div>
            <div style="font-size:22px">Make sure <b style="color:#E5C47B">{MODEL_FILE}</b> is beside app.py.</div></div>""")
        st.code(model_error or "Unknown error")
        return
    callout("Predictions are <span class='ff-key'>model estimates</span> learned from historical "
            "1970-1982 vehicle records (Auto MPG). They are not measured fuel consumption.", "info")
    t1, t2, t3 = st.tabs(["Single Prediction", "Compare Vehicles", "Model Insight"])
    with t1:
        tab_single()
    with t2:
        tab_compare()
    with t3:
        tab_insight()


# =========================================================
# 11. PAGE: DATA LABORATORY
# =========================================================
def page_lab() -> None:
    banner("DATA LABORATORY", "Explore the Auto MPG data and its statistical relationships", "chart", "sky")
    if mpg_data is None:
        missing_file_panel("cleaned_mpg.csv")
        return
    df = mpg_data
    dup = int(df.drop(columns=[c for c in ["origin label"] if c in df.columns]).duplicated().sum())
    render_cards([
        dict(label="RECORDS", value=fmt_int(len(df)), note="Vehicles in cleaned file", icon="pump", accent="sage"),
        dict(label="COLUMNS", value=str(len([c for c in df.columns if c != "origin label"])), note="Including car name", icon="chart", accent="sky"),
        dict(label="MISSING VALUES", value=str(int(df.drop(columns=["origin label"], errors="ignore").isnull().sum().sum())),
             note="After median imputation", icon="check", accent="gold"),
        dict(label="DUPLICATE ROWS", value=str(dup), note="In cleaned file", icon="log", accent="cream"),
    ])
    if raw_mpg is not None and "horsepower" in raw_mpg.columns:
        n_q = int(raw_mpg["horsepower"].astype(str).str.strip().eq("?").sum())
        callout(f"Raw <span class='ff-key'>auto-mpg.csv</span> had {n_q} horsepower value(s) marked "
                "'?'. They were converted to missing values and imputed with the median in the cleaned file.", "ok")

    tabs = st.tabs(["Dataset", "Statistics", "Distribution", "Relationships", "Correlation"])

    with tabs[0]:
        section("AUTO MPG DATASET", "Search and filter the cleaned records", "log", "sky")
        c1, c2 = st.columns([2, 1])
        query = c1.text_input("Search car name", key="lab_search", placeholder="e.g. toyota")
        origins = c2.multiselect("Origin", list(ORIGIN_CODES), key="lab_origin")
        view = df.drop(columns=["origin label"], errors="ignore")
        if query.strip() and "car name" in view.columns:
            view = view[view["car name"].astype(str).str.contains(query.strip(), case=False, na=False, regex=False)]
        if origins and "origin" in view.columns:
            view = view[view["origin"].isin([ORIGIN_CODES[o] for o in origins])]
        st.caption(f"Showing {fmt_int(len(view))} of {fmt_int(len(df))} records. Origin codes: 1 = USA, 2 = Europe, 3 = Japan.")
        wide(st.dataframe, view, hide_index=True, height=420)
        wide(st.download_button, "Download cleaned MPG dataset", df.drop(columns=["origin label"], errors="ignore").to_csv(index=False),
             file_name="cleaned_mpg_export.csv", mime="text/csv", key="dl_mpg")

    with tabs[1]:
        section("DESCRIPTIVE STATISTICS", "Numeric columns of the cleaned dataset", "chart", "sage")
        desc = df[NUMERIC_MPG].describe().T
        pretty = pd.DataFrame({
            "Count": desc["count"].astype(int), "Mean": desc["mean"].round(2), "Std": desc["std"].round(2),
            "Min": desc["min"].round(2), "25%": desc["25%"].round(2), "Median": desc["50%"].round(2),
            "75%": desc["75%"].round(2), "Max": desc["max"].round(2)})
        pretty.index = [LABELS.get(i, i) for i in pretty.index]
        show_table(pretty, index=True)
        section("MISSING VALUES BY COLUMN", "", "check", "gold")
        miss = df.drop(columns=["origin label"], errors="ignore").isnull().sum()
        show_table(pd.DataFrame({"Column": miss.index, "Missing": miss.values.astype(int),
                                 "Share": [f"{v / len(df) * 100:.1f}%" for v in miss.values]}))

    with tabs[2]:
        section("MPG DISTRIBUTION", "How fuel economy is spread across the 1970-82 vehicles", "chart", "sky")
        c1, c2 = st.columns([3, 1])
        bins = c1.slider("Number of bins", 5, 40, 20, key="lab_bins")
        split = c2.checkbox("Split by origin", value=False, key="lab_split")
        if split and "origin label" in df.columns:
            lo, hi = math.floor(df["mpg"].min()), math.ceil(df["mpg"].max())
            size = (hi - lo) / bins
            fig = go.Figure()
            for name, colour in ORIGIN_COLORS.items():
                sub = df[df["origin label"] == name]["mpg"].dropna()
                fig.add_trace(go.Histogram(x=sub, name=name, xbins=dict(start=lo, end=hi, size=size),
                                           marker=dict(color=colour, line=dict(color=NAVY, width=1)), opacity=0.95))
            style_fig(fig, 370, legend=True, barmode="stack", bargap=0.04)
            fig.update_xaxes(title_text="MPG")
            fig.update_yaxes(title_text="Number of vehicles")
        else:
            fig = histogram_fig(df["mpg"], bins, SKY, "MPG", "mean")
        show_chart(fig)
        render_cards([
            dict(label="MEAN MPG", value=f"{df['mpg'].mean():.1f}", icon="chart", accent="sage"),
            dict(label="MEDIAN MPG", value=f"{df['mpg'].median():.1f}", icon="chart", accent="sky"),
            dict(label="MIN MPG", value=f"{df['mpg'].min():.1f}", icon="chart", accent="gold"),
            dict(label="MAX MPG", value=f"{df['mpg'].max():.1f}", icon="chart", accent="cream"),
        ])

    with tabs[3]:
        section("FEATURE VS MPG", "Choose a feature and how to colour the points", "wave", "sage")
        xs = [c for c in ["weight", "displacement", "horsepower", "acceleration", "cylinders", "model year"] if c in df.columns]
        c1, c2, c3 = st.columns([2, 2, 1])
        xv = c1.selectbox("X axis", xs, format_func=lambda c: LABELS[c], key="lab_x")
        colour_by = c2.selectbox("Colour by", ["Origin", "Cylinders", "None"], key="lab_colour")
        trend = c3.checkbox("Trend line", value=True, key="lab_trend")
        data = df[[xv, "mpg"] + [c for c in ["car name", "origin label", "cylinders"] if c in df.columns and c != xv]].dropna(subset=[xv, "mpg"])
        fig = go.Figure()
        if colour_by == "Origin" and "origin label" in data.columns:
            groups = [(n, data[data["origin label"] == n], c) for n, c in ORIGIN_COLORS.items()]
        elif colour_by == "Cylinders" and "cylinders" in data.columns:
            groups = [(f"{int(k)} cyl", data[data["cylinders"] == k], CYL_COLORS.get(int(k), SKY)) for k in sorted(data["cylinders"].dropna().unique())]
        else:
            groups = [("Vehicles", data, SKY)]
        for name, sub, colour in groups:
            if sub.empty:
                continue
            names = sub["car name"].astype(str) if "car name" in sub.columns else pd.Series([""] * len(sub), index=sub.index)
            fig.add_trace(go.Scatter(
                x=sub[xv], y=sub["mpg"], mode="markers", name=name, text=names,
                marker=dict(size=9, color=colour, opacity=0.78, line=dict(color=NAVY, width=1)),
                hovertemplate="%{text}<br>" + LABELS[xv] + ": %{x}<br>MPG: %{y}<extra>" + name + "</extra>"))
        stats = add_trend(fig, data[xv], data["mpg"]) if trend else None
        style_fig(fig, 430, legend=len(groups) > 1)
        fig.update_xaxes(title_text=LABELS[xv])
        fig.update_yaxes(title_text="MPG")
        show_chart(fig)
        if stats:
            st.caption(f"Pearson r = {stats[1]:+.2f}; linear fit slope = {stats[0]:+.4f} MPG per unit of {LABELS[xv].split(' (')[0].lower()}. "
                       "Association, not causation.")
        section("AVERAGE MPG BY MODEL YEAR", "Trend across 1970-1982", "leaf", "gold")
        if "model year" in df.columns:
            yr = df.groupby("model year")["mpg"].agg(["mean", "count"]).reset_index()
            fig = go.Figure(go.Bar(
                x=1900 + yr["model year"], y=yr["mean"], marker=dict(color=yr["mean"], colorscale=[[0, TEAL2], [1, SAGE]],
                                                                    line=dict(color=NAVY, width=2)),
                customdata=yr["count"], hovertemplate="%{x}: %{y:.1f} MPG (%{customdata} vehicles)<extra></extra>"))
            style_fig(fig, 320)
            fig.update_xaxes(title_text="Model year", dtick=1)
            fig.update_yaxes(title_text="Average MPG")
            show_chart(fig)

    with tabs[4]:
        section("CORRELATION ANALYSIS", "Pearson correlation between numeric columns", "spark", "sky")
        corr = df[NUMERIC_MPG].corr()
        labels = [LABELS.get(c, c).split(" (")[0] for c in corr.columns]
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=labels, y=labels, zmin=-1, zmax=1,
            colorscale=[[0, "#B08A3E"], [0.5, OCEAN], [1, TEAL2]],
            text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(family=FONT, size=16, color=CREAM),
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
            colorbar=dict(tickfont=dict(family=FONT, color=CREAM), outlinecolor=LINE, thickness=14)))
        style_fig(fig, 520)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(showgrid=False, tickangle=-30)
        show_chart(fig)
        if "mpg" in corr.columns:
            cm = corr["mpg"].drop("mpg").sort_values()
            fig = go.Figure(go.Bar(
                x=cm.values, y=[LABELS.get(i, i) for i in cm.index], orientation="h",
                marker=dict(color=[GOLD if v < 0 else SAGE for v in cm.values], line=dict(color=NAVY, width=2)),
                text=[f"{v:+.2f}" for v in cm.values], textposition="outside", textfont=dict(family=FONT, size=18, color=CREAM),
                hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
            style_fig(fig, 340)
            fig.update_xaxes(title_text="Correlation with MPG", range=[-1.1, 1.1])
            fig.update_yaxes(showgrid=False)
            st.markdown("**Correlation of each feature with MPG** (gold = negative, green = positive)")
            show_chart(fig)
        st.caption("Correlation measures linear statistical association, not causation. Origin is a coded category (1/2/3), so its coefficient is only indicative.")


# =========================================================
# 12. PAGE: EMISSIONS MONITOR
# =========================================================
def page_emissions() -> None:
    banner("EMISSIONS MONITOR", "Historical Canadian vehicle CO2 emissions analytics", "cloud", "gold")
    if co2_data is None:
        missing_file_panel("cleaned_co2.csv")
        return
    c_co2 = find_column(co2_data, "co2 emissions")
    if c_co2 is None:
        st.warning("CO2 emissions column not identified. Check the dataset column names.")
        wide(st.dataframe, co2_data.head(50))
        return
    c_eng, c_cls = find_column(co2_data, "engine size"), find_column(co2_data, "vehicle class")
    c_fuel, c_make = find_column(co2_data, "fuel type"), find_column(co2_data, "make")
    c_model, c_cyl = find_column(co2_data, "model"), find_column(co2_data, "cylinders")
    c_comb = find_column(co2_data, "comb", "l/100")

    work = co2_data.copy()
    work[c_co2] = pd.to_numeric(work[c_co2], errors="coerce")
    work = work.dropna(subset=[c_co2])

    with st.expander("FILTERS  (leave empty to include everything)"):
        f1, f2 = st.columns(2)
        sel_cls = f1.multiselect("Vehicle class", sorted(work[c_cls].dropna().unique()), key="em_cls") if c_cls else []
        fuel_codes = sorted(work[c_fuel].dropna().unique()) if c_fuel else []
        sel_fuel = f2.multiselect("Fuel type", fuel_codes, format_func=lambda k: f"{k} — {FUEL_NAMES.get(k, k)}", key="em_fuel") if c_fuel else []
    if sel_cls:
        work = work[work[c_cls].isin(sel_cls)]
    if sel_fuel:
        work = work[work[c_fuel].isin(sel_fuel)]
    if work.empty:
        callout("No records match the selected filters.", "warn")
        return

    def name_of(row) -> str:
        return " ".join(str(row[c]) for c in (c_make, c_model) if c) or "—"

    imax, imin = work[c_co2].idxmax(), work[c_co2].idxmin()
    removed = ""
    if raw_co2 is not None:
        removed = f"{fmt_int(max(len(raw_co2) - len(co2_data), 0))} duplicate rows removed from {fmt_int(len(raw_co2))}"
    render_cards([
        dict(label="RECORDS", value=fmt_int(len(work)), note=removed or "Cleaned, de-duplicated", icon="log", accent="sage"),
        dict(label="AVERAGE CO2", value=f"{work[c_co2].mean():.0f}", unit="g/km", note=f"Median {work[c_co2].median():.0f} g/km", icon="cloud", accent="sky"),
        dict(label="MAXIMUM CO2", value=f"{work[c_co2].max():.0f}", unit="g/km", note=name_of(work.loc[imax]), icon="cloud", accent="gold"),
        dict(label="MINIMUM CO2", value=f"{work[c_co2].min():.0f}", unit="g/km", note=name_of(work.loc[imin]), icon="leaf", accent="cream"),
    ])

    tabs = st.tabs(["Distribution", "Vehicle Classes", "Engine & Fuel", "Makes", "Dataset"])

    with tabs[0]:
        section("CO2 EMISSIONS DISTRIBUTION", "Tailpipe CO2 in grams per kilometre", "chart", "gold")
        bins = st.slider("Number of bins", 10, 60, 30, key="em_bins")
        show_chart(histogram_fig(work[c_co2], bins, GOLD, "CO2 emissions (g/km)", "mean"))

    with tabs[1]:
        section("EMISSIONS BY VEHICLE CLASS", "Average CO2 per class, highest at the top", "bus", "sky")
        if c_cls:
            g = work.groupby(c_cls)[c_co2].agg(["mean", "min", "max", "count"]).sort_values("mean")
            fig = go.Figure(go.Bar(
                x=g["mean"], y=g.index.astype(str), orientation="h", customdata=g["count"],
                marker=dict(color=g["mean"], colorscale=[[0, TEAL2], [1, GOLD]], line=dict(color=NAVY, width=2)),
                text=[f"{v:.0f}" for v in g["mean"]], textposition="outside", textfont=dict(family=FONT, size=17, color=CREAM),
                hovertemplate="%{y}<br>Average: %{x:.0f} g/km<br>%{customdata} vehicles<extra></extra>"))
            style_fig(fig, max(340, 28 * len(g) + 90))
            fig.update_xaxes(title_text="Average CO2 emissions (g/km)", range=[0, float(g["mean"].max()) * 1.15])
            fig.update_yaxes(showgrid=False)
            show_chart(fig)
            tbl = g.sort_values("mean", ascending=False).reset_index()
            tbl.columns = ["Vehicle class", "Average g/km", "Min g/km", "Max g/km", "Vehicles"]
            show_table(tbl, decimals=0, max_height=360)
        else:
            callout("No vehicle-class column found in the dataset.", "warn")

    with tabs[2]:
        section("ENGINE SIZE AND FUEL VS CO2", "Pick an x-axis variable and colouring", "wave", "gold")
        x_opts = {c: n for c, n in [(c_eng, "Engine size (L)"), (c_cyl, "Cylinders"), (c_comb, "Combined fuel consumption (L/100 km)")] if c}
        if not x_opts:
            callout("No engine size or fuel-consumption columns found.", "warn")
        else:
            c1, c2, c3 = st.columns([2, 2, 1])
            xcol = c1.selectbox("X axis", list(x_opts), format_func=lambda c: x_opts[c], key="em_x")
            colour_opts = ["None"] + (["Fuel type"] if c_fuel else []) + (["Cylinders"] if c_cyl else [])
            colour_by = c2.selectbox("Colour by", colour_opts, key="em_colour")
            trend = c3.checkbox("Trend line", value=True, key="em_trend")
            sc = work[[xcol, c_co2] + [c for c in {c_fuel, c_cyl, c_make, c_model} if c and c != xcol]].copy()
            sc[xcol] = pd.to_numeric(sc[xcol], errors="coerce")
            sc = sc.dropna(subset=[xcol])
            hover = (sc[c_make].astype(str) + " " + sc[c_model].astype(str)) if (c_make and c_model) else pd.Series([""] * len(sc), index=sc.index)
            fig = go.Figure()
            if colour_by == "Fuel type" and c_fuel:
                pal = {"X": SKY, "Z": GOLD, "D": SAGE, "E": CREAM, "N": TEAL2}
                groups = [(FUEL_NAMES.get(k, k), sc[c_fuel] == k, pal.get(k, SKY)) for k in sorted(sc[c_fuel].unique())]
            elif colour_by == "Cylinders" and c_cyl:
                groups = [(f"{int(k)} cyl", sc[c_cyl] == k, CYL_COLORS.get(int(k), SKY)) for k in sorted(sc[c_cyl].dropna().unique())]
            else:
                groups = [("Vehicles", pd.Series(True, index=sc.index), SKY)]
            for name, mask, colour in groups:
                sub = sc[mask]
                if sub.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=sub[xcol], y=sub[c_co2], mode="markers", name=name, text=hover[mask],
                    marker=dict(size=6, color=colour, opacity=0.55, line=dict(width=0)),
                    hovertemplate="%{text}<br>" + x_opts[xcol] + ": %{x}<br>CO2: %{y} g/km<extra>" + name + "</extra>"))
            stats = add_trend(fig, sc[xcol], sc[c_co2]) if trend else None
            style_fig(fig, 440, legend=len(groups) > 1)
            fig.update_xaxes(title_text=x_opts[xcol])
            fig.update_yaxes(title_text="CO2 emissions (g/km)")
            show_chart(fig)
            if stats:
                st.caption(f"Pearson r = {stats[1]:+.2f}; linear fit: {stats[0]:+.1f} g/km per unit of the x variable. "
                           "A statistical association in historical data — not a causal estimate.")
        if c_fuel:
            section("BY FUEL TYPE", "Average CO2 and share of vehicles", "pump", "sage")
            a, b = st.columns(2)
            g = work.groupby(c_fuel)[c_co2].agg(["mean", "count"]).sort_values("mean")
            labels = [FUEL_NAMES.get(k, str(k)) for k in g.index]
            with a:
                fig = go.Figure(go.Bar(
                    x=g["mean"], y=labels, orientation="h", marker=dict(color=g["mean"], colorscale=[[0, TEAL2], [1, GOLD]], line=dict(color=NAVY, width=2)),
                    text=[f"{v:.0f}" for v in g["mean"]], textposition="outside", textfont=dict(family=FONT, size=18, color=CREAM),
                    hovertemplate="%{y}: %{x:.0f} g/km<extra></extra>"))
                style_fig(fig, 320)
                fig.update_xaxes(title_text="Average CO2 (g/km)", range=[0, float(g["mean"].max()) * 1.2])
                fig.update_yaxes(showgrid=False)
                show_chart(fig)
            with b:
                fig = go.Figure(go.Pie(
                    labels=labels, values=g["count"], hole=0.55, sort=False,
                    marker=dict(colors=[TEAL2, SKY, SAGE, GOLD, CREAM][: len(g)], line=dict(color=NAVY, width=3)),
                    textfont=dict(family=FONT, size=17, color=NAVY), hovertemplate="%{label}: %{value} vehicles<extra></extra>"))
                style_fig(fig, 320, legend=True)
                fig.update_layout(legend=dict(orientation="v", y=0.5, x=1.02))
                show_chart(fig)

    with tabs[3]:
        section("MANUFACTURERS", "Average CO2 by make (makes with at least 10 records)", "bus", "teal")
        if c_make:
            c1, c2 = st.columns([1, 2])
            top = c1.slider("How many makes", 5, 20, 10, key="em_top")
            mode = c2.radio("Show", ["Highest average CO2", "Lowest average CO2"], horizontal=True, key="em_mode")
            g = work.groupby(c_make)[c_co2].agg(["mean", "count"])
            g = g[g["count"] >= 10]
            if g.empty:
                callout("No manufacturer has at least 10 records with the current filters.", "warn")
            else:
                g = (g.sort_values("mean", ascending=False).head(top) if mode.startswith("Highest")
                     else g.sort_values("mean").head(top)).sort_values("mean")
                fig = go.Figure(go.Bar(
                    x=g["mean"], y=g.index.astype(str), orientation="h", customdata=g["count"],
                    marker=dict(color=g["mean"], colorscale=[[0, TEAL2], [1, GOLD]], line=dict(color=NAVY, width=2)),
                    text=[f"{v:.0f}" for v in g["mean"]], textposition="outside", textfont=dict(family=FONT, size=17, color=CREAM),
                    hovertemplate="%{y}: %{x:.0f} g/km (%{customdata} vehicles)<extra></extra>"))
                style_fig(fig, max(320, 30 * len(g) + 90))
                fig.update_xaxes(title_text="Average CO2 (g/km)", range=[0, float(g["mean"].max()) * 1.15])
                fig.update_yaxes(showgrid=False)
                show_chart(fig)
                st.caption("Averages depend on each maker's model mix (e.g. sports cars vs compacts), so they do not rank brands by engineering quality.")
        else:
            callout("No manufacturer column found.", "warn")

    with tabs[4]:
        section("CO2 EMISSIONS DATASET", "Filtered view of the cleaned records", "log", "cream")
        st.caption(f"{fmt_int(len(work))} of {fmt_int(len(co2_data))} records shown.")
        wide(st.dataframe, work, hide_index=True, height=420)
        d1, d2 = st.columns(2)
        with d1:
            wide(st.download_button, "Download cleaned CO2 dataset", co2_data.to_csv(index=False),
                 file_name="cleaned_co2_export.csv", mime="text/csv", key="dl_co2")
        with d2:
            wide(st.download_button, "Download filtered view", work.to_csv(index=False),
                 file_name="co2_filtered_export.csv", mime="text/csv", key="dl_co2_filtered")

    callout("This page analyses the historical Canadian CO2 dataset independently of the MPG model. "
            "It does not measure live fleet emissions or carbon savings.", "info")


# =========================================================
# 13. PAGE: PREDICTION LOGS
# =========================================================
def page_logs() -> None:
    banner("PREDICTION LOGS", "Review and export the predictions made in this session", "log", "cream")
    if not ss.history:
        render(f"""<div class="ff-empty">{sprite_img('log', 72)}<div class="ff-empty-t">NO RECORDS YET</div>
            <div style="font-size:22px">Generate a prediction on the Fuel Predictor page and it will appear here.</div></div>""")
        return
    df = pd.DataFrame(ss.history)
    render_cards([
        dict(label="TOTAL PREDICTIONS", value=str(len(df)), note="This session", icon="log", accent="sage"),
        dict(label="AVERAGE MPG", value=f"{df['Predicted MPG'].mean():.2f}", note="Mean predicted value", icon="chart", accent="sky"),
        dict(label="HIGHEST MPG", value=f"{df['Predicted MPG'].max():.2f}", note="Best estimate logged", icon="leaf", accent="gold"),
        dict(label="LOWEST MPG", value=f"{df['Predicted MPG'].min():.2f}", note="Lowest estimate logged", icon="cloud", accent="cream"),
    ])
    section("PREDICTION HISTORY", "Newest first", "log", "sky")
    show_table(df.iloc[::-1].reset_index(drop=True), decimals=2, max_height=420)

    section("MPG ACROSS PREDICTIONS", "Each point is one logged prediction", "chart", "gold")
    fig = go.Figure(go.Scatter(
        x=list(range(1, len(df) + 1)), y=df["Predicted MPG"], mode="lines+markers", line=dict(color=SKY, width=3),
        marker=dict(size=10, color=GOLD, line=dict(color=NAVY, width=2)), customdata=df["Source"],
        hovertemplate="#%{x} (%{customdata}): %{y:.2f} MPG<extra></extra>"))
    fig.add_hline(y=float(df["Predicted MPG"].mean()), line_dash="dash", line_color=SAGE, annotation_text="session average",
                  annotation_font_color=SAGE, annotation_font_family=FONT, annotation_font_size=17)
    style_fig(fig, 340)
    fig.update_xaxes(title_text="Prediction number", dtick=1 if len(df) < 15 else None)
    fig.update_yaxes(title_text="Predicted MPG")
    show_chart(fig)

    section("EXPORT AND RESET", "", "flag", "sage")
    a, b = st.columns(2)
    with a:
        wide(st.download_button, "Export prediction logs (CSV)", df.to_csv(index=False),
             file_name="fleetfuel_prediction_logs.csv", mime="text/csv", key="dl_logs")
    with b:
        if wide(st.button, "Clear session history", key="clear_logs", type="secondary"):
            ss.history = []
            ss.single_result = None
            ss.compare_result = None
            st.rerun()
    st.caption("Logs live only in this browser session and are lost when it ends or the page is refreshed.")


# =========================================================
# 14. ROUTER AND FOOTER
# =========================================================
ROUTES = {
    "Command Centre": page_command_centre,
    "Fuel Predictor": page_predictor,
    "Data Laboratory": page_lab,
    "Emissions Monitor": page_emissions,
    "Prediction Logs": page_logs,
}


def footer() -> None:
    render(f"""<div class="ff-foot">
        <div>{sprite_img('tree', 34)} {sprite_img('wave', 44)} {sprite_img('leaf', 30)} {sprite_img('bus', 52)} {sprite_img('wave', 44)} {sprite_img('tree', 34)}</div>
        <div class="ff-foot-t">FLEETFUEL AI</div>
        <div class="ff-foot-s">EARTHBOUND EDITION &middot; INTELLIGENCE FOR A GREENER TOMORROW</div>
        <div class="ff-foot-n">Statistical Machine Learning academic prototype &middot; 2026. Built on historical datasets
            (Auto MPG, CO2 Emissions Canada). Not a deployed fleet-management system: no live GPS, telematics,
            sensor data, route optimisation or measured carbon savings.</div></div>""")


def main() -> None:
    page = sidebar()
    try:
        ROUTES.get(page, page_command_centre)()
    except Exception as err:  # keep the dashboard alive if one page fails
        st.error(f"This page hit an unexpected error: {err}")
        with st.expander("Technical details"):
            st.exception(err)
    footer()


main()
