import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import textwrap
import requests
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AirSense AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# 2. HTML RENDERING FUNCTION
# Fixes unwanted HTML code appearing inside cards
# =====================================================


def render_html(content):
    st.html(textwrap.dedent(content).strip())

# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not os.path.exists("aqi_model.pkl"):
        return None

    with open("aqi_model.pkl", "rb") as file:
        return pickle.load(file)


@st.cache_resource
def load_model_features():
    if not os.path.exists("model_features.pkl"):
        return ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]
    with open("model_features.pkl", "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_evaluation_data():
    """Recreate the notebook's fixed 80:20 random hold-out evaluation."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    if not os.path.exists("city_day.csv"):
        return None
    data = pd.read_csv("city_day.csv")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["PM2.5"] = pd.to_numeric(data["PM2.5"], errors="coerce")
    data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")
    data = data.dropna(subset=["Date", "PM2.5", "AQI"]).drop_duplicates()
    data = data.sort_values("Date").reset_index(drop=True)
    required = list(model_features) + ["AQI"]
    clean = data.dropna(subset=required).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        clean[model_features], clean["AQI"], test_size=0.2, random_state=42
    )
    predictions = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }
    comparison = pd.DataFrame({"Actual AQI": y_test, "Predicted AQI": predictions})
    return {"metrics": metrics, "comparison": comparison,
            "rows": len(clean), "train_rows": len(X_train), "test_rows": len(X_test),
            "source_rows": len(data)}


model = load_model()
model_features = load_model_features()

# PM2.5 input range requested for the website: 0–300 µg/m³.
# The model's predicted AQI is not clipped; at the upper end it may exceed 500.
MAX_PM25_INPUT = 300.0

# =====================================================
# 4. SESSION STATE
# =====================================================

defaults = {
    "nav_page": "Home",
    "history": [],
    "latest_prediction": None,
    "predicted_category": None,
    "pm25_value": 85.0,
    "city": "Delhi",
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value

# Keep previously selected values inside the requested PM2.5 input range (0–300).
st.session_state.pm25_value = min(float(st.session_state.pm25_value), MAX_PM25_INPUT)
for _slider_key in ("pm25_slider",):
    if _slider_key in st.session_state:
        st.session_state[_slider_key] = min(float(st.session_state[_slider_key]), MAX_PM25_INPUT)

page = st.session_state.nav_page


def go(target):
    """Button callback: open another page (no sidebar needed)."""
    st.session_state.nav_page = target


# =====================================================
# 5. AQI CLASSIFICATION
# =====================================================

def get_category(aqi):

    if aqi < 0 or aqi > 500:
        return "Outside Range"

    elif aqi <= 50:
        return "Good"

    elif aqi <= 100:
        return "Satisfactory"

    elif aqi <= 200:
        return "Moderate"

    elif aqi <= 300:
        return "Poor"

    elif aqi <= 400:
        return "Very Poor"

    else:
        return "Severe"


# =====================================================
# 6. CATEGORY COLOURS, MESSAGES AND ADVISORIES
# =====================================================

colors = {
    "Good": "#2196F3",
    "Satisfactory": "#84CC16",
    "Moderate": "#808080",
    "Poor": "#F97316",
    "Very Poor": "#DC2626",
    "Severe": "#7F1D1D",
    "Outside Range": "#64748B"
}

messages = {
    "Good": "Good! Well done. The estimated air quality is in the good category.",
    "Satisfactory": "Air quality is acceptable. Sensitive individuals should remain aware.",
    "Moderate": "Sensitive people may experience discomfort.",
    "Poor": "Prolonged outdoor exposure may cause discomfort.",
    "Very Poor": "Reduce prolonged outdoor activities.",
    "Severe": "Avoid strenuous outdoor activities.",
    "Outside Range": "The prediction is outside the standard AQI range of 0–500."
}

aqi_ranges = {
    "Good": "AQI 0–50",
    "Satisfactory": "AQI 51–100",
    "Moderate": "AQI 101–200",
    "Poor": "AQI 201–300",
    "Very Poor": "AQI 301–400",
    "Severe": "AQI 401–500",
    "Outside Range": "AQI beyond 500"
}

category_icons = {
    "Good": "😊",
    "Satisfactory": "🙂",
    "Moderate": "😐",
    "Poor": "😷",
    "Very Poor": "🤒",
    "Severe": "🚨",
    "Outside Range": "⚠️"
}

# Category-wise advisory messages (icon, text)
advisories = {
    "Good": [
        ("🏃", "Great day for outdoor exercise, walking or cycling."),
        ("💨", "Open the windows and let fresh air in."),
        ("🌳", "Enjoy parks and outdoor time with family."),
        ("🚲", "Keep it up: walk, cycle or use public transport."),
    ],
    "Satisfactory": [
        ("🚶", "Outdoor activities are fine for most people."),
        ("💊", "People with asthma should keep their inhaler handy."),
        ("💨", "Ventilate your home in the cleaner hours of the day."),
        ("💧", "Stay hydrated, especially if you exercise outdoors."),
    ],
    "Moderate": [
        ("🧒", "Children, older adults and people with asthma or heart conditions should choose lighter activities and follow local health guidance."),
        ("🚦", "Avoid exercising near busy roads and traffic."),
        ("😷", "Carry a mask (N95) if you will be outside for long."),
        ("🚪", "Keep windows closed during rush hours."),
        ("💧", "Drink plenty of water and keep your medicines close."),
    ],
    "Poor": [
        ("😷", "Wear an N95 mask whenever you are outdoors."),
        ("🏠", "Avoid outdoor exercise; prefer indoor workouts."),
        ("🚪", "Use an air purifier and keep windows shut."),
        ("❤️", "People with lung or heart disease should stay indoors."),
        ("🚭", "Do not burn waste, and avoid smoking indoors."),
    ],
    "Very Poor": [
        ("🏠", "Avoid outdoor activities; stay indoors as much as possible."),
        ("😷", "Use an N95 mask every time you step out."),
        ("💨", "Run an air purifier in the room you use most."),
        ("🧹", "Wet-mop instead of sweeping to avoid raising dust."),
        ("🩺", "Seek medical help if you feel breathless or have chest pain."),
    ],
    "Severe": [
        ("🏠", "Stay indoors. Postpone all outdoor activity."),
        ("🚪", "Seal door and window gaps; keep the purifier on."),
        ("😷", "If you must go out, wear a well-fitted N95 mask."),
        ("🧓", "Children, elderly and patients should not go out at all."),
        ("🚑", "Get medical help immediately for breathing trouble."),
    ],
    "Outside Range": [
        ("🔎", "Check a trusted local AQI source before going out."),
        ("😷", "As a precaution, wear an N95 mask outdoors."),
        ("🏠", "Check a trusted local AQI source and follow its health guidance."),
    ],
}

# =====================================================
# 7. CATEGORY-BASED SKY AND CLOUD SETTINGS
# =====================================================

scenes = {

    "Good": {
        "sky": "linear-gradient(180deg,#087FC1 0%,#42A9DF 55%,#BCEBFA 100%)",
        "cloud": "#FFFFFF",
        "shadow": "#C6E7F5"
    },

    "Satisfactory": {
        "sky": "linear-gradient(180deg,#548EAF 0%,#9CBFD1 55%,#DCE8EC 100%)",
        "cloud": "#DCEAF0",
        "shadow": "#9CB8C8"
    },

    "Moderate": {
        "sky": "linear-gradient(180deg,#667984 0%,#A5B0B5 55%,#D0D3D3 100%)",
        "cloud": "#ADB7BC",
        "shadow": "#69767D"
    },

    "Poor": {
        "sky": "linear-gradient(180deg,#777C7C 0%,#AAA69D 55%,#C5BCAF 100%)",
        "cloud": "#AAA49A",
        "shadow": "#716D68"
    },

    "Very Poor": {
        "sky": "linear-gradient(180deg,#20262C 0%,#42494E 55%,#666A69 100%)",
        "cloud": "#41474B",
        "shadow": "#191D21"
    },

    "Severe": {
        "sky": "linear-gradient(180deg,#180B12 0%,#50131D 55%,#791D29 100%)",
        "cloud": "#792E38",
        "shadow": "#190A10"
    },

    "Outside Range": {
        "sky": "linear-gradient(180deg,#53616C 0%,#89959A 55%,#B4B9B7 100%)",
        "cloud": "#B5C0C5",
        "shadow": "#68747B"
    }
}

# =====================================================
# 8. FULL WEBSITE BACKGROUND BASED ON AQI CATEGORY
# =====================================================

page_backgrounds = {
    "Good": "linear-gradient(135deg, #B8E5FA, #E8F7FF, #A6D9F2)",
    "Satisfactory": "linear-gradient(135deg, #C9E0E9, #EEF4F2, #B6D0DB)",
    "Moderate": "linear-gradient(135deg, #BFC8CE, #E3E5E5, #AAB5BC)",
    "Poor": "linear-gradient(135deg, #C6B9A9, #E5DCD0, #B4A99D)",
    "Very Poor": "linear-gradient(135deg, #626C73, #A0A4A3, #454F57)",
    "Severe": "linear-gradient(135deg, #451D29, #8C3944, #25151D)",
    "Outside Range": "linear-gradient(135deg, #AAB8C1, #E0E5E8, #84949E)"
}

# The prediction-based background only applies on the prediction pages.
# Live / trend / forecast pages keep the neutral default background.
category = st.session_state.predicted_category if page in ("Dashboard", "History") else None

if category is None:
    page_background = "linear-gradient(135deg, #DDF4FF 0%, #E8E7FF 48%, #DDF8EE 100%)"
    sky = "linear-gradient(135deg, #73C9F5, #B8E9FF, #D9F7FF)"
    cloud = "#FFFFFF"
    cloud_shadow = "#8CCDE8"
    scene_label = "AIR QUALITY MONITORING"
else:
    page_background = page_backgrounds[category]
    sky = page_background
    cloud = scenes[category]["cloud"]
    cloud_shadow = scenes[category]["shadow"]
    scene_label = category.upper() + " AIR QUALITY"

st.html(f"""
<style>
.stApp,
[data-testid="stAppViewContainer"] {{
    background: {page_background} !important;
    background-attachment: fixed !important;
}}
</style>
""")


# =====================================================
# 9. CUSTOM CSS
# =====================================================


css = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: PAGE_BACKGROUND !important;
    background-attachment: fixed !important;
    color: #171717;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* NO SIDEBAR - navigation happens through the home page buttons */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stSidebarNav"] {
    display: none !important;
}

h1, h2, h3, h4, p, label {
    color: #171717;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #075985;
    letter-spacing: -1px;
    text-align: center;
}

.subtitle {
    color: #31566B;
    font-size: 15px;
    text-align: center;
}

/* WELCOME CARD */

.welcome-card {
    background: #FFFDF5;
    border: 1px solid #E3D5A9;
    border-radius: 16px;
    padding: 24px;
    line-height: 1.8;
    color: #171717;
    font-size: 15px;
}

/* CATEGORY SCENERY */

.scene {
    height: 190px;
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    margin: 20px 0;
    border: 1px solid rgba(60,50,30,0.15);
    background: SCENE_SKY;
}

.scene-label {
    position: absolute;
    top: 20px;
    left: 25px;
    z-index: 5;
    font-size: 22px;
    font-weight: 800;
    color: white;
    text-shadow: 1px 2px 5px #202020;
}

/* FLOATING CLOUDS */

.cloud {
    position: absolute;
    height: 40px;
    width: 125px;
    border-radius: 50px;
    background: SCENE_CLOUD;
    filter: drop-shadow(0 8px 6px SCENE_SHADOW);
    animation: drift 16s ease-in-out infinite alternate;
}

.cloud:before,
.cloud:after {
    content: "";
    position: absolute;
    background: SCENE_CLOUD;
    border-radius: 50%;
}

.cloud:before {
    width: 60px;
    height: 60px;
    top: -27px;
    left: 20px;
}

.cloud:after {
    width: 72px;
    height: 72px;
    top: -37px;
    right: 15px;
}

.cloud.one {
    top: 90px;
    left: 12%;
}

.cloud.two {
    top: 115px;
    left: 52%;
    transform: scale(.8);
    animation-delay: -5s;
}

.cloud.three {
    top: 50px;
    left: 80%;
    transform: scale(.65);
    animation-delay: -8s;
}

@keyframes drift {
    from { margin-left: -15px; }
    to { margin-left: 25px; }
}

/* NAVY BLUE RESULT CARDS */

.result-card {
    background: linear-gradient(135deg, #075985 0%, #2563A6 55%, #5146A8 100%);
    border: 1px solid #397BA8;
    border-radius: 16px;
    padding: 25px;
    min-height: 145px;
    color: #FFFFFF;
    box-shadow: 0 5px 18px rgba(0,0,0,0.12);
}

.result-label {
    color: #D7E5F2;
    font-size: 13px;
    font-weight: 700;
}

.result-value {
    font-size: 38px;
    font-weight: 800;
    color: #FFFFFF;
}

/* NAVY BLUE METRIC CARDS */

/* Rounded analytics chart container */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid rgba(20, 43, 69, 0.18) !important;
    border-radius: 20px !important;
    padding: 14px !important;
    background: rgba(255, 255, 255, 0.82) !important;
    box-shadow: 0 8px 24px rgba(20, 43, 69, 0.08) !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #087E8B 0%, #176B9A 55%, #4257A5 100%);
    border: 1px solid #398FA4;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #FFFFFF !important;
}

/* BUTTONS */

div.stButton > button {
    background: linear-gradient(90deg, #0EA5A4, #3B82F6);
    color: #FFFFFF;
    border: 1px solid #168AA8;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
}

div.stButton > button p {
    color: inherit !important;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #0B8F91, #2563EB);
    color: #FFFFFF;
    border-color: #176B9A;
}

/* BACK TO HOME - small, quiet text link at the bottom right */

div[class*="st-key-back_"] {
    position: fixed;
    right: 22px;
    bottom: 16px;
    z-index: 999;
    width: auto;
    display: flex;
    justify-content: flex-end;
}

div[class*="st-key-back_"] div.stButton > button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #31566B !important;
    min-height: 0 !important;
    padding: 2px 4px !important;
}

div[class*="st-key-back_"] div.stButton > button p {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: inherit !important;
}

div[class*="st-key-back_"] div.stButton > button:hover {
    background: transparent !important;
    color: #075985 !important;
    text-decoration: underline;
}

/* SLIDER */

[data-testid="stSlider"] {
    color: #171717;
}

/* DIVIDERS */

hr {
    border-color: #9BCFE0;
}

/* DOWNLOAD BUTTON */

[data-testid="stDownloadButton"] button {
    background: linear-gradient(90deg, #0EA5A4, #3B82F6);
    color: #FFFFFF;
    border: 1px solid #168AA8;
    border-radius: 10px;
}

/* HOME PAGE FEATURE CARDS */

.feat {
    text-align: center;
    padding: 10px 6px 6px;
    min-height: 150px;
}

.feat-icon { font-size: 40px; line-height: 1.2; }

.feat-title {
    font-size: 19px;
    font-weight: 800;
    color: #075985;
    margin-top: 6px;
}

.feat-desc {
    font-size: 13.5px;
    color: #31566B;
    margin-top: 6px;
    line-height: 1.5;
}

/* CATEGORY PANEL: category + advisory + animated figure */

.cp-card {
    background: rgba(255,255,255,.93);
    border: 1px solid #D7E5EE;
    border-radius: 18px;
    padding: 20px 22px;
    min-height: 340px;
    box-sizing: border-box;
    box-shadow: 0 8px 22px rgba(20,43,69,.08);
}

.cp-icon { font-size: 46px; line-height: 1.1; }

.cp-title { font-size: 24px; font-weight: 800; margin-top: 6px; }

.cp-range {
    display: inline-block;
    margin-top: 8px;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
    color: #FFFFFF;
}

.cp-msg { font-size: 15px; color: #29465B; margin-top: 14px; line-height: 1.6; }

.cp-adv-title {
    font-size: 17px;
    font-weight: 800;
    color: #075985;
    margin-bottom: 10px;
}

.cp-adv-item {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    padding: 7px 0;
    border-bottom: 1px dashed #D7E5EE;
    font-size: 14px;
    color: #29465B;
    line-height: 1.5;
}

.cp-adv-item:last-child { border-bottom: none; }

.cp-adv-item span.i { font-size: 18px; line-height: 1.3; }

</style>
"""

css = (
    css
    .replace("PAGE_BACKGROUND", page_background)
    .replace("SCENE_SKY", sky)
    .replace("SCENE_CLOUD", cloud)
    .replace("SCENE_SHADOW", cloud_shadow)
)

st.html(css)


# =====================================================
# 10. SHARED UI HELPERS
# =====================================================

def show_scene():

    render_html(f"""
    <div class="scene">

        <div class="scene-label">
            {scene_label}
        </div>

        <div class="cloud one"></div>
        <div class="cloud two"></div>
        <div class="cloud three"></div>

    </div>
    """)


def back_button():
    """Keep the Back to Home button fixed at the bottom-left of the page."""
    st.markdown(
        """
        <style>
        /* Streamlit wraps keyed widgets in an element whose class includes the key. */
        [class*="st-key-back_"] {
            position: fixed !important;
            left: 22px !important;
            right: auto !important;
            transform: none !important;
            bottom: 16px !important;
            z-index: 9999 !important;
            width: auto !important;
        }
        [class*="st-key-back_"] button {
            width: auto !important;
            border-radius: 10px !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.16) !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    st.button(
        "← Back to Home",
        key=f"back_{page}",
        on_click=go,
        args=("Home",)
    )


def page_header(title, subtitle):
    render_html(f"""
    <div style="text-align:center; padding:6px 0 12px;">
        <h1 style="color:#075985;font-size:34px;font-weight:800;margin:0;">{title}</h1>
        <p style="color:#31566B;margin-top:6px;">{subtitle}</p>
    </div>
    """)


def gauge_html(value, colour, label="AQI"):
    """Animated circular AQI meter (same look as the original prediction meter)."""

    if 0 <= value <= 500:
        gauge_percent = value / 500 * 100
        return f"""
        <style>
        @keyframes gaugeEnter {{
            0% {{ transform:scale(.72) rotate(-18deg); opacity:.2; }}
            70% {{ transform:scale(1.04); opacity:1; }}
            100% {{ transform:scale(1) rotate(0); opacity:1; }}
        }}
        .aqi-meter-wrap {{ display:flex; justify-content:center; align-items:center; width:100%; padding:18px 0 12px; }}
        .aqi-gauge {{ width:230px; height:230px; flex:0 0 230px; border-radius:50%;
            display:grid; place-items:center;
            background:conic-gradient({colour} 0% {gauge_percent:.2f}%, #DCE7EF {gauge_percent:.2f}% 100%);
            animation:gaugeEnter .9s cubic-bezier(.2,.8,.2,1); box-shadow:0 12px 30px rgba(20,43,69,.18); }}
        .aqi-gauge-inner {{ width:184px; height:184px; border-radius:50%; background:#FFFFFF;
            display:flex; flex-direction:column; align-items:center; justify-content:center; color:#123047;
            box-shadow:inset 0 0 0 1px #E4EDF3; }}
        .aqi-gauge-value {{ font-size:43px; font-weight:800; line-height:1.1; color:#123047; }}
        .aqi-gauge-label {{ font-size:12px; color:#527083; font-weight:700; letter-spacing:1px; }}
        </style>
        <div class="aqi-meter-wrap"><div class="aqi-gauge"><div class="aqi-gauge-inner">
            <div class="aqi-gauge-value">{value:.1f}</div>
            <div class="aqi-gauge-label">{label}</div>
            <div style="font-size:12px;color:#64748B;margin-top:5px;">out of 500</div>
        </div></div></div>
        """

    return f"""
    <div style="text-align:center;padding:32px 12px;">
      <div style="font-size:42px;font-weight:800;color:{colour};">{value:.1f}</div>
      <div style="color:#64748B;font-weight:700;">{label} — OUTSIDE STANDARD RANGE</div>
    </div>
    """


# ---------- animated figure (one per AQI category) ----------

FIGURE_CSS = """
html, body { margin: 0; padding: 0; background: transparent; }
body { padding: 3px; box-sizing: border-box; }

.fx-wrap {
    border-radius: 18px;
    overflow: hidden;
    border: 1px solid rgba(20,43,69,.12);
    box-shadow: 0 6px 16px rgba(20,43,69,.10);
    height: 340px;
    box-sizing: border-box;
}

.fx-wrap svg { width: 100%; height: 100%; display: block; }

.fx-armL { transform-origin: 102px 122px; }
.fx-armR { transform-origin: 138px 122px; }
.fx-legL { transform-origin: 112px 172px; }
.fx-legR { transform-origin: 128px 172px; }
.fx-head { transform-origin: 120px 112px; }

.fx-jog  { --a: 36deg; --t: .45s; }
.fx-walk { --a: 18deg; --t: .9s; }

@keyframes fxSwingA { from { transform: rotate(calc(var(--a) * -1)); } to { transform: rotate(var(--a)); } }
@keyframes fxSwingB { from { transform: rotate(var(--a)); } to { transform: rotate(calc(var(--a) * -1)); } }
@keyframes fxBob    { from { transform: translateY(0); } to { transform: translateY(-5px); } }
@keyframes fxBreath { from { transform: translateY(0); } to { transform: translateY(-2px); } }
@keyframes fxShiver { from { transform: translateX(-1.4px); } to { transform: translateX(1.4px); } }
@keyframes fxCough {
    0%, 60%, 100% { transform: rotate(0deg); }
    66% { transform: rotate(11deg) translateY(2px); }
    72% { transform: rotate(0deg); }
    78% { transform: rotate(9deg) translateY(2px); }
    84% { transform: rotate(0deg); }
}
@keyframes fxPuff {
    0%, 60% { opacity: 0; transform: translate(0,0) scale(.4); }
    70% { opacity: .85; }
    100% { opacity: 0; transform: translate(18px,-8px) scale(1.4); }
}
@keyframes fxFloat {
    0% { transform: translate(0,0); }
    50% { transform: translate(10px,-8px); }
    100% { transform: translate(-6px,4px); }
}
@keyframes fxSpin  { to { transform: rotate(360deg); } }
@keyframes fxDrift { from { transform: translateX(-8px); } to { transform: translateX(12px); } }
@keyframes fxPulse { 0%, 100% { opacity: .35; } 50% { opacity: 1; } }
@keyframes fxWave  { 0% { opacity: .85; transform: translateY(0); } 100% { opacity: 0; transform: translateY(-30px); } }

.fx-jog .fx-armL, .fx-walk .fx-armL { animation: fxSwingA var(--t) ease-in-out infinite alternate; }
.fx-jog .fx-armR, .fx-walk .fx-armR { animation: fxSwingB var(--t) ease-in-out infinite alternate; }
.fx-jog .fx-legL, .fx-walk .fx-legL { animation: fxSwingB var(--t) ease-in-out infinite alternate; }
.fx-jog .fx-legR, .fx-walk .fx-legR { animation: fxSwingA var(--t) ease-in-out infinite alternate; }
.fx-jog .fx-all  { animation: fxBob .45s ease-in-out infinite alternate; }
.fx-walk .fx-all { animation: fxBob .9s ease-in-out infinite alternate; }
.fx-idle .fx-all { animation: fxBreath 3s ease-in-out infinite alternate; }
.fx-shiver .fx-all { animation: fxShiver .12s linear infinite alternate; }
.fx-cough .fx-head { animation: fxCough 2.4s ease-in-out infinite; }
.fx-cough .fx-all { animation: fxBreath 3s ease-in-out infinite alternate; }

.fx-puff  { animation: fxPuff 2.4s ease-out infinite; opacity: 0; }
.fx-haze  { animation: fxFloat 6s ease-in-out infinite alternate; }
.fx-sun-rays { transform-origin: 200px 50px; animation: fxSpin 14s linear infinite; }
.fx-cloud { animation: fxDrift 8s ease-in-out infinite alternate; }
.fx-led   { animation: fxPulse 1.6s ease-in-out infinite; }
.fx-wave  { animation: fxWave 2.2s linear infinite; opacity: 0; }
"""



# (motion, mood, mask, sun, cloud, haze particles, purifier, haze colour)
FIGURE_SETTINGS = {
    "Good":          ("jog",    "smile",   False, True,  False, 0,  False, "#FFFFFF"),
    "Satisfactory":  ("walk",   "smile",   False, True,  True,  3,  False, "#DCE8EC"),
    "Moderate":      ("walk",   "neutral", True,  False, True,  6,  False, "#A5A39B"),
    "Poor":          ("cough",  "worried", True,  False, True,  9,  False, "#9A8E7E"),
    "Very Poor":     ("cough",  "worried", True,  False, True,  13, True,  "#7B7468"),
    "Severe":        ("shiver", "worried", True,  False, True,  17, True,  "#6A3A3F"),
    "Outside Range": ("idle",   "neutral", True,  False, True,  8,  False, "#9AA5AC"),
}

HAZE_SPOTS = [
    (30, 60, 7), (70, 40, 5), (160, 80, 8), (205, 120, 6), (45, 130, 6),
    (190, 170, 7), (25, 190, 5), (85, 20, 6), (215, 80, 5), (150, 30, 6),
    (60, 105, 4), (175, 140, 5), (100, 195, 4), (220, 190, 6), (130, 50, 4),
    (15, 100, 5), (205, 30, 4),
]


def figure_html(cat):
    motion, mood, mask, sun, cloud_on, haze_n, purifier, haze_col = FIGURE_SETTINGS[cat]
    sky_bg = scenes[cat]["sky"]
    cloud_col = scenes[cat]["cloud"]

    # haze particles
    haze = ""
    for i, (x, y, r) in enumerate(HAZE_SPOTS[:haze_n]):
        delay = -(i * 0.9)
        haze += (f'<circle class="fx-haze" cx="{x}" cy="{y}" r="{r}" fill="{haze_col}" '
                 f'opacity=".42" style="animation-delay:{delay}s;"></circle>')

    sun_svg = ""
    if sun:
        rays = "".join(
            f'<line x1="200" y1="50" x2="{200 + 27 * np.cos(np.radians(a)):.1f}" '
            f'y2="{50 + 27 * np.sin(np.radians(a)):.1f}" stroke="#FFD43B" stroke-width="3" stroke-linecap="round"></line>'
            for a in range(0, 360, 45)
        )
        sun_svg = (f'<g class="fx-sun-rays">{rays}</g>'
                   '<circle cx="200" cy="50" r="17" fill="#FFD43B"></circle>')

    cloud_svg = ""
    if cloud_on:
        cloud_svg = (f'<g class="fx-cloud" fill="{cloud_col}">'
                     '<ellipse cx="60" cy="48" rx="26" ry="11"></ellipse>'
                     '<circle cx="50" cy="40" r="12"></circle>'
                     '<circle cx="72" cy="38" r="14"></circle></g>')

    purifier_svg = ""
    if purifier:
        purifier_svg = """
        <g>
          <rect x="22" y="168" width="36" height="58" rx="7" fill="#E5EDF2" stroke="#B6C4CE" stroke-width="2"></rect>
          <line x1="29" y1="178" x2="51" y2="178" stroke="#B6C4CE" stroke-width="2" stroke-linecap="round"></line>
          <line x1="29" y1="184" x2="51" y2="184" stroke="#B6C4CE" stroke-width="2" stroke-linecap="round"></line>
          <circle class="fx-led" cx="40" cy="210" r="4" fill="#4ADE80"></circle>
          <path class="fx-wave" d="M30 164 Q40 156 50 164" fill="none" stroke="#BFE9FF" stroke-width="2.5" stroke-linecap="round"></path>
          <path class="fx-wave" style="animation-delay:-.7s;" d="M30 164 Q40 156 50 164" fill="none" stroke="#BFE9FF" stroke-width="2.5" stroke-linecap="round"></path>
          <path class="fx-wave" style="animation-delay:-1.4s;" d="M30 164 Q40 156 50 164" fill="none" stroke="#BFE9FF" stroke-width="2.5" stroke-linecap="round"></path>
        </g>
        """

    # face
    brows = ""
    if mood == "worried":
        brows = ('<line x1="105" y1="82" x2="114" y2="85" stroke="#3B2A20" stroke-width="2" stroke-linecap="round"></line>'
                 '<line x1="135" y1="82" x2="126" y2="85" stroke="#3B2A20" stroke-width="2" stroke-linecap="round"></line>')

    if mask:
        mouth = ('<path d="M101 97 Q120 93 139 97 L138 106 Q120 121 102 106 Z" fill="#FFFFFF" stroke="#C3CFD8" stroke-width="1.5"></path>'
                 '<line x1="109" y1="102" x2="131" y2="102" stroke="#E1E8ED" stroke-width="1.5"></line>'
                 '<line x1="101" y1="98" x2="96" y2="92" stroke="#C3CFD8" stroke-width="1.5"></line>'
                 '<line x1="139" y1="98" x2="144" y2="92" stroke="#C3CFD8" stroke-width="1.5"></line>')
    elif mood == "smile":
        mouth = '<path d="M111 98 Q120 108 129 98" fill="none" stroke="#7A3B2E" stroke-width="2.4" stroke-linecap="round"></path>'
    else:
        mouth = '<line x1="113" y1="100" x2="127" y2="100" stroke="#7A3B2E" stroke-width="2.4" stroke-linecap="round"></line>'

    puffs = ""
    if motion == "cough":
        puffs = (f'<circle class="fx-puff" cx="146" cy="100" r="5" fill="{haze_col}"></circle>'
                 f'<circle class="fx-puff" style="animation-delay:.12s;" cx="150" cy="106" r="4" fill="{haze_col}"></circle>'
                 f'<circle class="fx-puff" style="animation-delay:.24s;" cx="144" cy="108" r="3" fill="{haze_col}"></circle>')

    shirt = "#0EA5A4"
    pants = "#2B3A55"
    skin = "#F2C9A0"

    body = f"""
    <div class="fx-wrap" style="background:{sky_bg};">
      <svg viewBox="0 0 240 250" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{cat} air quality illustration">
        {sun_svg}
        {cloud_svg}
        <rect x="0" y="226" width="240" height="24" fill="rgba(0,0,0,.18)"></rect>
        <ellipse cx="120" cy="227" rx="40" ry="5" fill="rgba(0,0,0,.20)"></ellipse>
        {purifier_svg}
        <g class="fx-{motion}">
          <g class="fx-all">
            <g class="fx-legL">
              <line x1="112" y1="172" x2="112" y2="216" stroke="{pants}" stroke-width="11" stroke-linecap="round"></line>
              <ellipse cx="115" cy="221" rx="9" ry="4" fill="#1F2937"></ellipse>
            </g>
            <g class="fx-legR">
              <line x1="128" y1="172" x2="128" y2="216" stroke="{pants}" stroke-width="11" stroke-linecap="round"></line>
              <ellipse cx="131" cy="221" rx="9" ry="4" fill="#1F2937"></ellipse>
            </g>
            <rect x="100" y="112" width="40" height="66" rx="15" fill="{shirt}"></rect>
            <g class="fx-armL">
              <line x1="102" y1="122" x2="96" y2="160" stroke="{shirt}" stroke-width="9" stroke-linecap="round"></line>
              <circle cx="95" cy="163" r="5.5" fill="{skin}"></circle>
            </g>
            <g class="fx-armR">
              <line x1="138" y1="122" x2="144" y2="160" stroke="{shirt}" stroke-width="9" stroke-linecap="round"></line>
              <circle cx="145" cy="163" r="5.5" fill="{skin}"></circle>
            </g>
            <g class="fx-head">
              <circle cx="120" cy="88" r="22" fill="{skin}"></circle>
              <path d="M98 86 Q98 62 120 62 Q142 62 142 86 Q132 74 120 74 Q108 74 98 86 Z" fill="#3B2A20"></path>
              <circle cx="112" cy="90" r="2.3" fill="#222222"></circle>
              <circle cx="128" cy="90" r="2.3" fill="#222222"></circle>
              {brows}
              {mouth}
            </g>
            {puffs}
          </g>
        </g>
        {haze}
      </svg>
    </div>
    """

    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
        + FIGURE_CSS
        + "</style></head><body>"
        + body
        + "</body></html>"
    )


FIGURE_FRAME_HEIGHT = 346


def show_figure(cat):
    """st.html strips <svg>, so the animated figure is shown inside an iframe."""
    document = figure_html(cat)

    if hasattr(st, "iframe"):
        st.iframe(document, height=FIGURE_FRAME_HEIGHT)
    else:
        import streamlit.components.v1 as components
        components.html(document, height=FIGURE_FRAME_HEIGHT)


def category_panel(cat, heading=None):
    """Category card + advisory + animated figure, side by side."""

    colour = colors[cat]

    if heading:
        render_html(f"""
        <div style="text-align:center;margin:6px 0 10px;">
            <div style="font-size:20px;font-weight:800;color:#075985;">{heading}</div>
        </div>
        """)

    c1, c2, c3 = st.columns([1, 1.45, 1])

    with c1:
        render_html(f"""
        <div class="cp-card" style="border-left:6px solid {colour};">
            <div class="cp-icon">{category_icons[cat]}</div>
            <div class="cp-title" style="color:{colour};">{cat} Air Quality</div>
            <div class="cp-range" style="background:{colour};">{aqi_ranges[cat]}</div>
            <div class="cp-msg">{messages[cat]}</div>
        </div>
        """)

    with c2:
        items = "".join(
            f'<div class="cp-adv-item"><span class="i">{icon}</span><span>{text}</span></div>'
            for icon, text in advisories[cat]
        )
        render_html(f"""
        <div class="cp-card">
            <div class="cp-adv-title">🩺 Advisory</div>
            {items}
        </div>
        """)

    with c3:
        show_figure(cat)


# =====================================================
# 11. LIVE AIR-QUALITY DATA (Open-Meteo / CAMS, no API key needed)
# =====================================================

CITIES = {
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Kolkata": (22.5726, 88.3639),
    "Chennai": (13.0827, 80.2707),
    "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Ahmedabad": (23.0225, 72.5714),
    "Pune": (18.5204, 73.8567),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Patna": (25.5941, 85.1376),
    "Visakhapatnam": (17.6868, 83.2185),
}

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
HOURLY_VARS = [
    "pm2_5", "pm10", "nitrogen_dioxide",
    "sulphur_dioxide", "ozone", "carbon_monoxide",
]

# name, column, reference limit (µg/m³, CPCB NAAQS 24-hr; O3 and CO are 8-hr), main sources
POLLUTANTS = [
    ("PM2.5", "pm2_5", 60, "Vehicles, fuel & crop-residue burning, industry"),
    ("PM10", "pm10", 100, "Road & construction dust, vehicles"),
    ("NO₂", "nitrogen_dioxide", 80, "Vehicle exhaust, power plants"),
    ("SO₂", "sulphur_dioxide", 80, "Coal burning, industry"),
    ("O₃", "ozone", 100, "Sunlight reacting with vehicle & industry emissions"),
    ("CO", "carbon_monoxide", 2000, "Incomplete burning of fuel, traffic"),
]

BANDS = [
    (0, 50, "#00A65A"), (50, 100, "#75C928"), (100, 200, "#FFC400"),
    (200, 300, "#FF7900"), (300, 400, "#F00018"), (400, 500, "#8D1018"),
    (500, 10000, "#8D1018"),
]


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_air(lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARS),
        "current": "pm2_5",
        "past_days": 2,
        "forecast_days": 4,
        "timezone": "auto",
    }
    response = requests.get(AIR_URL, params=params, timeout=15)
    response.raise_for_status()
    return response.json()


def model_aqi(dataframe):
    """Predict AQI using the six pollutant inputs in the saved training order."""
    result = pd.Series(np.nan, index=dataframe.index, dtype=float)
    input_columns = {
        "PM2.5": "pm2_5", "PM10": "pm10", "NO2": "nitrogen_dioxide",
        "CO": "carbon_monoxide", "SO2": "sulphur_dioxide", "O3": "ozone",
    }
    model_data = pd.DataFrame(index=dataframe.index)
    for feature in model_features:
        model_data[feature] = pd.to_numeric(dataframe[input_columns[feature]], errors="coerce")
        if feature == "CO":
            # Training data stores CO in mg/m³; Open-Meteo provides µg/m³.
            model_data[feature] = model_data[feature] / 1000
    valid = model_data.notna().all(axis=1)
    if valid.any():
        predicted = model.predict(model_data.loc[valid, model_features])
        result.loc[valid] = np.clip(np.asarray(predicted, dtype=float).reshape(-1), 0, None)
    return result


# CPCB National AQI breakpoints for the six pollutants available from Open-Meteo.
# Concentration units: µg/m³ except CO, which is mg/m³.
# The final band is capped at AQI 500 because the displayed Indian AQI scale ends at 500.
CPCB_BREAKPOINTS = {
    "PM2.5": {
        "field": "pm2_5", "window": 24, "minimum": 16, "unit": "µg/m³",
        "ranges": [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200),
                   (90, 120, 200, 300), (120, 250, 300, 400)],
        "cap_at": 250,
    },
    "PM10": {
        "field": "pm10", "window": 24, "minimum": 16, "unit": "µg/m³",
        "ranges": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200),
                   (250, 350, 200, 300), (350, 430, 300, 400)],
        "cap_at": 430,
    },
    "NO₂": {
        "field": "nitrogen_dioxide", "window": 24, "minimum": 16, "unit": "µg/m³",
        "ranges": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200),
                   (180, 280, 200, 300), (280, 400, 300, 400)],
        "cap_at": 400,
    },
    "SO₂": {
        "field": "sulphur_dioxide", "window": 24, "minimum": 16, "unit": "µg/m³",
        "ranges": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200),
                   (380, 800, 200, 300), (800, 1600, 300, 400)],
        "cap_at": 1600,
    },
    "CO": {
        "field": "carbon_monoxide", "window": 8, "minimum": 8, "unit": "mg/m³",
        "ranges": [(0, 1, 0, 50), (1, 2, 50, 100), (2, 10, 100, 200),
                   (10, 17, 200, 300), (17, 34, 300, 400)],
        "cap_at": 34,
    },
    "O₃": {
        "field": "ozone", "window": 8, "minimum": 8, "unit": "µg/m³",
        "ranges": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200),
                   (168, 208, 200, 300), (208, 748, 300, 400)],
        "cap_at": 748,
    },
}


def cpcb_pollutant_subindex(concentration, pollutant):
    """Convert an averaged pollutant concentration to its CPCB breakpoint sub-index."""
    if pd.isna(concentration) or float(concentration) < 0:
        return None

    concentration = float(concentration)
    config = CPCB_BREAKPOINTS[pollutant]

    if concentration > config["cap_at"]:
        return 500.0

    for c_low, c_high, i_low, i_high in config["ranges"]:
        if c_low <= concentration <= c_high:
            return i_low + ((i_high - i_low) / (c_high - c_low)) * (concentration - c_low)

    return None


def cpcb_aqi_from_history(dataframe, end_idx):
    """Calculate a rolling CPCB-method AQI from hourly pollutant history.

    Uses up to 24 hourly values for PM2.5, PM10, NO2 and SO2 (at least 16 valid),
    and the latest 8 hourly values for CO and O3 (all 8 required here).
    """
    subindex_rows = []

    for pollutant, config in CPCB_BREAKPOINTS.items():
        window = dataframe.loc[:end_idx].tail(config["window"])
        values = pd.to_numeric(window[config["field"]], errors="coerce").dropna()
        valid_hours = int(values.size)

        if valid_hours < config["minimum"]:
            continue

        average = float(values.mean())
        # Open-Meteo returns CO in µg/m³; CPCB breakpoint values use mg/m³.
        if pollutant == "CO":
            average /= 1000.0

        sub_index = cpcb_pollutant_subindex(average, pollutant)
        if sub_index is not None:
            subindex_rows.append({
                "Pollutant": pollutant,
                "Rolling average": average,
                "Unit": config["unit"],
                "Valid hourly values": f"{valid_hours}/{config['window']}",
                "Sub-index": int(round(float(sub_index))),
            })

    has_particulate = any(row["Pollutant"] in ("PM2.5", "PM10") for row in subindex_rows)
    enough_pollutants = len(subindex_rows) >= 3 and has_particulate

    if not enough_pollutants:
        return {
            "aqi": None,
            "category": None,
            "subindices": subindex_rows,
            "message": (
                "Insufficient data for an overall CPCB-method AQI. At least three valid "
                "pollutant sub-indices are needed, including PM2.5 or PM10."
            ),
        }

    # CPCB overall AQI is the highest valid pollutant sub-index.
    aqi_value = int(max(row["Sub-index"] for row in subindex_rows))
    return {
        "aqi": aqi_value,
        "category": get_category(aqi_value),
        "subindices": subindex_rows,
        "message": None,
    }


def get_air_data(city, cpcb_only=False):
    """Fetch hourly data. cpcb_only skips the ML calculation for the Live CPCB page."""

    lat, lon = CITIES[city]

    try:
        raw = _fetch_air(lat, lon)

        df = pd.DataFrame(raw["hourly"])
        df["time"] = pd.to_datetime(df["time"])

        for column in HOURLY_VARS:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        try:
            now_time = pd.to_datetime(raw["current"]["time"])
        except Exception:
            offset = pd.Timedelta(seconds=int(raw.get("utc_offset_seconds", 0)))
            now_time = pd.Timestamp.utcnow().tz_localize(None) + offset

        now_hour = now_time.floor("h")
        required_api_columns = [
            "pm2_5", "pm10", "nitrogen_dioxide",
            "carbon_monoxide", "sulphur_dioxide", "ozone"
        ]
        if cpcb_only:
            available_now = df[required_api_columns].notna().any(axis=1)
            candidates = df.index[(df["time"] <= now_hour) & available_now]
        else:
            candidates = df.index[
                (df["time"] <= now_hour) & df[required_api_columns].notna().all(axis=1)
            ]

        if len(candidates) == 0:
            return None, "No pollutant data is available for this city at the latest hourly timestamp."

        now_idx = int(candidates.max())
        if cpcb_only:
            # Live page computes the CPCB-method result from rolling pollutant averages.
            df["aqi"] = np.nan
        else:
            df["aqi"] = model_aqi(df)

        return {
            "df": df,
            "now_idx": now_idx,
            "timezone": raw.get("timezone", ""),
        }, None

    except Exception as exc:
        return None, str(exc)


def city_picker(key):
    names = list(CITIES.keys())
    current = st.session_state.city if st.session_state.city in names else names[0]

    chosen = st.selectbox(
        "Select city",
        names,
        index=names.index(current),
        key=f"city_{key}"
    )
    st.session_state.city = chosen
    return chosen


def show_data_error(error):
    st.error(
        "Could not load live air-quality data right now. "
        "Please check your internet connection and try again."
    )
    st.caption(f"Details: {error}")


def refresh_button(key):
    if st.button("🔄 Refresh data", key=key):
        _fetch_air.clear()
        st.rerun()


def row_hours_ago(df, now_idx, hours):
    """The nearest valid AQI row at or before now - hours."""
    subset = df.loc[:now_idx - hours].dropna(subset=["aqi"])
    return None if subset.empty else subset.iloc[-1]


def style_axes(ax, ymax):
    ax.set_facecolor("#FFFFFF")
    for low, high, colour in BANDS:
        ax.axhspan(low, high, color=colour, alpha=0.09, linewidth=0)
    ax.set_ylim(0, max(ymax * 1.15, 120))
    ax.set_ylabel("AQI", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))


# =====================================================
# 12. HOME PAGE
# =====================================================

if page == "Home":

    render_html("""
<div style="text-align:center; padding:50px 0 24px 0;">
    <div style="font-size:17px; font-weight:700; letter-spacing:4px; color:#087E8B;">
        WELCOME TO
    </div>
    <h1 style="
        color:#075985;
        font-size:54px;
        font-weight:800;
        letter-spacing:-1.5px;
        margin:8px 0 10px 0;
    ">
        AirSense AI
    </h1>
    <p style="color:#31566B; font-size:18px; font-weight:600; margin-bottom:8px;">
        Predict the Air. Protect Your Future.
    </p>
    <p style="color:#31566B; font-size:15px; line-height:1.8; max-width:680px; margin:0 auto;">
        An AI-powered platform to estimate air quality using six major pollutants.<br>
        Explore your predicted AQI and understand what the result means.<br>
        Make informed choices with a clearer picture of the air around you.
    </p>
</div>
""")

    features = [
        ("🌿", "AQI Prediction",
         "Enter six pollutant values and get an estimated AQI with a category-wise advisory.",
         "Dashboard", "home_pred", "Predict AQI"),
        ("📡", "Live Air Quality Monitoring",
         "See how clean or polluted the air is in your city right now.",
         "Live", "home_live", "Monitor AQI"),
        ("🧪", "Pollution Level Analysis",
         "Compare PM2.5, PM10, NO₂, SO₂, O₃ and CO against safe limits.",
         "Pollution", "home_poll", "Analyse Pollution"),
        ("📈", "AQI Trend",
         "Compare the AQI a little while ago with the AQI right now.",
         "Trend", "home_trend", "View AQI Trend"),
        ("🔮", "Future AQI Prediction",
         "Know how the air quality is expected to change in the next 72 hours.",
         "Future", "home_future", "Predict Future AQI"),
        ("📜", "Prediction History",
         "Review and download all the predictions you have made.",
         "History", "home_history", "View History"),
    ]

    for start in range(0, len(features), 3):
        columns = st.columns(3)
        for col, (icon, title, desc, target, key, label) in zip(columns, features[start:start + 3]):
            with col:
                with st.container(border=True):
                    render_html(f"""
                    <div class="feat">
                        <div class="feat-icon">{icon}</div>
                        <div class="feat-title">{title}</div>
                        <div class="feat-desc">{desc}</div>
                    </div>
                    """)
                    st.button(
                        label,
                        key=key,
                        on_click=go,
                        args=(target,),
                        use_container_width=True
                    )

    # Small text-style link at the bottom centre of the home page.
    st.markdown("""
    <style>
    [class*="st-key-home_model_performance"] {
        position: fixed !important;
        left: 50% !important;
        transform: translateX(-50%) !important;
        bottom: 12px !important;
        z-index: 9999 !important;
        width: auto !important;
    }
    [class*="st-key-home_model_performance"] button {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #31566B !important;
        min-height: 0 !important;
        padding: 3px 8px !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        text-decoration: underline;
    }
    [class*="st-key-home_model_performance"] button:hover {
        color: #075985 !important;
        background: transparent !important;
    }
    </style>
    """, unsafe_allow_html=True)
    st.button(
        "Model Performance",
        key="home_model_performance",
        on_click=go,
        args=("Performance",)
    )

# =====================================================
# 13. AQI DASHBOARD  (AQI PREDICTION)
# =====================================================

elif page == "Dashboard":

    back_button()
    page_header("🌿 AQI PREDICTION", "Enter pollutant concentrations to estimate the Air Quality Index.")
    show_scene()

    if model is None:
        st.error("aqi_model.pkl not found. Keep it in the same folder as app.py.")
    elif len(model_features) != getattr(model, "n_features_in_", len(model_features)):
        st.error("The saved model and model_features.pkl do not match.")
    else:
        st.markdown("### Enter pollutant concentrations")
        st.write("Enter the concentrations using the units shown beside each pollutant.")
        input_labels = {
            "PM2.5": ("PM2.5 (µg/m³)", 0.0, 300.0, 85.0),
            "PM10": ("PM10 (µg/m³)", 0.0, 500.0, 150.0),
            "NO2": ("Nitrogen Dioxide – NO₂ (µg/m³)", 0.0, 300.0, 40.0),
            "CO": ("Carbon Monoxide – CO (mg/m³)", 0.0, 20.0, 1.0),
            "SO2": ("Sulphur Dioxide – SO₂ (µg/m³)", 0.0, 300.0, 20.0),
            "O3": ("Ozone – O₃ (µg/m³)", 0.0, 300.0, 60.0),
        }
        values = {}
        left, right = st.columns(2)
        for index, feature in enumerate(model_features):
            label, low, high, default = input_labels[feature]
            with (left if index % 2 == 0 else right):
                values[feature] = st.slider(label, min_value=low, max_value=high,
                                            value=default, step=1.0, key=f"input_{feature}")

        st.caption("The prediction uses all six pollutant values in the same feature order used during model training.")
        if st.button("PREDICT AQI", use_container_width=True):
            input_data = pd.DataFrame([[values[f] for f in model_features]], columns=model_features)
            prediction = float(model.predict(input_data)[0])
            predicted_category = get_category(prediction)
            result = {**values, "Predicted AQI": prediction, "Category": predicted_category}
            st.session_state.latest_prediction = result.copy()
            st.session_state.predicted_category = predicted_category
            st.session_state.history.append(result.copy())
            st.rerun()

        result = st.session_state.latest_prediction
        if result is not None:
            value = float(result["Predicted AQI"])
            cat = result["Category"]
            st.markdown("---")
            render_html(f"""
            <div style="text-align:center;padding:12px;background:#FFFDF5;border-radius:16px;">
                <div style="font-size:14px;font-weight:700;color:#527083;">PREDICTED AQI</div>
                <div style="font-size:54px;font-weight:800;color:{colors[cat]};">{value:.1f}</div>
                <div style="font-size:22px;font-weight:800;color:{colors[cat]};">{cat}</div>
            </div>
            """)
            render_html(gauge_html(value, colors[cat], "PREDICTED AQI"))
            category_panel(cat)
            st.markdown("### Pollutant values used")
            st.dataframe(pd.DataFrame([
                {"Pollutant": key,
                 "Concentration": result[key],
                 "Unit": "mg/m³" if key == "CO" else "µg/m³"}
                for key in model_features
            ]), use_container_width=True, hide_index=True)
        else:
            st.info("Enter the pollutant values and click PREDICT AQI to view your result.")

        st.markdown("---")
        st.markdown("### Model information")
        st.write("This Linear Regression model uses six pollutant features.")
        coef_table = pd.DataFrame({"Pollutant": model_features,
                                   "Coefficient": np.asarray(model.coef_).reshape(-1)})
        st.dataframe(coef_table, use_container_width=True, hide_index=True)
        st.metric("Intercept", f"{float(model.intercept_):.4f}")
        st.caption("This is a machine-learning estimate learned from the historical training dataset. It is not the official CPCB AQI calculation or a certified monitoring-station reading.")

# =====================================================
# 14. MODEL PERFORMANCE AND EVALUATION
# =====================================================

elif page == "Performance":

    back_button()
    page_header("📊 MODEL PERFORMANCE", "Evaluate the trained Linear Regression model on a held-out test set.")

    if model is None:
        st.error("The trained model file (aqi_model.pkl) is missing.")
    else:
        try:
            evaluation = load_evaluation_data()
        except Exception as exc:
            evaluation = None
            st.error(f"Could not evaluate the model: {exc}")

        if evaluation is None:
            st.warning("Keep city_day.csv in the same folder as app.py to display evaluation results.")
        else:
            metrics = evaluation["metrics"]
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE", f"{metrics['mae']:.2f}", help="Average absolute difference between actual and predicted AQI.")
            m2.metric("RMSE", f"{metrics['rmse']:.2f}", help="Penalises larger prediction errors more strongly.")
            m3.metric("R² Score", f"{metrics['r2']:.3f}", help="Proportion of test-set AQI variation explained by the model.")

            st.markdown("### Evaluation dataset")
            d1, d2, d3 = st.columns(3)
            d1.metric("Complete records", f"{evaluation['rows']:,}")
            d2.metric("Training records", f"{evaluation['train_rows']:,}")
            d3.metric("Testing records", f"{evaluation['test_rows']:,}")
            st.write("The evaluation recreates the notebook's preprocessing and 80:20 train-test split with `random_state=42`, then tests the saved six-feature Linear Regression model.")

            comparison = evaluation["comparison"]
            fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
            ax.scatter(comparison["Actual AQI"], comparison["Predicted AQI"], alpha=0.35, s=16)
            low = float(min(comparison.min().min(), comparison.max().min()))
            high = float(max(comparison.max().max(), comparison.min().max()))
            ax.plot([low, high], [low, high], "r--", label="Ideal prediction")
            ax.set_xlabel("Actual AQI")
            ax.set_ylabel("Predicted AQI")
            ax.set_title("Actual vs Predicted AQI — Test Set")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown("### How to interpret these metrics")
            st.write(f"On this test split, predictions differ from actual AQI by about {metrics['mae']:.1f} AQI points on average (MAE). RMSE is {metrics['rmse']:.1f}, and R² is {metrics['r2']:.3f}.")
            st.caption("These results are a reproducible random hold-out evaluation on the supplied historical dataset. They do not guarantee the same accuracy for new cities, future dates, or hourly CAMS data. AQI predictions are estimates, not official CPCB readings.")

# =====================================================
# 15. LIVE AIR QUALITY MONITORING
# =====================================================

elif page == "Live":

    back_button()
    page_header(
        "📡 LIVE AIR QUALITY MONITORING",
        "CPCB-method AQI estimate calculated from rolling pollutant averages."
    )

    city = city_picker("live")
    data, error = get_air_data(city, cpcb_only=True)

    if error:
        show_data_error(error)

    else:
        df = data["df"]
        now_idx = data["now_idx"]
        row = df.loc[now_idx]
        result = cpcb_aqi_from_history(df, now_idx)

        render_html(f"""
        <div style="text-align:center;color:#31566B;font-weight:600;">
            {city} &nbsp;•&nbsp; Latest available hourly data: {row['time'].strftime('%d %b %Y, %H:%M')} (local time)
        </div>
        """)

        if result["aqi"] is None:
            st.warning(result["message"])
            st.info(
                "CPCB-method AQI needs at least three valid pollutant sub-indices, "
                "including PM2.5 or PM10. Check again after more hourly data is available."
            )
        else:
            live_value = result["aqi"]
            live_cat = result["category"]
            render_html(gauge_html(live_value, colors[live_cat], "CPCB-METHOD ESTIMATE"))
            category_panel(live_cat, heading="Estimated AQI using CPCB breakpoints")

        st.markdown("### Pollutant sub-indices used")
        if result["subindices"]:
            subindex_table = pd.DataFrame(result["subindices"])
            st.dataframe(subindex_table, use_container_width=True, hide_index=True)
        else:
            st.caption("No pollutant currently has enough valid hourly data for its sub-index.")

        st.markdown("### Latest available pollutant concentrations")
        metric_columns = st.columns(len(POLLUTANTS))
        for column, (name, field, limit, _) in zip(metric_columns, POLLUTANTS):
            value = row[field]
            unit = "mg/m³" if name == "CO" else "µg/m³"
            display_value = float(value) / 1000.0 if name == "CO" and pd.notna(value) else value
            column.metric(
                f"{name} ({unit})",
                "n/a" if pd.isna(display_value) else f"{display_value:.2f}"
            )

        refresh_button("live_refresh")
        st.caption(
            "Method: CPCB pollutant breakpoints and the highest valid sub-index. "
            "PM2.5, PM10, NO₂ and SO₂ use rolling 24-hour averages (minimum 16 valid hourly values); "
            "CO and O₃ use rolling 8-hour averages (8 valid hourly values required by this app). "
            "Source data: Open-Meteo / CAMS model estimates, not ground-station measurements. "
            "Therefore this is an educational CPCB-method estimate, not an official CPCB AQI reading."
        )

# =====================================================
# 15. POLLUTION LEVEL ANALYSIS
# =====================================================

elif page == "Pollution":

    back_button()
    page_header(
        "🧪 POLLUTION LEVEL ANALYSIS",
        "How each pollutant compares with its safe limit right now."
    )

    city = city_picker("pollution")
    data, error = get_air_data(city) if model is not None else (None, "aqi_model.pkl not found.")

    if error:
        show_data_error(error)

    else:
        df = data["df"]
        row = df.loc[data["now_idx"]]

        records = []
        for name, field, limit, source in POLLUTANTS:
            level = row[field]
            if pd.isna(level):
                continue
            ratio = float(level) / limit
            if ratio <= 1:
                status = "Within limit"
            elif ratio <= 2:
                status = "Above limit"
            elif ratio <= 4:
                status = "High"
            else:
                status = "Very high"
            records.append({
                "Pollutant": name,
                "Level (µg/m³)": round(float(level), 1),
                "Safe limit (µg/m³)": limit,
                "Times the limit": round(ratio, 2),
                "Status": status,
                "Main sources": source,
            })

        if not records:
            st.warning("No pollutant data is available for this city right now.")

        else:
            table = pd.DataFrame(records)
            worst = table.sort_values("Times the limit", ascending=False).iloc[0]
            over = int((table["Times the limit"] > 1).sum())

            render_html(f"""
            <div style="max-width:900px;margin:6px auto 16px;background:rgba(255,255,255,.93);
                border:1px solid #D7E5EE;border-left:6px solid #087E8B;border-radius:18px;
                padding:18px 24px;text-align:center;box-shadow:0 8px 22px rgba(20,43,69,.08);">
                <div style="font-size:13px;font-weight:700;color:#527083;letter-spacing:1px;">
                    {city.upper()} • {row['time'].strftime('%d %b, %H:%M')} LOCAL TIME
                </div>
                <div style="font-size:22px;font-weight:800;color:#075985;margin-top:6px;">
                    {over} of {len(table)} pollutants are above their safe limit
                </div>
                <div style="font-size:15px;color:#29465B;margin-top:6px;">
                    Highest relative to its limit: <strong>{worst['Pollutant']}</strong>
                    ({worst['Times the limit']:.1f}× the limit) — {worst['Main sources'].lower()}.
                </div>
            </div>
            """)

            status_colours = {
                "Within limit": "#00A65A",
                "Above limit": "#FFC400",
                "High": "#FF7900",
                "Very high": "#F00018",
            }

            fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")

            ordered = table.iloc[::-1]
            percent = ordered["Times the limit"] * 100
            ax.barh(
                ordered["Pollutant"],
                percent,
                color=[status_colours[s] for s in ordered["Status"]],
                height=0.58
            )
            ax.axvline(100, color="#334155", linestyle="--", linewidth=1.4)
            ax.text(100, len(ordered) - 0.35, " safe limit", color="#334155", fontsize=9, va="bottom")

            for position, value in enumerate(percent):
                ax.text(value + max(percent.max() * 0.015, 1), position, f"{value:.0f}%",
                        va="center", fontsize=9, color="#334155")

            ax.set_xlim(0, max(percent.max() * 1.15, 130))
            ax.set_xlabel("Level as % of the safe limit", fontsize=11, fontweight="bold")
            ax.set_title("Pollutant levels vs safe limits", fontsize=13, fontweight="bold", color="#075985", pad=12)
            ax.grid(True, axis="x", linestyle="--", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#CBD5E1")
            ax.spines["bottom"].set_color("#CBD5E1")
            ax.tick_params(colors="#334155")
            fig.tight_layout(pad=2)

            with st.container(border=True):
                st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.dataframe(table, use_container_width=True, hide_index=True)

            st.caption(
                "Safe limits follow the CPCB National Ambient Air Quality Standards "
                "(24-hour limits for PM2.5, PM10, NO₂ and SO₂; 8-hour limits for O₃ and CO). "
                "Data: Open-Meteo / CAMS model estimates. The AQI estimate uses all six pollutant inputs."
            )

        refresh_button("pollution_refresh")

# =====================================================
# 16. AQI TREND
# =====================================================

elif page == "Trend":

    back_button()
    page_header(
        "📈 AQI TREND",
        "How the air quality has changed: a little while ago vs right now."
    )

    city = city_picker("trend")
    data, error = get_air_data(city) if model is not None else (None, "aqi_model.pkl not found.")

    if error:
        show_data_error(error)

    else:
        df = data["df"]
        now_idx = data["now_idx"]
        now_row = df.loc[now_idx]
        now_value = float(now_row["aqi"])
        now_cat = get_category(now_value)

        hours = st.radio(
            "Compare the current AQI with:",
            [1, 3, 6, 12, 24],
            index=1,
            format_func=lambda h: f"{h} hour{'s' if h > 1 else ''} ago",
            horizontal=True,
            key="trend_hours"
        )

        earlier_row = row_hours_ago(df, now_idx, hours)

        if earlier_row is None:
            st.warning("Not enough earlier data is available for this comparison.")

        else:
            earlier_value = float(earlier_row["aqi"])
            earlier_cat = get_category(earlier_value)
            diff = now_value - earlier_value
            pct = (diff / earlier_value * 100) if earlier_value else 0.0

            if diff > 5:
                verdict, verdict_colour, arrow = "Air quality is getting worse", "#DC2626", "▲"
            elif diff < -5:
                verdict, verdict_colour, arrow = "Air quality is improving", "#00A65A", "▼"
            else:
                verdict, verdict_colour, arrow = "Air quality is about the same", "#64748B", "■"

            render_html(f"""
            <div style="display:flex;flex-wrap:wrap;gap:16px;align-items:stretch;justify-content:center;margin:8px 0 18px;">
                <div style="flex:1 1 220px;max-width:300px;background:rgba(255,255,255,.93);border:1px solid #D7E5EE;
                    border-top:6px solid {colors[earlier_cat]};border-radius:18px;padding:18px;text-align:center;
                    box-shadow:0 8px 22px rgba(20,43,69,.08);">
                    <div style="font-size:13px;font-weight:700;color:#527083;">{hours} HOUR{'S' if hours > 1 else ''} AGO</div>
                    <div style="font-size:12px;color:#64748B;">{earlier_row['time'].strftime('%d %b, %H:%M')}</div>
                    <div style="font-size:46px;font-weight:800;color:#123047;line-height:1.2;">{earlier_value:.0f}</div>
                    <div style="font-weight:800;color:{colors[earlier_cat]};">{earlier_cat}</div>
                </div>
                <div style="flex:0 0 150px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;">
                    <div style="font-size:34px;font-weight:800;color:{verdict_colour};">{arrow} {diff:+.0f}</div>
                    <div style="font-size:13px;font-weight:700;color:{verdict_colour};">{pct:+.1f}%</div>
                    <div style="font-size:13px;color:#29465B;margin-top:4px;">{verdict}</div>
                </div>
                <div style="flex:1 1 220px;max-width:300px;background:rgba(255,255,255,.93);border:1px solid #D7E5EE;
                    border-top:6px solid {colors[now_cat]};border-radius:18px;padding:18px;text-align:center;
                    box-shadow:0 8px 22px rgba(20,43,69,.08);">
                    <div style="font-size:13px;font-weight:700;color:#527083;">NOW</div>
                    <div style="font-size:12px;color:#64748B;">{now_row['time'].strftime('%d %b, %H:%M')}</div>
                    <div style="font-size:46px;font-weight:800;color:#123047;line-height:1.2;">{now_value:.0f}</div>
                    <div style="font-weight:800;color:{colors[now_cat]};">{now_cat}</div>
                </div>
            </div>
            """)

        # last 24 hours chart
        past = df.loc[max(now_idx - 24, 0):now_idx].dropna(subset=["aqi"])

        if not past.empty:
            fig, ax = plt.subplots(figsize=(11, 4.4), dpi=120)
            fig.patch.set_facecolor("#FFFFFF")
            style_axes(ax, float(past["aqi"].max()))

            ax.plot(past["time"], past["aqi"], color="#075985", linewidth=3, marker="o", markersize=3.5)
            ax.scatter([now_row["time"]], [now_value], s=110, color=colors[now_cat], edgecolor="#FFFFFF", zorder=5)
            ax.annotate(f"Now: {now_value:.0f}", (now_row["time"], now_value),
                        textcoords="offset points", xytext=(-8, 12), ha="right",
                        fontsize=10, fontweight="bold", color="#075985")

            if earlier_row is not None:
                ax.scatter([earlier_row["time"]], [earlier_value], s=110, color="#94A3B8", edgecolor="#FFFFFF", zorder=5)
                ax.annotate(f"{hours}h ago: {earlier_value:.0f}", (earlier_row["time"], earlier_value),
                            textcoords="offset points", xytext=(8, 12), ha="left",
                            fontsize=10, fontweight="bold", color="#475569")

            ax.set_title(f"AQI over the last 24 hours — {city}", fontsize=13, fontweight="bold", color="#075985", pad=12)
            fig.tight_layout(pad=2)

            with st.container(border=True):
                st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            s1, s2, s3 = st.columns(3)
            s1.metric("24-hour average", f"{past['aqi'].mean():.0f}")
            s2.metric("Best (lowest) AQI", f"{past['aqi'].min():.0f}")
            s3.metric("Worst (highest) AQI", f"{past['aqi'].max():.0f}")

        refresh_button("trend_refresh")
        st.caption(
             "AQI is estimated from six hourly pollutant values (Open-Meteo / CAMS estimates) using your trained model. "
            "Times are local to the selected city."
        )

# =====================================================
# 17. FUTURE AQI PREDICTION
# =====================================================

elif page == "Future":

    back_button()
    page_header(
        "🔮 FUTURE AQI PREDICTION",
        "Expected air quality for the next 72 hours."
    )

    city = city_picker("future")
    data, error = get_air_data(city) if model is not None else (None, "aqi_model.pkl not found.")

    if error:
        show_data_error(error)

    else:
        df = data["df"]
        now_idx = data["now_idx"]
        now_row = df.loc[now_idx]
        now_value = float(now_row["aqi"])

        future = df.loc[now_idx + 1:now_idx + 72].dropna(subset=["aqi"])

        if future.empty:
            st.warning("No forecast data is available for this city right now.")

        else:
            next24 = future.iloc[:24]
            peak = next24.loc[next24["aqi"].idxmax()]
            best = next24.loc[next24["aqi"].idxmin()]
            avg24 = float(next24["aqi"].mean())

            f1, f2, f3 = st.columns(3)
            f1.metric("Expected average (next 24h)", f"{avg24:.0f}", f"{avg24 - now_value:+.0f} vs now", delta_color="inverse")
            f2.metric("Peak AQI", f"{peak['aqi']:.0f}", peak["time"].strftime("%d %b, %H:%M"), delta_color="off")
            f3.metric("Cleanest hour", f"{best['aqi']:.0f}", best["time"].strftime("%d %b, %H:%M"), delta_color="off")

            # chart: a little history + the forecast
            recent = df.loc[max(now_idx - 12, 0):now_idx].dropna(subset=["aqi"])

            fig, ax = plt.subplots(figsize=(11, 4.6), dpi=120)
            fig.patch.set_facecolor("#FFFFFF")
            style_axes(ax, float(max(future["aqi"].max(), recent["aqi"].max() if not recent.empty else 0)))

            if not recent.empty:
                ax.plot(recent["time"], recent["aqi"], color="#64748B", linewidth=2.6, label="Recent")

            connect = pd.concat([df.loc[[now_idx]], future])
            ax.plot(connect["time"], connect["aqi"], color="#0EA5A4", linewidth=3, linestyle="--",
                    marker="o", markersize=2.8, markevery=3, label="Forecast")
            ax.axvline(now_row["time"], color="#334155", linestyle=":", linewidth=1.4)
            ax.text(now_row["time"], ax.get_ylim()[1] * 0.97, " now", fontsize=9, color="#334155", va="top")
            ax.scatter([peak["time"]], [peak["aqi"]], s=90, color="#DC2626", edgecolor="#FFFFFF", zorder=5)
            ax.scatter([best["time"]], [best["aqi"]], s=90, color="#00A65A", edgecolor="#FFFFFF", zorder=5)
            ax.set_title(f"Forecast AQI — {city}", fontsize=13, fontweight="bold", color="#075985", pad=12)
            ax.legend(frameon=False, loc="upper left")
            fig.tight_layout(pad=2)

            with st.container(border=True):
                st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # day-wise summary (the next three days)
            today = now_row["time"].date()
            future_days = future.assign(day=future["time"].dt.date)
            future_days = future_days[future_days["day"] > today]

            if not future_days.empty:
                st.markdown("### Day-wise outlook")
                summary = future_days.groupby("day")["aqi"].agg(["mean", "max", "min"]).head(3)
                day_columns = st.columns(len(summary))
                for column, (day, values) in zip(day_columns, summary.iterrows()):
                    day_cat = get_category(values["mean"])
                    with column:
                        render_html(f"""
                        <div style="background:rgba(255,255,255,.93);border:1px solid #D7E5EE;
                            border-top:6px solid {colors[day_cat]};border-radius:18px;padding:16px;text-align:center;
                            box-shadow:0 8px 22px rgba(20,43,69,.08);">
                            <div style="font-size:13px;font-weight:700;color:#527083;">{pd.Timestamp(day).strftime('%A, %d %b').upper()}</div>
                            <div style="font-size:40px;font-weight:800;color:#123047;line-height:1.25;">{values['mean']:.0f}</div>
                            <div style="font-weight:800;color:{colors[day_cat]};">{day_cat}</div>
                            <div style="font-size:12px;color:#64748B;margin-top:6px;">
                                Low {values['min']:.0f} &nbsp;•&nbsp; High {values['max']:.0f}
                            </div>
                        </div>
                        """)

            # advisory for what to expect over the next 24 hours
            expected_cat = get_category(avg24)
            st.markdown("---")
            category_panel(expected_cat, heading="Planning ahead: what to expect in the next 24 hours")

        refresh_button("future_refresh")
        st.caption(
             "Forecast: Open-Meteo / CAMS pollutant forecasts converted to estimated AQI using your trained model. "
            "Forecasts are estimates and can change as new data arrives."
        )

# =====================================================
# 18. PREDICTION HISTORY
# =====================================================

elif page == "History":

    back_button()

    render_html("""
    <div class="main-title">
        PREDICTION HISTORY
    </div>

    <div class="subtitle">
        Review Your Previous Predictions
    </div>
    """)

    show_scene()

    if not st.session_state.history:

        st.info("No prediction history available yet.")

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "DOWNLOAD PREDICTION HISTORY",
            data=csv_data,
            file_name="AQI_History.csv",
            mime="text/csv"
        )

        if st.button("CLEAR HISTORY"):

            st.session_state.history = []

            st.session_state.latest_prediction = None

            st.session_state.predicted_category = None

            st.rerun()
