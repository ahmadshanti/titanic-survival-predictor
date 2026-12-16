import math
import random

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")


@st.cache_resource
def load_model():
    # Load the saved, already-trained pipeline (no retraining)
    return joblib.load("model.joblib")


model = load_model()


def html(block):
    # Streamlit treats indented lines as code blocks, so flatten the HTML first
    st.markdown("".join(line.strip() for line in block.splitlines()), unsafe_allow_html=True)


# ---------------------------------------------------------------- page style
html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;700&family=Inter:wght@400;500;600&display=swap');
:root { --gold:#d9ad55; --gold-2:#f3d48a; --ink:#e9eef5; --muted:#93a7bd; }
[data-testid="stAppViewContainer"] {
  background: radial-gradient(1200px 600px at 50% -10%, #12345a 0%, #071527 45%, #02070f 100%);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { display: none !important; }
.block-container { max-width: 980px; padding-top: 1.2rem; padding-bottom: 3rem; }
html, body, [class*="css"], p, label, span, div { font-family: 'Inter', sans-serif; }

.hero { border-radius: 22px; overflow: hidden; border: 1px solid rgba(217,173,85,.28);
  box-shadow: 0 30px 80px rgba(0,0,0,.55), inset 0 0 0 1px rgba(255,255,255,.03); margin-bottom: 1.4rem; }
.hero svg { display: block; width: 100%; height: auto; }

.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 0 0 1.4rem 0; }
.stat { background: linear-gradient(180deg, rgba(255,255,255,.05), rgba(255,255,255,.015));
  border: 1px solid rgba(217,173,85,.18); border-radius: 16px; padding: 16px 18px; text-align: center; }
.stat b { display: block; font-family: 'Cinzel', serif; font-size: 1.7rem; color: var(--gold-2); letter-spacing: .04em; }
.stat span { color: var(--muted); font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; }

[data-testid="stForm"] {
  background: linear-gradient(160deg, rgba(20,48,80,.55), rgba(6,18,33,.75));
  border: 1px solid rgba(217,173,85,.35) !important; border-radius: 22px; padding: 28px 30px 26px;
  box-shadow: 0 20px 60px rgba(0,0,0,.45); backdrop-filter: blur(10px); position: relative;
}
.ticket-head { display: flex; justify-content: space-between; align-items: center;
  border-bottom: 1px dashed rgba(217,173,85,.45); padding-bottom: 14px; margin-bottom: 6px; }
.ticket-head .t1 { font-family: 'Cinzel', serif; color: var(--gold-2); font-size: 1.25rem; letter-spacing: .18em; }
.ticket-head .t2 { color: var(--muted); font-size: .75rem; letter-spacing: .22em; text-transform: uppercase; text-align: right; }

[data-testid="stWidgetLabel"] p { color: #c4d2e2 !important; font-size: .74rem !important; letter-spacing: .16em;
  text-transform: uppercase; font-weight: 600; }
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input, [data-testid="stNumberInput"] > div > div {
  background: rgba(3,12,24,.65) !important; border-color: rgba(147,167,189,.25) !important; color: var(--ink) !important; }
[data-testid="stNumberInput"] button { background: rgba(217,173,85,.10) !important; color: var(--gold-2) !important; }

[data-testid="stFormSubmitButton"] button {
  background: linear-gradient(135deg, #f6dc94 0%, #d9ad55 45%, #a8792a 100%) !important;
  color: #1b1306 !important; border: none !important; height: 54px; border-radius: 14px !important;
  font-family: 'Cinzel', serif !important; font-weight: 700; letter-spacing: .28em; font-size: 1.02rem;
  box-shadow: 0 10px 30px rgba(217,173,85,.25); transition: transform .15s ease, box-shadow .2s ease; margin-top: 8px;
}
[data-testid="stFormSubmitButton"] button p { font-family: 'Cinzel', serif !important; font-weight: 700; letter-spacing: .28em; }
[data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px); box-shadow: 0 16px 40px rgba(217,173,85,.38); }

.result { margin-top: 1.6rem; border-radius: 22px; padding: 26px 30px; display: flex; gap: 28px; align-items: center;
  animation: rise .6s cubic-bezier(.2,.8,.2,1); position: relative; overflow: hidden; }
.result.ok  { background: linear-gradient(135deg, rgba(36,120,104,.35), rgba(8,30,40,.85)); border: 1px solid rgba(79,209,165,.45);
  box-shadow: 0 0 60px rgba(79,209,165,.15); }
.result.bad { background: linear-gradient(135deg, rgba(140,36,48,.38), rgba(30,8,14,.88)); border: 1px solid rgba(255,107,107,.42);
  box-shadow: 0 0 60px rgba(255,107,107,.13); }
.result .kicker { font-size: .72rem; letter-spacing: .3em; text-transform: uppercase; color: var(--muted); }
.result h2 { font-family: 'Cinzel', serif; font-size: 2.3rem; margin: .15rem 0 .35rem 0; letter-spacing: .06em; padding: 0; }
.result.ok h2 { color: #7ff0c9; } .result.bad h2 { color: #ff8f8f; }
.result p { color: #c9d6e4; margin: 0; font-size: .98rem; line-height: 1.55; }
.ring-bg { stroke: rgba(255,255,255,.08); }
.ring { transform: rotate(-90deg); transform-origin: 70px 70px; animation: fill 1.2s ease-out both; }
@keyframes fill { from { stroke-dashoffset: 351.86; } }
@keyframes rise { from { opacity: 0; transform: translateY(16px); } to { opacity: 1; transform: none; } }

.foot { text-align: center; color: #5f7590; font-size: .78rem; letter-spacing: .14em; margin-top: 2.2rem; text-transform: uppercase; }

@media (max-width: 640px) { .stats { grid-template-columns: 1fr; } .result { flex-direction: column; text-align: center; } }
</style>
""")


# ---------------------------------------------------------------- hero scene
def wave_path(y, amp, period, width=2400, bottom=460):
    seg = f"q {period / 4} {-amp} {period / 2} 0 t {period / 2} 0 " * int(width / period)
    return f"M0 {y} {seg} V {bottom} H 0 Z"


def stars_svg(n=90):
    rnd = random.Random(7)
    out = []
    for _ in range(n):
        x, y = rnd.uniform(0, 1200), rnd.uniform(0, 330)
        r = rnd.choice([0.6, 0.8, 1.0, 1.3])
        d = rnd.uniform(0, 4)
        out.append(f'<circle class="star" cx="{x:.0f}" cy="{y:.0f}" r="{r}" style="animation-delay:{d:.1f}s"/>')
    return "".join(out)


def funnel(cx):
    # Funnels rake backwards (towards the stern, on the left)
    body = f'<polygon points="{cx-14},292 {cx+14},292 {cx+4},205 {cx-24},205" fill="url(#funnel)"/>'
    band = f'<polygon points="{cx-22.4},219 {cx+5.6},219 {cx+4},205 {cx-24},205" fill="#0b0b0d"/>'
    return body + band


def smoke(cx):
    puffs = []
    for i in range(6):
        r = 8 + (i % 3) * 3
        puffs.append(f'<circle class="puff" cx="{cx-10}" cy="203" r="{r}" style="animation-delay:{i * 1.05:.2f}s"/>')
    return "".join(puffs)


def portholes():
    rnd = random.Random(3)
    out = []
    for row_y in (344, 355):
        for x in range(330, 846, 11):
            if rnd.random() < 0.82:
                out.append(f'<rect class="win" x="{x}" y="{row_y}" width="3.2" height="2.4" rx="1" '
                           f'style="animation-delay:{rnd.uniform(0, 6):.1f}s"/>')
    for x in range(372, 780, 9):
        if rnd.random() < 0.7:
            out.append(f'<rect class="win" x="{x}" y="315" width="3" height="4" rx=".8" '
                       f'style="animation-delay:{rnd.uniform(0, 6):.1f}s"/>')
    return "".join(out)


FUNNELS = [690, 610, 530, 450]   # bow -> stern; the 4th (aft) funnel was a dummy, so no smoke

hero = f"""
<div class="hero">
<svg viewBox="0 0 1200 460" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid slice">
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#020814"/><stop offset=".55" stop-color="#0a2341"/><stop offset="1" stop-color="#1a4a73"/>
</linearGradient>
<linearGradient id="sea" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#0c2c4d"/><stop offset="1" stop-color="#01060d"/>
</linearGradient>
<linearGradient id="funnel" x1="0" y1="0" x2="1" y2="0">
<stop offset="0" stop-color="#9c6a1f"/><stop offset=".45" stop-color="#e3aa4a"/><stop offset="1" stop-color="#8f5f19"/>
</linearGradient>
<linearGradient id="ice" x1="0" y1="0" x2="0" y2="1">
<stop offset="0" stop-color="#f4fbff"/><stop offset="1" stop-color="#8db6d6"/>
</linearGradient>
<radialGradient id="moonglow"><stop offset="0" stop-color="#fff6d8" stop-opacity=".55"/><stop offset="1" stop-color="#fff6d8" stop-opacity="0"/></radialGradient>
<radialGradient id="vignette" cx=".5" cy=".45" r=".75"><stop offset=".6" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".55"/></radialGradient>
<filter id="blur"><feGaussianBlur stdDeviation="2.2"/></filter>
</defs>
<style>
.star {{ fill:#fff; animation: tw 4s ease-in-out infinite; }}
@keyframes tw {{ 0%,100% {{ opacity:.25 }} 50% {{ opacity:1 }} }}
.puff {{ fill:#8a939e; opacity:0; filter:url(#blur); transform-box:fill-box; transform-origin:center; animation: smoke 6.3s ease-out infinite; }}
@keyframes smoke {{ 0% {{ opacity:0; transform:translate(0,0) scale(.5) }} 12% {{ opacity:.7 }}
 100% {{ opacity:0; transform:translate(-170px,-58px) scale(3.8) }} }}
.ship {{ transform-box:fill-box; transform-origin:50% 100%; animation: bob 5s ease-in-out infinite; }}
@keyframes bob {{ 0%,100% {{ transform:translateY(0) rotate(0deg) }} 50% {{ transform:translateY(2.5px) rotate(-.35deg) }} }}
.win {{ fill:#ffd27a; animation: flick 7s ease-in-out infinite; }}
@keyframes flick {{ 0%,100% {{ opacity:.95 }} 45% {{ opacity:.55 }} 50% {{ opacity:1 }} }}
.w1 {{ animation: drift 22s linear infinite; }} .w2 {{ animation: drift 14s linear infinite; }} .w3 {{ animation: drift 9s linear infinite; }}
@keyframes drift {{ from {{ transform:translateX(0) }} to {{ transform:translateX(-1200px) }} }}
.shimmer {{ fill:#fff3cf; animation: shim 3s ease-in-out infinite; }}
@keyframes shim {{ 0%,100% {{ opacity:.12 }} 50% {{ opacity:.45 }} }}
</style>

<rect width="1200" height="460" fill="url(#sky)"/>
{stars_svg()}
<circle cx="1080" cy="82" r="95" fill="url(#moonglow)"/>
<circle cx="1080" cy="82" r="30" fill="#f7f1da"/>
<circle cx="1070" cy="75" r="5" fill="#e4dcbf" opacity=".7"/><circle cx="1090" cy="92" r="3.5" fill="#e4dcbf" opacity=".6"/>

<text x="600" y="62" text-anchor="middle" font-family="Cinzel, serif" font-size="17" letter-spacing="9" fill="#d9ad55">R.M.S. TITANIC</text>
<text x="600" y="114" text-anchor="middle" font-family="Cinzel, serif" font-size="50" font-weight="700" fill="#f4efe2" letter-spacing="3">Survival Predictor</text>
<text x="600" y="146" text-anchor="middle" font-family="Inter, sans-serif" font-size="15" fill="#9fb3c8" letter-spacing="2">15 APRIL 1912  ·  WOULD YOU HAVE REACHED THE LIFEBOATS?</text>

<polygon points="975,372 1190,372 1165,440 1005,452" fill="#9cc3e0" opacity=".16"/>
<polygon points="988,372 1028,331 1052,340 1084,294 1108,322 1131,309 1176,372" fill="url(#ice)"/>
<polygon points="1084,294 1108,322 1094,372 1060,372" fill="#ffffff" opacity=".35"/>

<g class="ship">
{"".join(smoke(cx) for cx in FUNNELS[:3])}
<line x1="360" y1="330" x2="360" y2="180" stroke="#c9c2b0" stroke-width="2"/>
<line x1="790" y1="330" x2="790" y2="175" stroke="#c9c2b0" stroke-width="2"/>
<line x1="360" y1="182" x2="790" y2="177" stroke="#8b8576" stroke-width=".8"/>
<line x1="790" y1="176" x2="868" y2="330" stroke="#8b8576" stroke-width=".8"/>
<line x1="360" y1="181" x2="302" y2="330" stroke="#8b8576" stroke-width=".8"/>
<rect x="785" y="226" width="10" height="7" fill="#c9c2b0"/>
{"".join(funnel(cx) for cx in FUNNELS)}
<rect x="400" y="292" width="360" height="14" fill="#ddd6c4"/>
<rect x="360" y="306" width="430" height="24" fill="#ece6d6"/>
{"".join(f'<rect x="{x}" y="287" width="15" height="5" rx="2" fill="#f6f2e6"/>' for x in range(410, 750, 26))}
<path d="M300 330 L870 330 L856 372 L325 372 Q302 362 300 330 Z" fill="#0d0f13"/>
<line x1="302" y1="336" x2="867" y2="336" stroke="#c9a24a" stroke-width="1.4"/>
{portholes()}
</g>

<rect x="0" y="372" width="1200" height="88" fill="url(#sea)"/>
<g opacity=".18">{"".join(f'<rect x="{x}" y="{378 + (x % 3) * 6}" width="2" height="{10 + x % 9}" fill="#ffd27a"/>' for x in range(340, 840, 23))}</g>
{"".join(f'<ellipse class="shimmer" cx="1080" cy="{y}" rx="{w}" ry="1.6" style="animation-delay:{i * .4:.1f}s"/>' for i, (y, w) in enumerate([(384, 38), (396, 30), (409, 44), (423, 26), (437, 36)]))}
<g class="w1"><path d="{wave_path(372, 3, 200)}" fill="#0e3256" opacity=".85"/></g>
<g class="w2"><path d="{wave_path(394, 4, 240)}" fill="#09243f" opacity=".9"/></g>
<g class="w3"><path d="{wave_path(420, 6, 300)}" fill="#04162a"/></g>
<rect width="1200" height="460" fill="url(#vignette)"/>
</svg>
</div>
"""
html(hero)

html("""
<div class="stats">
<div class="stat"><b>891</b><span>Passengers in dataset</span></div>
<div class="stat"><b>80%</b><span>Test accuracy</span></div>
<div class="stat"><b>38%</b><span>Actually survived</span></div>
</div>
""")

# ---------------------------------------------------------------- the form
with st.form("passenger_form", border=False):
    html("""
    <div class="ticket-head">
    <div class="t1">🎫 BOARDING PASS</div>
    <div class="t2">Southampton → New York<br>Maiden voyage · April 1912</div>
    </div>
    """)
    col1, col2 = st.columns(2, gap="large")

    with col1:
        pclass = st.selectbox("Ticket class", options=[1, 2, 3],
                              format_func=lambda c: {1: "1st Class · Upper", 2: "2nd Class · Middle", 3: "3rd Class · Lower"}[c])
        sex = st.radio("Sex", options=["male", "female"], horizontal=True, format_func=str.capitalize)
        age = st.number_input("Age (years)", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        embarked = st.selectbox("Port of embarkation", options=["S", "C", "Q"],
                                format_func=lambda p: {"S": "Southampton, England", "C": "Cherbourg, France", "Q": "Queenstown, Ireland"}[p])

    with col2:
        sibsp = st.number_input("Siblings / spouses aboard", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("Parents / children aboard", min_value=0, max_value=10, value=0, step=1)
        fare = st.number_input("Ticket fare (£)", min_value=0.0, max_value=600.0, value=15.0, step=1.0)

    submitted = st.form_submit_button("Predict", width="stretch")


# ---------------------------------------------------------------- the result
if submitted:
    # Same column names as the training data; the pipeline does all preprocessing
    passenger = pd.DataFrame([{
        "Pclass": pclass, "Age": age, "SibSp": sibsp, "Parch": parch,
        "Fare": fare, "Sex": sex, "Embarked": embarked,
    }])

    prediction = model.predict(passenger)[0]
    probability = float(model.predict_proba(passenger)[0][1])

    circumference = 2 * math.pi * 56
    offset = circumference * (1 - probability)
    ok = prediction == 1
    color = "#4fd1a5" if ok else "#ff6b6b"
    title = "Survived" if ok else "Did not survive"
    line = ("Passengers with this profile were very likely to find a seat on the lifeboats."
            if ok else "Passengers with this profile were unlikely to reach the lifeboats.")

    html(f"""
    <div class="result {'ok' if ok else 'bad'}">
    <svg width="140" height="140" viewBox="0 0 140 140">
    <circle class="ring-bg" cx="70" cy="70" r="56" fill="none" stroke-width="11"/>
    <circle class="ring" cx="70" cy="70" r="56" fill="none" stroke="{color}" stroke-width="11" stroke-linecap="round"
    stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}"/>
    <text x="70" y="68" text-anchor="middle" font-family="Cinzel, serif" font-size="30" font-weight="700" fill="#f4efe2">{probability:.0%}</text>
    <text x="70" y="90" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" letter-spacing="2" fill="#93a7bd">SURVIVAL</text>
    </svg>
    <div>
    <div class="kicker">Model prediction</div>
    <h2>{'✅' if ok else '❌'} {title}</h2>
    <p>{line}</p>
    </div>
    </div>
    """)

    with st.expander("Data sent to the model"):
        st.dataframe(passenger, hide_index=True, width="stretch")

html('<div class="foot">Logistic Regression · Titanic dataset (Kaggle) · Fundamentals of AI · An-Najah National University</div>')