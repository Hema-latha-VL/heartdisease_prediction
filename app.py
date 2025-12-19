import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px

# ---------- CONFIG ----------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="wide",   # wide layout = less vertical scrolling
)

# ---------- GLOBAL STYLE ----------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top, #0f172a, #020617 55%);
        color: #f9fafb;
        font-family: "Segoe UI", system-ui, sans-serif;
    }
    .main-block {
        max-width: 1300px;
        margin: 0 auto;
        padding-bottom: 1.5rem;
    }
    .big-title {
        font-size: 40px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.7rem;
    }
    .section-title {
        font-size: 22px !important;
        font-weight: 700 !important;
        margin-top: 0.5rem;
        margin-bottom: 0.4rem;
    }
    .card {
        padding: 1.2rem 1.3rem;
        border-radius: 0.9rem;
        background-color: rgba(15,23,42,0.95);
        border: 1px solid #4b5563;
    }
    .pulse {
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(239,68,68,0.9); }
        70% { box-shadow: 0 0 0 18px rgba(239,68,68,0); }
        100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
    }
    .st-ba { font-size: 16px; }
    .stRadio > label, .stSelectbox > label, .stSlider > label {
        font-size: 16px !important;
    }
    .stButton > button {
        font-size: 18px !important;
        font-weight: 600 !important;
        padding: 0.45rem 0.8rem;
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    df = pd.read_csv("heart_disease_dataset.csv")
    return df

df = load_data()

# ---------- BUILD MODEL ----------
@st.cache_resource
def build_model(df: pd.DataFrame):
    X = df.drop("Heart Disease", axis=1)
    y = df["Heart Disease"]

    numeric_features = [
        "Age", "Cholesterol", "Blood Pressure", "Heart Rate",
        "Exercise Hours", "Stress Level", "Blood Sugar"
    ]

    categorical_features = [
        "Gender", "Smoking", "Family History", "Diabetes",
        "Obesity", "Exercise Induced Angina", "Chest Pain Type",
        "Alcohol Intake"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    clf = Pipeline(steps=[("preprocessor", preprocessor),
                          ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    return clf, acc

model, accuracy = build_model(df)

# ---------- HEADER ----------
st.markdown("<div class='main-block'>", unsafe_allow_html=True)
st.markdown("<div class='big-title'>🫀 Heart Disease Prediction</div>", unsafe_allow_html=True)

# ---------- TWO MAIN COLUMNS: LEFT = INPUTS, RIGHT = RESULT ----------
left, right = st.columns([2, 1])

# ---------- INPUTS (LEFT) ----------
with left:
    st.markdown("<div class='section-title'>Patient & Lifestyle Details</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        age = st.slider("Age (years)", 18, 90, 45)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        smoking = st.radio("Smoking", ["No", "Yes"], horizontal=True)
        alcohol = st.selectbox("Alcohol Intake", ["None", "Light", "Moderate", "Heavy"])
        exercise = st.slider("Exercise Hours / Week", 0.0, 20.0, 3.0, 0.5)

    with c2:
        family_history = st.radio("Family History of Heart Disease", ["No", "Yes"], horizontal=True)
        diabetes = st.radio("Diabetes", ["No", "Yes"], horizontal=True)
        obesity = st.radio("Obesity", ["No", "Yes"], horizontal=True)
        stress = st.slider("Stress Level (1 = low, 10 = high)", 1, 10, 5)
        ex_angina = st.radio("Exercise Induced Angina", ["No", "Yes"], horizontal=True)

    st.markdown("<div class='section-title'>Clinical Measurements</div>", unsafe_allow_html=True)

    c3, c4, c5 = st.columns(3)
    with c3:
        cholesterol = st.slider("Cholesterol", 100, 400, 200)
    with c4:
        bp = st.slider("Blood Pressure", 80, 200, 120)
    with c5:
        hr = st.slider("Heart Rate", 50, 200, 80)

    sugar = st.slider("Blood Sugar (mg/dL)", 70, 300, 110)
    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"],
    )

    user_input = pd.DataFrame(
        {
            "Age": [age],
            "Gender": [gender],
            "Cholesterol": [cholesterol],
            "Blood Pressure": [bp],
            "Heart Rate": [hr],
            "Smoking": [smoking],
            "Alcohol Intake": [alcohol],
            "Exercise Hours": [exercise],
            "Family History": [family_history],
            "Diabetes": [diabetes],
            "Obesity": [obesity],
            "Stress Level": [stress],
            "Blood Sugar": [sugar],
            "Exercise Induced Angina": [ex_angina],
            "Chest Pain Type": [chest_pain],
        }
    )

    st.write("")
    predict_btn = st.button("🔍 Check My Heart Risk", use_container_width=True)

# ---------- RESULT + CARTOON + CHART (RIGHT) ----------
with right:
    st.markdown("<div class='section-title'>Result</div>", unsafe_allow_html=True)

    if predict_btn:
        proba = model.predict_proba(user_input)[0]
        pred = int(proba[1] >= 0.5)
        risk_pct = proba[1] * 100

        # base CSS for cartoon
        st.markdown(
            """
            <style>
            .cartoon-wrapper {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 0.7rem;
                margin-top: 0.3rem;
            }
            .heart-person {
                position: relative;
                width: 150px;
                height: 150px;
            }
            .heart {
                position: absolute;
                top: 8px;
                left: 34px;
                width: 80px;
                height: 80px;
                background: #ef4444;
                transform: rotate(-45deg);
                border-radius: 50% 50% 0 0;
            }
            .heart:before,
            .heart:after {
                content: "";
                position: absolute;
                background: #ef4444;
                width: 80px;
                height: 80px;
                border-radius: 50%;
            }
            .heart:before {
                top: -40px;
                left: 0;
            }
            .heart:after {
                left: 40px;
                top: 0;
            }
            .body {
                position: absolute;
                bottom: 0;
                left: 62px;
                width: 28px;
                height: 65px;
                background: #0ea5e9;
                border-radius: 16px;
            }
            .head {
                position: absolute;
                bottom: 65px;
                left: 54px;
                width: 45px;
                height: 45px;
                background: #facc15;
                border-radius: 50%;
            }
            .arm-left, .arm-right {
                position: absolute;
                bottom: 38px;
                width: 14px;
                height: 45px;
                background: #0ea5e9;
                border-radius: 10px;
                transform-origin: top center;
            }
            .arm-left { left: 50px; }
            .arm-right { left: 96px; }

            @keyframes jog {
                0%   { transform: translateY(0px); }
                25%  { transform: translateY(-4px); }
                50%  { transform: translateY(0px); }
                75%  { transform: translateY(-4px); }
                100% { transform: translateY(0px); }
            }
            @keyframes swing-left {
                0%   { transform: rotate(10deg); }
                50%  { transform: rotate(-20deg); }
                100% { transform: rotate(10deg); }
            }
            @keyframes swing-right {
                0%   { transform: rotate(-10deg); }
                50%  { transform: rotate(20deg); }
                100% { transform: rotate(-10deg); }
            }
            @keyframes hold-left {
                0%   { transform: rotate(0deg) translate(0,0); }
                50%  { transform: rotate(-40deg) translate(-8px, -5px); }
                100% { transform: rotate(0deg) translate(0,0); }
            }
            @keyframes hold-right {
                0%   { transform: rotate(0deg) translate(0,0); }
                50%  { transform: rotate(40deg) translate(8px, -5px); }
                100% { transform: rotate(0deg) translate(0,0); }
            }
            @keyframes heart-pulse {
                0%   { transform: scale(1) rotate(-45deg); }
                50%  { transform: scale(1.08) rotate(-45deg); }
                100% { transform: scale(1) rotate(-45deg); }
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        if pred == 1:
            color = "#ef4444"
            msg = "High Risk"
            icon = "⚠️"
            caption_text = "Arms move to the chest and the heart is pulsing – a sign of possible heart problems."
            card_class = "card pulse"
            extra_anim = """
                <style>
                .heart { animation: heart-pulse 1.1s infinite; }
                .heart-person { animation: none; }
                .arm-left { animation: hold-left 1.3s infinite; }
                .arm-right { animation: hold-right 1.3s infinite; }
                </style>
            """
        else:
            color = "#22c55e"
            msg = "Low Risk"
            icon = "✅"
            caption_text = "The character is jogging with relaxed arms – symbol of active and healthy lifestyle."
            card_class = "card"
            extra_anim = """
                <style>
                .heart-person { animation: jog 2s infinite; }
                .arm-left { animation: swing-left 1.6s infinite; }
                .arm-right { animation: swing-right 1.6s infinite; }
                </style>
            """

        st.markdown(extra_anim, unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="{card_class}" style="border-color:{color};">
                <h3 style="color:{color};text-align:center;font-size:22px;margin-bottom:0.2rem;">
                    {icon} {msg}
                </h3>
                <p style="text-align:center;font-size:18px;margin-bottom:0;">
                    Heart disease probability: <b>{risk_pct:.1f}%</b><br>
                    (Model accuracy on test data: <b>{accuracy:.2%}</b>)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="cartoon-wrapper">
                <div class="heart-person">
                    <div class="heart"></div>
                    <div class="body"></div>
                    <div class="head"></div>
                    <div class="arm-left"></div>
                    <div class="arm-right"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(caption_text)

        fig = px.bar(
            x=["Risk"],
            y=[risk_pct],
            range_y=[0, 100],
            color=[risk_pct],
            color_continuous_scale=["#22c55e", "#facc15", "#ef4444"],
            text=[f"{risk_pct:.1f}%"],
        )
        fig.update_layout(
            title="Risk Level",
            title_font_size=16,
            yaxis_title="Probability (%)",
            xaxis_title="",
            yaxis=dict(tickfont=dict(size=12)),
            xaxis=dict(tickfont=dict(size=12)),
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=40, b=10),
            height=260,
        )
        fig.update_traces(textposition="outside", textfont=dict(size=14))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Fill the details on the left and click **“Check My Heart Risk”**.", icon="💡")

st.markdown("</div>", unsafe_allow_html=True)
