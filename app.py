from pathlib import Path

import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go

MODEL_PATH = Path(__file__).resolve().parent / "diabetes_model.pkl"

FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TRAINING_RANGES = {
    "Pregnancies": (0, 17),
    "Glucose": (0, 199),
    "BloodPressure": (0, 122),
    "SkinThickness": (0, 99),
    "Insulin": (0, 846),
    "BMI": (0, 67.1),
    "DiabetesPedigreeFunction": (0.078, 2.42),
    "Age": (21, 81),
}

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🏥",
    layout="wide",
)

st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {
        background: #F4F8FB;
    }
    [data-testid="stHeader"] {
        background: rgba(244, 248, 251, 0.9);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #E6F2F3 0%, #F4F8FB 100%);
        border-right: 1px solid #D8E5EB;
    }
    .block-container {
        max-width: 1400px;
        padding: 2rem 2rem 3rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        margin: 0.25rem 0 1.5rem;
        padding: 2rem 2.25rem;
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 22px;
        background: linear-gradient(115deg, #0F766E 0%, #155E75 58%, #164E63 100%);
        box-shadow: 0 14px 34px rgba(15, 72, 83, 0.16);
    }
    .hero::after {
        position: absolute;
        top: -95px;
        right: -55px;
        width: 260px;
        height: 260px;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.06);
        content: "";
    }
    .hero-kicker {
        margin-bottom: 0.5rem;
        color: #B8F3E7;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 0;
        padding: 0;
        color: #FFFFFF;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.12;
    }
    .hero p {
        max-width: 760px;
        margin: 0.75rem 0 0;
        color: #E0F2F1;
        font-size: 1.05rem;
        line-height: 1.6;
    }
    h1, h2, h3 {
        color: #16324F;
    }
    h1 {
        padding-bottom: 0.5rem;
        font-weight: 700;
    }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #D8E5EB;
        border-radius: 14px;
        padding: 1rem;
        box-shadow: 0 5px 16px rgba(22, 50, 79, 0.05);
    }
    [data-testid="stMetricValue"] {
        color: #0F766E;
        font-weight: 700;
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid rgba(15, 118, 110, 0.12);
    }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: box-shadow 150ms ease, transform 150ms ease;
    }
    .stButton > button[kind="primary"] {
        border: 0;
        background: linear-gradient(100deg, #0F766E, #0D9488);
        box-shadow: 0 5px 14px rgba(15, 118, 110, 0.2);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 8px 18px rgba(15, 118, 110, 0.28);
        transform: translateY(-1px);
    }
    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #D8E5EB;
        border-radius: 16px;
        padding: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">Health insights · educational tool</div>
        <h1>Understand your diabetes risk</h1>
        <p>Explore a model-based estimate from the measurements you provide.
        Use it as a conversation starter—not a diagnosis.</p>
    </section>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "The model uses a 768-record Pima diabetes dataset (women aged 21+). "
    "Its mean 5-fold cross-validation accuracy was about 77%; this is not "
    "clinical validation and may not generalize to other populations."
)

try:
    model = load_model()
except Exception as exc:
    st.error("❌ **Could not load the model file.**")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

st.sidebar.title("⚙️ Patient Information")
st.sidebar.subheader("Demographics")
age = st.sidebar.slider("Age", 21, 100, 30)
pregnancies = st.sidebar.number_input("Pregnancies", 0, 20, 0)

st.sidebar.subheader("Medical Measurements")
glucose = st.sidebar.slider("Glucose (mg/dL)", 0, 200, 120)
bp = st.sidebar.slider("Blood Pressure (mm Hg)", 0, 130, 70)
skin = st.sidebar.slider("Skin Thickness (mm)", 0, 100, 20)
insulin = st.sidebar.slider("Insulin (mu U/ml)", 0, 900, 80)
bmi = st.sidebar.number_input("BMI", 10.0, 70.0, 25.0, 0.1)
dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.0, 2.5, 0.5, 0.01)

st.sidebar.markdown("---")
predict_btn = st.sidebar.button("🔮 Predict", type="primary", width="stretch")

if predict_btn:
    patient_values = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }
    out_of_range = [
        name
        for name, value in patient_values.items()
        if not TRAINING_RANGES[name][0] <= value <= TRAINING_RANGES[name][1]
    ]
    if out_of_range:
        st.sidebar.warning(
            "One or more values are outside the training data's observed range. "
            "Predictions may be less reliable."
        )

    input_data = pd.DataFrame([patient_values], columns=FEATURE_NAMES)

    try:
        prediction = int(model.predict(input_data)[0])
        probability = model.predict_proba(input_data)[0]

        classes = list(model.classes_) if hasattr(model, "classes_") else [0, 1]
        prob_negative = probability[classes.index(0)] * 100 if 0 in classes else 0
        prob_positive = probability[classes.index(1)] * 100 if 1 in classes else 100
    except Exception as exc:
        st.error("Prediction could not be completed.")
        st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    st.markdown("---")
    st.header("🎯 Prediction Results")

    col1, col2 = st.columns([2, 1])

    with col1:
        if prediction == 0:
            st.info(
                "### The model did not flag elevated risk. "
                "This does not rule out diabetes."
            )
        else:
            st.warning("### The model flagged elevated risk; this is not a diagnosis.")

        st.subheader("Model Score Breakdown (not calibrated probabilities)")
        pcol1, pcol2 = st.columns(2)
        pcol1.metric("Negative-class score", f"{prob_negative:.1f}%")
        pcol2.metric("Positive-class score", f"{prob_positive:.1f}%")

    with col2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_positive,
            title={"text": "Positive-class model score"},
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "darkblue"},
                "steps": [
                    {"range": [0, 30], "color": "lightgreen"},
                    {"range": [30, 70], "color": "yellow"},
                    {"range": [70, 100], "color": "red"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("⚠️ Risk Factor Analysis")

    risk_factors = []
    positive_factors = []

    if glucose > 125:
        risk_factors.append("🔴 High Glucose Level (>125 mg/dL)")
    elif 0 < glucose < 100:
        positive_factors.append("🟢 Normal Glucose Level")

    if bmi > 30:
        risk_factors.append("🔴 High BMI - Obesity (>30)")
    elif 18.5 <= bmi <= 24.9:
        positive_factors.append("🟢 Healthy BMI (18.5-24.9)")

    if age > 45:
        risk_factors.append("🟡 Age Factor (>45)")

    if bp > 80:
        risk_factors.append("🔴 High Blood Pressure (>80 mm Hg)")
    elif 60 <= bp <= 80:
        positive_factors.append("🟢 Normal Blood Pressure")

    if dpf > 0.5:
        risk_factors.append("🟡 Higher Genetic Predisposition")

    if risk_factors:
        st.warning("**Identified Risk Factors:**")
        for factor in risk_factors:
            st.markdown(f"- {factor}")

    if positive_factors:
        st.success("**Positive Health Indicators:**")
        for factor in positive_factors:
            st.markdown(f"- {factor}")

    st.markdown("---")
    st.subheader("💡 Recommendations")

    if prediction == 1:
        st.info("""
        **Suggested next step:**
        - Discuss the result with a healthcare professional and ask whether
          confirmatory testing is appropriate.
        """)
    else:
        st.info("""
        **The model cannot rule out diabetes.** If you have symptoms or concerns,
        contact a healthcare professional regardless of this result.
        """)

    st.markdown("---")
    st.warning("""
    **⚠️ MEDICAL DISCLAIMER**

    This prediction is for educational purposes only. It does NOT replace
    professional medical advice. Always consult a qualified healthcare
    professional for medical concerns.
    """)
else:
    st.markdown("---")
    st.info("👈 Enter patient information in the sidebar and click **Predict**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Type", "Random Forest")
    col2.metric("Dataset", "768 samples")
    col3.metric("Features", "8 inputs")
