
import streamlit as st
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import os

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F8FC;
}

/* Main content */
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* Header */
.main-header {
    background: linear-gradient(120deg, #075985, #0E7490, #0891B2);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.08);
}

.main-header h1 {
    color: white !important;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 8px;
}

.main-header p {
    color: #E0F2FE;
    font-size: 16px;
    margin-bottom: 0;
}

/* Section headings */
.section-title {
    color: #075985;
    font-size: 23px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

/* Cards */
.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    text-align: center;
}

.metric-label {
    color: #64748B;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #075985;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

/* Result card */
.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-bottom: 20px;
}

.low-risk {
    background: #DCFCE7;
    border: 1px solid #86EFAC;
    color: #166534;
}

.high-risk {
    background: #FEE2E2;
    border: 1px solid #FCA5A5;
    color: #991B1B;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #EAF3FA;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #075985;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #0284C7, #0891B2);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 16px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0369A1, #0E7490);
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* Input widgets */
.stSlider, .stNumberInput {
    padding-bottom: 5px;
}

/* Disclaimer */
.disclaimer {
    background-color: #FFF7ED;
    border-left: 5px solid #F59E0B;
    padding: 18px;
    border-radius: 10px;
    color: #92400E;
    margin-top: 25px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# MODEL LOADING
# ==========================================================

@st.cache_resource
def load_model():
    try:
        return joblib.load("diabetes_model.pkl")
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Unable to load model: {e}")
        return None


model = load_model()


# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="main-header">
    <h1>🏥 Diabetes Prediction System</h1>
    <p>AI-Powered Diabetes Risk Assessment & Health Analysis</p>
</div>
""", unsafe_allow_html=True)


if model is None:
    st.error("❌ Trained model file `diabetes_model.pkl` not found.")
    st.info("Please place the model file in the same folder as app.py.")
    st.stop()


# ==========================================================
# SIDEBAR - PATIENT INFORMATION
# ==========================================================

st.sidebar.markdown("## 🩺 Patient Information")
st.sidebar.markdown(
    "Enter the patient's health information below."
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 👤 Personal Details")

age = st.sidebar.slider(
    "Age (Years)", 21, 100, 30
)

pregnancies = st.sidebar.number_input(
    "Pregnancies (0 for Male)",
    min_value=0,
    max_value=5,
    value=0
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🧪 Medical Measurements")

glucose = st.sidebar.slider(
    "Glucose (mg/dL)", 0, 200, 120
)

bp = st.sidebar.slider(
    "Blood Pressure (mm Hg)", 0, 130, 70
)

skin = st.sidebar.slider(
    "Skin Thickness (mm)", 0, 50, 20
)

insulin = st.sidebar.slider(
    "Insulin (mu U/ml)", 0, 500, 80
)

bmi = st.sidebar.number_input(
    "BMI",
    min_value=10.0,
    max_value=70.0,
    value=25.0,
    step=0.1
)

dpf = st.sidebar.slider(
    "Diabetes Pedigree Function",
    0.0, 2.5, 0.5, 0.01
)

st.sidebar.markdown("---")

predict_btn = st.sidebar.button(
    "🔮  Predict Diabetes Risk",
    use_container_width=True
)

st.sidebar.caption(
    "🔒 Patient information is used for this prediction."
)


# ==========================================================
# MAIN DASHBOARD
# ==========================================================

st.markdown(
    '<div class="section-title">📊 Health Assessment Dashboard</div>',
    unsafe_allow_html=True
)

# Information cards

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("👤 Patient Age", f"{age} Years")

with col2:
    st.metric("🩸 Glucose", f"{glucose} mg/dL")

with col3:
    st.metric("⚖️ BMI", f"{bmi:.1f}")

with col4:
    st.metric("❤️ Blood Pressure", f"{bp} mm Hg")


st.markdown("---")


# ==========================================================
# PREDICTION
# ==========================================================

if predict_btn:

    # Prepare input data
    input_data = np.array([[
        pregnancies,
        glucose,
        bp,
        skin,
        insulin,
        bmi,
        dpf,
        age
    ]])

    try:

        prediction = model.predict(input_data)[0]

        # Probability calculation
        try:
            prob = model.predict_proba(input_data)[0]

            # Find the correct class probabilities
            classes = list(model.classes_)

            prob_negative = prob[classes.index(0)] * 100
            prob_positive = prob[classes.index(1)] * 100

        except (AttributeError, IndexError, ValueError):
            prob_positive = 100 if prediction == 1 else 0
            prob_negative = 100 - prob_positive

        st.session_state["prediction_result"] = {
            "prediction": prediction,
            "negative": prob_negative,
            "positive": prob_positive
        }

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# ==========================================================
# DISPLAY RESULTS
# ==========================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    prediction = result["prediction"]
    prob_negative = result["negative"]
    prob_positive = result["positive"]

    st.markdown(
        '<div class="section-title">🎯 Prediction Results</div>',
        unsafe_allow_html=True
    )

    # Result status

    if prediction == 0:

        st.markdown("""
        <div class="result-card low-risk">
            <h2>✅ NOT DIABETIC</h2>
            <h3>Lower Predicted Risk</h3>
            <p>The model predicts class 0 (non-diabetic).</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-card high-risk">
            <h2>⚠️ DIABETIC</h2>
            <h3>Positive Prediction</h3>
            <p>The model predicts class 1 (diabetic).</p>
        </div>
        """, unsafe_allow_html=True)


    # Probability metrics

    st.markdown("### 📈 Prediction Probability")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "🟢 Non-Diabetic Probability",
            f"{prob_negative:.1f}%"
        )

    with col2:
        st.metric(
            "🔴 Diabetic Probability",
            f"{prob_positive:.1f}%"
        )


    st.markdown("---")


    # Gauge and chart

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🎯 Risk Probability Gauge")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_positive,
                number={
                    "suffix": "%",
                    "font": {"size": 40, "color": "#075985"}
                },
                title={
                    "text": "Predicted Class 1 Probability",
                    "font": {"size": 17}
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickwidth": 1
                    },
                    "bar": {"color": "#0284C7"},
                    "bgcolor": "white",
                    "borderwidth": 2,
                    "bordercolor": "#E2E8F0",
                    "steps": [
                        {"range": [0, 30], "color": "#BBF7D0"},
                        {"range": [30, 70], "color": "#FEF08A"},
                        {"range": [70, 100], "color": "#FECACA"}
                    ]
                }
            )
        )

        fig.update_layout(
            height=330,
            margin=dict(l=25, r=25, t=65, b=20),
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    with col2:

        st.markdown("### 📊 Probability Comparison")

        fig2 = go.Figure()

        fig2.add_trace(go.Bar(
            x=["Non-Diabetic", "Diabetic"],
            y=[prob_negative, prob_positive],
            marker_color=["#10B981", "#EF4444"],
            text=[
                f"{prob_negative:.1f}%",
                f"{prob_positive:.1f}%"
            ],
            textposition="auto"
        ))

        fig2.update_layout(
            yaxis_title="Probability (%)",
            yaxis=dict(range=[0, 100]),
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=30),
            showlegend=False
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )


    # Patient details

    st.markdown("---")
    st.markdown("### 📝 Patient Health Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        st.write(f"**Age:** {age} Years")
        st.write(f"**Pregnancies:** {pregnancies}")
        st.write(f"**BMI:** {bmi}")

    with summary_col2:
        st.write(f"**Glucose:** {glucose} mg/dL")
        st.write(f"**Blood Pressure:** {bp} mm Hg")
        st.write(f"**Skin Thickness:** {skin} mm")

    with summary_col3:
        st.write(f"**Insulin:** {insulin} mu U/ml")
        st.write(f"**Diabetes Pedigree Function:** {dpf}")
        st.write(f"**Predicted Class:** {prediction}")


    # Disclaimer

    st.markdown("""
    <div class="disclaimer">
        <h4>⚠️ Medical Disclaimer</h4>
        This prediction is for educational and informational purposes only.
        It is not a medical diagnosis. Prediction results may be inaccurate.
        Always consult a qualified healthcare professional for medical
        advice, testing, diagnosis, and treatment.
    </div>
    """, unsafe_allow_html=True)


else:

    st.info(
        "👈 Enter patient details in the sidebar "
        "and click **Predict Diabetes Risk** to view results."
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    🏥 Diabetes Prediction System |
    AI-Powered Health Assessment
    <br><br>
    Developed for educational purposes
</div>
""", unsafe_allow_html=True)
