
import streamlit as st
import numpy as np
import joblib
import plotly.graph_objects as go
import os

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {padding: 0rem 1rem;}
.stAlert {padding: 1rem; border-radius: 0.5rem;}
h1 {color: #1f77b4; padding-bottom: 1rem;}
</style>
""", unsafe_allow_html=True)

# -------------------- MODEL LOADING --------------------
@st.cache_resource
def load_model():
    try:
        model = joblib.load("diabetes_model.pkl")
        return model
    except FileNotFoundError:
        return None

model = load_model()

# Header
st.title("🏥 Diabetes Prediction System")
st.markdown("### AI-Powered Risk Assessment Tool")

if model is None:
    st.error("❌ Trained model file `diabetes_model.pkl` not found.")
    st.info("Please place the model file in the same folder as `app.py`.")
    st.stop()

# -------------------- SIDEBAR INPUTS --------------------
st.sidebar.title("⚙️ Patient Information")

age = st.sidebar.slider('Age', 21, 100, 30)
pregnancies = st.sidebar.number_input('Pregnancies( 0 for Male)', 0, 5, 0)
glucose = st.sidebar.slider('Glucose (mg/dL)', 0, 300, 120)
bp = st.sidebar.slider('Blood Pressure (mm Hg)', 0, 150, 70)
skin = st.sidebar.slider('Skin Thickness (mm)', 0, 50, 20)
insulin = st.sidebar.slider('Insulin (mu U/ml)', 0, 900, 80)
bmi = st.sidebar.number_input('BMI', 10.0, 70.0, 25.0, 0.1)
dpf = st.sidebar.slider('Diabetes Pedigree Function', 0.0, 2.5, 0.5, 0.01)

st.sidebar.markdown("---")
predict_btn = st.sidebar.button("🔮 Predict", use_container_width=True)

# -------------------- PREDICTION --------------------
if predict_btn:
    input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])

    prediction = model.predict(input_data)[0]

    try:
        prob = model.predict_proba(input_data)[0]
        prob_negative = prob[0] * 100
        prob_positive = prob[1] * 100
    except:
        prob_positive = 100 if prediction == 1 else 0
        prob_negative = 100 - prob_positive

    st.markdown("---")
    st.header("🎯 Prediction Results")

    col1, col2 = st.columns([2, 1])

    with col1:
        if prediction == 0:
            st.success("### ✅ NOT DIABETIC (Low Risk)")
        else:
            st.error("### 🔴 DIABETIC (High Risk)")

        st.subheader("Probability Breakdown")
        st.metric("Non-Diabetic", f"{prob_negative:.1f}%")
        st.metric("Diabetic", f"{prob_positive:.1f}%")

    with col2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_positive,
            number={'suffix': "%"},
            title={'text': "Risk Level"},
            gauge={
                'axis': {'range': [0, 100]},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "red"}
                ],
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.warning("""
⚠️ **Medical Disclaimer**

This prediction is for educational purposes only.  
Always consult a qualified healthcare professional.
""")

else:
    st.info("👈 Enter patient details in the sidebar and click **Predict**")
