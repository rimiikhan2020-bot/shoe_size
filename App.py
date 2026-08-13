import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# =====================================================
# Page config
# =====================================================
st.set_page_config(
    page_title="Shoe Size Predictor",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# Custom styling
# =====================================================
st.markdown("""
<style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6A0DAD, #2563EB);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        color: #9CA3AF;
        font-size: 1.05rem;
        margin-top: 0;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #6A0DAD22, #2563EB22);
        border: 1px solid #6A0DAD44;
        border-radius: 14px;
        padding: 18px 10px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #6A0DAD, #2563EB);
        color: white;
        font-weight: 700;
        border-radius: 10px;
        border: none;
        padding: 0.6rem 1.2rem;
        width: 100%;
    }
    .stButton>button:hover {
        opacity: 0.9;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# Load model artifact
# =====================================================
@st.cache_resource
def load_artifact():
    with open("shoe_size_prediction_artifact.pkl", "rb") as f:
        return pickle.load(f)

artifact = load_artifact()
model = artifact["model"]
scaler = artifact["scaler"]
label_encoder = artifact["label_encoder"]
feature_names = artifact["feature_names"]
r2 = artifact.get("r2_score", None)

# =====================================================
# Sidebar
# =====================================================
with st.sidebar:
    st.markdown("### 👟 About this app")
    st.write(
        "This tool predicts a person's **US shoe size** from their "
        "height, weight, and gender using a Linear Regression model "
        "trained on real measurement data."
    )
    st.markdown("---")
    st.markdown("### 📊 Model performance")
    if r2 is not None:
        st.metric("R² Score", f"{r2:.3f}")
    st.caption("Higher R² (closer to 1.0) means the model explains the data better.")
    st.markdown("---")
    st.markdown("### ℹ️ How it works")
    st.write(
        "1. Enter your details\n"
        "2. The model scales your inputs the same way it was trained\n"
        "3. It predicts the closest US shoe size"
    )
    st.markdown("---")
    st.caption("Built with scikit-learn + Streamlit")

# =====================================================
# Header
# =====================================================
st.markdown('<p class="main-title">Shoe Size Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Enter your details to get an instant AI-powered prediction</p>', unsafe_allow_html=True)
st.write("")

# =====================================================
# Layout: input | result
# =====================================================
col_input, col_result = st.columns([1, 1.3], gap="large")

with col_input:
    st.markdown("#### Your details")
    gender = st.selectbox("Gender", options=list(label_encoder.classes_))
    height_cm = st.slider("Height (cm)", min_value=120, max_value=220, value=170)
    weight_kg = st.slider("Weight (kg)", min_value=30, max_value=150, value=65)
    predict_clicked = st.button("🔮 Predict Shoe Size", use_container_width=True)

with col_result:
    st.markdown("#### Prediction")

    if predict_clicked:
        gender_encoded = label_encoder.transform([gender])[0]
        input_dict = {"gender": gender_encoded, "height_cm": height_cm, "weight_kg": weight_kg}
        input_row = np.array([[input_dict[col] for col in feature_names]])
        input_scaled = scaler.transform(input_row)
        prediction = float(model.predict(input_scaled)[0])

        # Rough conversions (approximate US -> UK / EU)
        uk_size = prediction - 1.0
        eu_size = prediction + 33.0

        m1, m2, m3 = st.columns(3)
        m1.metric("US Size", f"{prediction:.1f}")
        m2.metric("UK Size", f"{uk_size:.1f}")
        m3.metric("EU Size", f"{eu_size:.0f}")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            number={"suffix": " US", "font": {"size": 40, "color": "#6A0DAD"}},
            gauge={
                "axis": {"range": [4, 15], "tickwidth": 1},
                "bar": {"color": "#6A0DAD"},
                "steps": [
                    {"range": [4, 7], "color": "#F3E8FF"},
                    {"range": [7, 10], "color": "#C8A2FF"},
                    {"range": [10, 15], "color": "#9D4EDD"},
                ],
            },
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.balloons()
    else:
        st.info("👈 Fill in your details and click **Predict Shoe Size** to see your result here.")

st.markdown("---")
st.caption("Predictions are estimates based on statistical patterns and may not reflect exact shoe fit.")
