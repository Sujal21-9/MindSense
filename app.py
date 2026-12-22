import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="MindSense | Stress Assessment",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0B1120 0%, #111C32 100%);
    color: #F1F5F9;
}

/* Main container */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #162B4D, #164E63);
    padding: 35px;
    border-radius: 20px;
    text-align: center;
    border: 1px solid #28577A;
    margin-bottom: 25px;
}

.hero h1 {
    color: #F8FAFC;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #BAE6FD;
    font-size: 17px;
    margin-bottom: 0;
}

/* Section headings */
h2, h3 {
    color: #E2E8F0 !important;
    font-weight: 700 !important;
}

/* Assessment container */
.assessment-card {
    background: #17243A;
    border: 1px solid #334760;
    border-radius: 18px;
    padding: 24px;
    margin-top: 15px;
    margin-bottom: 20px;
}

/* Input labels */
label {
    color: #E2E8F0 !important;
    font-weight: 600 !important;
}

/* Input descriptions */
.field-description {
    color: #94A3B8;
    font-size: 13px;
    margin-top: -8px;
    margin-bottom: 12px;
}

/* Buttons */
.stFormSubmitButton button {
    background: linear-gradient(90deg, #0D9488, #0284C7) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    transition: 0.3s ease;
}

.stFormSubmitButton button:hover {
    background: linear-gradient(90deg, #0F766E, #0369A1) !important;
    transform: translateY(-2px);
}

/* Result card */
.result-card {
    padding: 35px 25px;
    border-radius: 20px;
    text-align: center;
    margin: 20px 0;
    border: 1px solid;
}

.result-card h2 {
    font-size: 34px;
    margin: 12px 0;
}

.result-card p {
    font-size: 16px;
    margin-bottom: 5px;
}

/* Result colors */
.low {
    background: linear-gradient(135deg, #123B32, #14532D);
    border-color: #22C55E;
}

.low h2 {
    color: #86EFAC !important;
}

.moderate {
    background: linear-gradient(135deg, #493719, #78350F);
    border-color: #F59E0B;
}

.moderate h2 {
    color: #FCD34D !important;
}

.high {
    background: linear-gradient(135deg, #4C1D2A, #7F1D1D);
    border-color: #EF4444;
}

.high h2 {
    color: #FCA5A5 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    padding: 20px;
}

/* Streamlit elements */
div[data-baseweb="select"] > div {
    background-color: #243247;
    border-color: #475569;
}

div[data-baseweb="select"] span {
    color: #F1F5F9;
}

div[data-testid="stSlider"] {
    padding-bottom: 10px;
}

/* Info message */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Divider */
hr {
    border-color: #334155 !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stress_model.joblib")

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "stress_model.joblib not found. Please upload the model."
        )

    return joblib.load(MODEL_PATH)


try:
    artifact = load_model()

    model = artifact["model"]
    FEATURES = artifact["features"]
    CLASS_VALUES = artifact["class_values"]
    FEATURE_RANGES = artifact["feature_ranges"]

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ---------------- CLASS MAPPING ----------------

# Assumes dataset encoding:
# 0 = Low, 1 = Moderate, 2 = High

STRESS_MAPPING = {
    0: ("Low Stress", "low", "🌿"),
    1: ("Moderate Stress", "moderate", "⚠️"),
    2: ("High Stress", "high", "🔴")
}


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🧠 MindSense</h1>
    <p>AI-Powered Personal Stress Assessment</p>
    <p>Understand your stress levels through intelligent analysis.</p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Complete the assessment below to receive your estimated stress level."
)


# ---------------- INPUT FORM ----------------

st.subheader("📋 Personal Assessment")

with st.form("stress_prediction_form"):

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("### 🧠 Mental Well-being")

        anxiety = st.slider(
            "Anxiety Level",
            min_value=int(FEATURE_RANGES["anxiety_level"]["min"]),
            max_value=int(FEATURE_RANGES["anxiety_level"]["max"]),
            value=min(10, int(FEATURE_RANGES["anxiety_level"]["max"])),
            help="Higher values indicate greater anxiety."
        )

        st.markdown(
            '<p class="field-description">Higher values indicate greater anxiety.</p>',
            unsafe_allow_html=True
        )

        depression = st.slider(
            "Depression",
            min_value=int(FEATURE_RANGES["depression"]["min"]),
            max_value=int(FEATURE_RANGES["depression"]["max"]),
            value=min(10, int(FEATURE_RANGES["depression"]["max"])),
            help="Higher values indicate greater depression."
        )

        st.markdown(
            '<p class="field-description">Higher values indicate greater depression.</p>',
            unsafe_allow_html=True
        )

        sleep_quality = st.slider(
            "Sleep Quality",
            min_value=int(FEATURE_RANGES["sleep_quality"]["min"]),
            max_value=int(FEATURE_RANGES["sleep_quality"]["max"]),
            value=min(3, int(FEATURE_RANGES["sleep_quality"]["max"])),
            help="Higher values generally indicate better sleep quality."
        )

        st.markdown(
            '<p class="field-description">Higher values generally indicate better sleep quality.</p>',
            unsafe_allow_html=True
        )

        blood_pressure = st.selectbox(
            "Blood Pressure",
            options=list(range(
                int(FEATURE_RANGES["blood_pressure"]["min"]),
                int(FEATURE_RANGES["blood_pressure"]["max"]) + 1
            )),
            help="Select the original dataset-encoded value."
        )

    with col2:

        st.markdown("### 🌱 Lifestyle & Environment")

        safety = st.slider(
            "Safety",
            min_value=int(FEATURE_RANGES["safety"]["min"]),
            max_value=int(FEATURE_RANGES["safety"]["max"]),
            value=min(3, int(FEATURE_RANGES["safety"]["max"])),
            help="Higher values generally indicate better safety."
        )

        basic_needs = st.slider(
            "Basic Needs",
            min_value=int(FEATURE_RANGES["basic_needs"]["min"]),
            max_value=int(FEATURE_RANGES["basic_needs"]["max"]),
            value=min(3, int(FEATURE_RANGES["basic_needs"]["max"])),
            help="Higher values generally indicate better fulfilment of basic needs."
        )

        social_support = st.slider(
            "Social Support",
            min_value=int(FEATURE_RANGES["social_support"]["min"]),
            max_value=int(FEATURE_RANGES["social_support"]["max"]),
            value=min(2, int(FEATURE_RANGES["social_support"]["max"])),
            help="Higher values generally indicate more social support."
        )

        extracurricular = st.slider(
            "Extracurricular Activities",
            min_value=int(FEATURE_RANGES["extracurricular_activities"]["min"]),
            max_value=int(FEATURE_RANGES["extracurricular_activities"]["max"]),
            value=min(3, int(FEATURE_RANGES["extracurricular_activities"]["max"])),
            help="Enter the original dataset-encoded value."
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "🔍  Analyze My Stress Level",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------

if submitted:

    input_data = pd.DataFrame([{
        "anxiety_level": anxiety,
        "depression": depression,
        "blood_pressure": blood_pressure,
        "sleep_quality": sleep_quality,
        "safety": safety,
        "basic_needs": basic_needs,
        "social_support": social_support,
        "extracurricular_activities": extracurricular
    }])

    # Maintain exact training feature order
    input_data = input_data[FEATURES]

    try:

        prediction = model.predict(input_data)[0]

        # Convert numpy integer or similar values to Python integer
        prediction = int(prediction)

        if prediction not in STRESS_MAPPING:
            st.error(f"Unknown stress class predicted: {prediction}")

        else:

            stress_label, css_class, emoji = STRESS_MAPPING[prediction]

            st.markdown("---")

            st.subheader("📊 Your Assessment Result")

            st.markdown(
                f"""
                <div class="result-card {css_class}">
                    <p>YOUR PREDICTED STRESS LEVEL</p>
                    <h2>{emoji} {stress_label}</h2>
                    <p>Assessment completed successfully.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            # General educational guidance
            if prediction == 0:

                st.success(
                    "Your model predicts a low stress level. "
                    "Continue maintaining healthy daily habits."
                )

            elif prediction == 1:

                st.warning(
                    "Your model predicts a moderate stress level. "
                    "Consider maintaining a balanced routine, "
                    "getting adequate rest, and seeking support when needed."
                )

            elif prediction == 2:

                st.error(
                    "Your model predicts a high stress level. "
                    "Consider reaching out to a qualified mental health "
                    "professional for appropriate guidance."
                )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div class="footer">
    <p><b>MindSense</b> | Machine Learning Based Stress Assessment</p>
    <p>Powered by XGBoost | Educational & Experimental Project</p>
    <p>This application does not provide medical diagnoses.</p>
</div>
""", unsafe_allow_html=True)
