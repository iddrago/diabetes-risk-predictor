import streamlit as st
import pickle
import numpy as np

st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

st.markdown("""
<style>

/* Entire App Background */
.stApp {
    background: linear-gradient(
        135deg,
        #0F172A,
        #111827,
        #1E293B
    );
    color: #F8FAFC;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 850px;
}

/* Main title */
h1 {
    color: #F8FAFC !important;
    text-align: center;
    font-size: 3rem !important;
    font-weight: 700 !important;
    margin-bottom: 0.5rem;
}

/* Description text */
p {
    color: #CBD5E1;
    font-size: 1.05rem;
    text-align: center;
}

/* Labels */
label {
    color: #E2E8F0 !important;
    font-weight: 500;
}

/* Input boxes */
.stNumberInput input {
    background-color: #1E293B !important;
    color: white !important;
    border-radius: 12px !important;
    border: 1px solid #334155 !important;
}

/* Slider background spacing */
.stSlider {
    padding-top: 10px;
    padding-bottom: 10px;
}

/* Predict button */
.stButton > button {
    width: 100%;
    background: linear-gradient(
        90deg,
        #06B6D4,
        #3B82F6
    );
    color: white;
    font-size: 18px;
    font-weight: 600;
    border: none;
    border-radius: 14px;
    padding: 0.75rem 1rem;
    margin-top: 1.5rem;
    transition: 0.3s ease;
    box-shadow: 0 4px 15px rgba(59,130,246,0.35);
}

/* Button hover effect */
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(59,130,246,0.5);
}

/* Success box */
.stSuccess {
    border-radius: 14px;
    background-color: rgba(34,197,94,0.15);
    border: 1px solid rgba(34,197,94,0.4);
}

/* Error box */
.stError {
    border-radius: 14px;
    background-color: rgba(239,68,68,0.15);
    border: 1px solid rgba(239,68,68,0.4);
}

/* Metric styling */
[data-testid="metric-container"] {
    background-color: rgba(30,41,59,0.8);
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
}

/* Remove Streamlit branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


model=pickle.load(open("diabetes_model.pkl","rb"))
scaler=pickle.load(open("scaler.pkl","rb"))

st.title("Diabetes Risk Prediction")
st.markdown(
    "Enter patient health metrics below to estimate diabetes risk using a trained machine learning model"

)

pregnancies = st.number_input("Pregnancies")
glucose = st.slider(
    "Glucose Level",
    min_value=0,
    max_value=400,
    value=100
)
blood_pressure = st.slider(
    "Blood Pressure",
    min_value=0,
    max_value=300,
    value=100
)
skin_thickness = st.number_input("Skin Thickness")
insulin = st.number_input("Insulin")
bmi =  st.slider(
    "BMI",
    min_value=0,
    max_value=100,
    value=15
)
dpf = st.number_input("Diabetes Pedigree Function")
age =  st.slider(
    "Age",
    min_value=1,
    max_value=100,
    value=20
)

if st.button("Predict"):
    input_data = np.array([
        [
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
        ]
    ])
    
    input_data = scaler.transform(input_data)
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    st.write(
        f"Risk probability: {probability[0][1]*100:2f}%"
    )

    if prediction[0] == 1:
        st.error("High Diabetes Risk Detected")
    else:
        st.success("Low Diabetes Risk")