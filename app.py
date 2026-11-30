import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

@st.cache_resource
def load_model():
    return joblib.load("titanic_model.joblib")

model = load_model()

st.title("🚢 Titanic Survival Prediction App")
st.write("Adjust the passenger details below to predict survival probability in real time.")

pclass = st.selectbox("Passenger Class (1 = First, 2 = Second, 3 = Third)", [1, 2, 3], index=0)
sex_label = st.radio("Gender", ["Female", "Male"])
sex = 1 if sex_label == "Female" else 0
age = st.slider("Age (Years)", min_value=1, max_value=80, value=28)
sibsp = st.slider("Siblings / Spouses Aboard", min_value=0, max_value=8, value=0)
parch = st.slider("Parents / Children Aboard", min_value=0, max_value=6, value=0)
fare = st.slider("Ticket Fare ($)", min_value=0.0, max_value=500.0, value=50.0, step=1.0)

input_data = np.array([[pclass, sex, age, sibsp, parch, fare]])

if st.button("Predict Survival", type="primary"):
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1] * 100

    if prediction == 1:
        st.success(f"🎉 **Likely to Survive!** (Estimated Survival Probability: **{prob:.1f}%**)")
    else:
        st.error(f"⚠️ **Unlikely to Survive.** (Estimated Survival Probability: **{prob:.1f}%**)")
