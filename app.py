# app.py
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Title
st.title("House Price Predictor — Simple Linear Model")
st.write("""
Enter features for a house and the model will predict the median value (`medv`).
The model was trained on the Boston housing dataset using 3 features:
- `rm` (average number of rooms)
- `lstat` (% lower status)
- `ptratio` (pupil-teacher ratio)
""")

# Load model
@st.cache_resource
def load_model(path="house_price_model.pkl"):
    model = joblib.load(path)
    return model

model = load_model()

# Show model coefficients (optional, helps explain predictions)
if st.checkbox("Show model details (coefficients & intercept)"):
    try:
        coef = pd.Series(model.coef_, index=["rm", "lstat", "ptratio"])
        st.write("Intercept:", float(model.intercept_))
        st.write("Coefficients:")
        st.table(coef)
    except Exception as e:
        st.write("Could not display model details:", e)

# Input widgets for features
st.subheader("Enter house features")

col1, col2, col3 = st.columns(3)

with col1:
    rm = st.number_input("Average rooms (rm)", min_value=1.0, max_value=20.0, value=6.0, step=0.1)
with col2:
    lstat = st.number_input("% lower status (lstat)", min_value=0.0, max_value=100.0, value=12.0, step=0.1)
with col3:
    ptratio = st.number_input("Pupil-teacher ratio (ptratio)", min_value=0.0, max_value=100.0, value=18.0, step=0.1)

# Predict button
if st.button("Predict price"):
    input_df = pd.DataFrame({
        "rm": [rm],
        "lstat": [lstat],
        "ptratio": [ptratio]
    })
    pred = model.predict(input_df)[0]
    st.success(f"Predicted medv (price): {pred:.3f} (units of $1000s)")
    st.info("Interpretation: e.g., 21.77 → $21,770")

    # Show a small debug view
    st.write("Input used for prediction:")
    st.table(input_df)

# Optional: allow user to try a few example houses
st.markdown("---")
st.subheader("Try example houses")
examples = {
    "Small, poor area": {"rm": 5.0, "lstat": 20.0, "ptratio": 20.0},
    "Typical": {"rm": 6.5, "lstat": 6.0, "ptratio": 15.0},
    "Large, good area": {"rm": 8.0, "lstat": 4.0, "ptratio": 12.0}
}
sel = st.selectbox("Pick an example", ["(none)"] + list(examples.keys()))
if sel != "(none)":
    ex = examples[sel]
    st.write(f"Example: **{sel}**")
    st.table(pd.DataFrame([ex]))
    ex_pred = model.predict(pd.DataFrame([ex]))[0]
    st.success(f"Predicted medv: {ex_pred:.3f} ($1000s)")

Add Streamlit app
