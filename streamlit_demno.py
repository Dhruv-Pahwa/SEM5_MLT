import streamlit as st
from sklearn.linear_model import LogisticRegression
import numpy as np
#python -m streamlit run c:\Users\Dhruv\MLT\streamlit_demno.py
st.set_page_config(page_title="Logistic Regression Demo", layout="centered")
st.title("🔍 Logistic Regression Mini Demo")
st.write("This interactive demo predicts whether a person will buy a car based on their age and income using Logistic Regression (Binary Classification).")

st.header("🧮 Enter User Details")
age = st.slider("Age", min_value=18, max_value=70, value=30, step=1)
income = st.slider("Monthly Income (in ₹1000s)", min_value=10, max_value=200, value=50, step=5)

X_train = np.array([
    [22, 30], [25, 45], [35, 60], [45, 80], [52, 90], [48, 110],
    [33, 40], [60, 150], [40, 50], [28, 35]
])
y_train = np.array([0, 0, 1, 1, 1, 1, 0, 1, 1, 0])

model = LogisticRegression()
model.fit(X_train, y_train)

input_data = np.array([[age, income]])
prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

st.header("📊 Prediction Result")
if prediction == 1:
    st.success(f"This person is likely to BUY the car (Confidence: {probability:.2%})")
else:
    st.warning(f"This person is NOT likely to buy (Confidence: {1 - probability:.2%})")

with st.expander("📘 What’s Happening Behind the Scenes?"):
    st.write("""
    - We trained a Logistic Regression model to classify whether a person will buy a product.
    - Logistic Regression calculates the probability (0 to 1) of a binary outcome.
    - If the probability > 0.5 → classified as 1 (Buy), else → 0 (Don’t Buy).
    - It uses the sigmoid function to map outputs to probabilities.
    """)

st.caption("Demo created by Dhruv | Logistic Regression + Streamlit")
