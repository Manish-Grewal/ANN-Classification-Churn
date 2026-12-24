
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model('model.h5', compile=False)

# Load encoders and scaler
with open('one_hot_encoder_geography.pkl', 'rb') as file:
    onehot_encoder_geography = pickle.load(file)

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


# Streamlit app
st.title("Customer Churn Prediction")
st.write("Enter customer details to predict churn probability.")

# User inputs
geography = st.selectbox(
    "Select Geography",
    onehot_encoder_geography.categories_[0]
)

gender = st.selectbox(
    "Select Gender",
    label_encoder_gender.classes_
)

age = st.number_input("Enter Age", min_value=18, max_value=100, value=30)
balance = st.number_input("Enter Balance", min_value=0.0, value=1000.0)
credit_score = st.number_input("Enter Credit Score", min_value=300, max_value=850, value=600)
estimated_salary = st.number_input("Enter Estimated Salary", min_value=0.0, value=50000.0)
tenure = st.number_input("Enter Tenure", min_value=0, max_value=10, value=5)
num_of_products = st.number_input("Enter Number of Products", min_value=1, max_value=4, value=1)

has_credit_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
is_active_member = st.selectbox("Is Active Member?", ["Yes", "No"])


# Prepare input data
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [1 if has_credit_card == "Yes" else 0],
    'IsActiveMember': [1 if is_active_member == "Yes" else 0],
    'EstimatedSalary': [estimated_salary]
})


# One-hot encode Geography
geo_encoded = onehot_encoder_geography.transform([[geography]])

if hasattr(geo_encoded, 'toarray'):
    geo_encoded = geo_encoded.toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geography.get_feature_names_out(['Geography'])
)


# Combine encoded geography with input data
input_data = pd.concat(
    [input_data.reset_index(drop=True),
     geo_encoded_df.reset_index(drop=True)],
    axis=1
)


# Ensure correct feature order (if available)
if hasattr(scaler, 'feature_names_in_'):
    input_data = input_data[scaler.feature_names_in_]


# Scale input data
scaled_input_data = scaler.transform(input_data)


# Prediction
if st.button("Predict Churn"):

    prediction = model.predict(scaled_input_data, verbose=0)

    churn_probability = float(prediction[0][0])

    st.write(f"### Churn Probability: {churn_probability:.2%}")

    if churn_probability >= 0.5:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is unlikely to churn.")
