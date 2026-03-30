import os
import joblib
import streamlit as st
import numpy as np
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.pkl")
model = joblib.load(model_path)

st.title("House Price Prediction App")
st.divider()
st.write("This app uses machine learning for Predicting house Price with given features of the house.For using this app you can enter the input from this UI and then use Predict button.")
st.divider()
bedrooms=st.number_input("Number of bedrooms",min_value=0,value=0)
bathrooms=st.number_input("Number of bathrooms",min_value=0,value=0)
livingarea=st.number_input("Living area",min_value=0,value=2000)
condition=st.number_input("condition",min_value=0,value=3)
numberofschools=st.number_input("Number of schools nearby",min_value=0,value=0)
st.divider()
x=[[bedrooms,bathrooms,livingarea,condition,numberofschools]]
predictbutton=st.button("Predict!")
if predictbutton:
    st.balloons()
    x_array=np.array(x)
    prediction=model.predict(x_array)[0]
    st.write(f"Price Predictions is {prediction:,.2f}")
else:
    st.write("please use Predict button after entering values")
    