import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

st.title("Student Course Purchase Prediction")

st.write("Enter student details to predict course purchase.")

age = st.number_input("Age")
study_hours = st.number_input("Study Hours per Week")
courses_completed = st.number_input("Previous Courses Completed")
platform_visits = st.number_input("Platform Visits per Month")
assignment_rate = st.number_input("Assignment Completion Rate")

if st.button("Predict"):

    input_data = np.array([[age, study_hours, courses_completed, platform_visits, assignment_rate]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Student Likely to Purchase Course")
    else:
        st.error("Student Not Likely to Purchase Course")