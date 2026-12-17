# STEP 2: Open the website.     Run: streamlit run app.py
import sqlite3
import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.pkl")           # the model saved by train.py

# Database: one table to save the results
db = sqlite3.connect("students.db")
db.execute("CREATE TABLE IF NOT EXISTS results (name TEXT, risk INTEGER, level TEXT)")

st.title("EduPredict")
st.write("Find out early if a student is at risk of failing.")

# 1. Take the student's details
name = st.text_input("Student name")
marks = st.number_input("First-term marks (out of 20)", 0, 20, 10)
failures = st.number_input("Classes failed before (0 to 3)", 0, 3, 0)
absences = st.number_input("Absences", 0, 93, 4)
study = st.slider("Weekly study time (1 = under 2 hours, 4 = over 10 hours)", 1, 4, 2)
goout = st.slider("Going out with friends (1 = very little, 5 = a lot)", 1, 5, 3)

if st.button("Check risk"):
    # 2. Ask the model for the chance of failing
    student = pd.DataFrame([[marks, failures, absences, study, goout]],
                           columns=["G1", "failures", "absences", "studytime", "goout"])
    risk = round(model.predict_proba(student)[0][1] * 100)

    # 3. Show the result
    if risk >= 50:
        level = "High risk"
        st.error(f"{level}: {risk}%. This student needs help now.")
    else:
        level = "Low risk"
        st.success(f"{level}: {risk}%. Keep it up.")

    # 4. Save it in the database
    db.execute("INSERT INTO results VALUES (?, ?, ?)", (name, risk, level))
    db.commit()

# 5. Show all saved students
st.subheader("Saved students")
st.dataframe(pd.read_sql("SELECT * FROM results", db))
