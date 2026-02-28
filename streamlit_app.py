import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

st.title("🔥 AI Personalized Fitness Planner")

# -------------------------------
# Load datasets
# -------------------------------
calorie_df = pd.read_csv("dataset/calorie_dataset.csv")
workout_df = pd.read_csv("dataset/workout_dataset.csv")
diet_df = pd.read_csv("dataset/diet_dataset.csv")

# -------------------------------
# Train models dynamically
# -------------------------------

# Calorie Model
X_cal = calorie_df.drop("daily_calories", axis=1)
y_cal = calorie_df["daily_calories"]
calorie_model = LinearRegression()
calorie_model.fit(X_cal, y_cal)

# Workout Model
X_work = workout_df[["bmi", "goal", "time_available", "fitness_level"]]
workout_model = NearestNeighbors(n_neighbors=1)
workout_model.fit(X_work)

# Diet Model
X_diet = diet_df[["goal", "food_type", "budget", "calories"]]
diet_model = NearestNeighbors(n_neighbors=1)
diet_model.fit(X_diet)

# -------------------------------
# User Inputs
# -------------------------------
age = st.number_input("Age", 18, 60)
weight = st.number_input("Weight (kg)", 40, 150)
height = st.number_input("Height (cm)", 140, 210)
gender = st.selectbox("Gender (1=Male, 0=Female)", [1, 0])
activity = st.selectbox("Activity Level (0=Low,1=Moderate,2=High)", [0,1,2])
goal = st.selectbox("Goal (0=Fat Loss, 1=Muscle Gain)", [0,1])
budget = st.number_input("Budget", 50, 500)
food_type = st.selectbox("Food Type (0=Veg, 1=Non-Veg)", [0,1])
time_available = st.selectbox("Workout Time", [20,30,45,60])
fitness_level = st.selectbox("Fitness Level", [0,1,2])

if st.button("Generate Plan"):

    bmi = weight / ((height/100)**2)

    # Calories
    cal_input = np.array([[age, weight, height, gender, activity, goal]])
    maintenance = int(calorie_model.predict(cal_input)[0])
    fat_loss = maintenance - 500
    muscle_gain = maintenance + 300
    target = fat_loss if goal == 0 else muscle_gain

    # Workout
    work_input = np.array([[bmi, goal, time_available, fitness_level]])
    _, index = workout_model.kneighbors(work_input)
    workout_row = workout_df.iloc[index[0][0]]

    # Diet
    diet_input = np.array([[goal, food_type, budget, target]])
    _, index = diet_model.kneighbors(diet_input)
    meal = diet_df.iloc[index[0][0]]

    st.subheader("📊 Calories")
    st.write("Maintenance:", maintenance)
    st.write("Fat Loss:", fat_loss)
    st.write("Muscle Gain:", muscle_gain)
    st.write("🎯 Target:", target)

    st.subheader("🏋️ Workout")
    st.write(workout_row["workout_type"])
    st.write(workout_row["workout_plan"])

    st.subheader("🥗 Meal Plan")
    st.write("Breakfast:", meal["breakfast"])
    st.write("Lunch:", meal["lunch"])
    st.write("Dinner:", meal["dinner"])
    st.write("Snacks:", meal["snacks"])