from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load models
calorie_model = joblib.load("models/calorie_model.pkl")
workout_model = joblib.load("models/workout_model.pkl")
workout_data = joblib.load("models/workout_data.pkl")
diet_model = joblib.load("models/diet_model.pkl")
diet_data = joblib.load("models/diet_data.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    age = int(request.form['age'])
    weight = float(request.form['weight'])
    height = float(request.form['height'])
    gender = int(request.form['gender'])
    activity = int(request.form['activity'])
    goal = int(request.form['goal'])
    budget = int(request.form['budget'])
    food_type = int(request.form['food_type'])
    time_available = int(request.form['time'])
    fitness_level = int(request.form['fitness'])

    bmi = weight / ((height/100) ** 2)

    # 🔥 Maintenance Calories
    calorie_input = np.array([[age, weight, height, gender, activity, goal]])
    maintenance_calories = int(calorie_model.predict(calorie_input)[0])

    fat_loss_calories = maintenance_calories - 500
    muscle_gain_calories = maintenance_calories + 300

    if goal == 0:
        target_calories = fat_loss_calories
    else:
        target_calories = muscle_gain_calories

    # 🏋️ Workout Recommendation
    workout_input = np.array([[bmi, goal, time_available, fitness_level]])
    distance, index = workout_model.kneighbors(workout_input)
    workout_row = workout_data.iloc[index[0][0]]

    workout_type = workout_row["workout_type"]
    workout_plan = workout_row["workout_plan"]

    # 🥗 Diet Recommendation
    diet_input = np.array([[goal, food_type, budget, target_calories]])
    distance, index = diet_model.kneighbors(diet_input)
    meal = diet_data.iloc[index[0][0]]

    return render_template("result.html",
                           maintenance=maintenance_calories,
                           fat_loss=fat_loss_calories,
                           muscle_gain=muscle_gain_calories,
                           target=target_calories,
                           bmi=round(bmi,2),
                           workout_type=workout_type,
                           workout_plan=workout_plan,
                           breakfast=meal["breakfast"],
                           lunch=meal["lunch"],
                           dinner=meal["dinner"],
                           snacks=meal["snacks"])

if __name__ == "__main__":
    app.run(debug=True)