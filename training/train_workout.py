import pandas as pd
from sklearn.neighbors import NearestNeighbors
import joblib
import os

df = pd.read_csv("../dataset/workout_dataset.csv")

X = df[["bmi", "goal", "time_available", "fitness_level"]]

model = NearestNeighbors(n_neighbors=1)
model.fit(X)

os.makedirs("../models", exist_ok=True)

joblib.dump(model, "../models/workout_model.pkl")
joblib.dump(df, "../models/workout_data.pkl")

print("✅ Workout model trained")