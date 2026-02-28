import pandas as pd
from sklearn.neighbors import NearestNeighbors
import joblib
import os

df = pd.read_csv("../dataset/diet_dataset.csv")

X = df[["goal", "food_type", "budget", "calories"]]

model = NearestNeighbors(n_neighbors=1)
model.fit(X)

os.makedirs("../models", exist_ok=True)

joblib.dump(model, "../models/diet_model.pkl")
joblib.dump(df, "../models/diet_data.pkl")

print("✅ Diet model trained")