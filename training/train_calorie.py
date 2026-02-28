import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib
import os

df = pd.read_csv("../dataset/calorie_dataset.csv")

X = df.drop("daily_calories", axis=1)
y = df["daily_calories"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

os.makedirs("../models", exist_ok=True)
joblib.dump(model, "../models/calorie_model.pkl")

print("✅ Calorie model trained")
