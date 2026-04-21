import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ---------------- LOAD DATA ----------------
df = pd.read_csv("car_price.csv")

# ---------------- BASIC CLEANING ----------------
df["Accident_History"] = df["Accident_History"].fillna("None")

text_cols = ["Brand", "Model", "Fuel_Type", "Transmission", "Accident_History", "Condition"]
for col in text_cols:
    df[col] = df[col].str.lower().str.strip()

# ---------------- GLOBAL PRICE MEAN ----------------
global_price_mean = df["Price_NPR"].mean()

# ---------------- TARGET ENCODING ----------------
brand_price_map = df.groupby("Brand")["Price_NPR"].mean()
model_price_map = df.groupby("Model")["Price_NPR"].mean()

df["Brand_TE"] = df["Brand"].map(brand_price_map).fillna(global_price_mean)
df["Model_TE"] = df["Model"].map(model_price_map).fillna(global_price_mean)

# ---------------- ENCODE CONDITION ----------------
condition_map = {"poor":0, "fair":1, "good":2, "excellent":3}
df["Condition"] = df["Condition"].map(condition_map)

# ---------------- ENCODE ACCIDENT HISTORY ----------------
accident_map = {"none":0, "minor":1, "major":2}
df["Accident_History"] = df["Accident_History"].map(accident_map)

# ---------------- ENCODE OTHER CATEGORICAL ----------------
fuel_map = {"petrol":0, "diesel":1, "electric":2, "hybrid":3}
df["Fuel_Type"] = df["Fuel_Type"].map(fuel_map)

df["Transmission"] = df["Transmission"].map({"manual":0, "automatic":1})

# ---------------- ADVANCED FEATURE ENGINEERING ----------------
df["Owner_Score"] = 1 / df["Owner_History"]
df["KM_Log"] = np.log1p(df["KM_Driven"])
df["EV_Boost"] = df["EV_Range_km"] * (df["Fuel_Type"] == 2)

# ---------------- DROP UNUSED ----------------
df = df.drop(["Brand", "Model", "KM_Driven"], axis=1)

# ---------------- FINAL NaN SAFETY ----------------
for col in df.columns:
    df[col] = df[col].fillna(df[col].median())

# ---------------- FEATURES & TARGET ----------------
X = df.drop("Price_NPR", axis=1)
y = df["Price_NPR"]

# ---------------- TRAIN / TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL ----------------
model = GradientBoostingRegressor(
    n_estimators=450,
    learning_rate=0.04,
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------- EVALUATION ----------------
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
KO
print("MODEL PERFORMANCE")
print("R² Score:", r2)
print("Mean Absolute Error (NPR):", mae)

# ---------------- SAVE ----------------
joblib.dump(model, "car_price_model_final.pkl")
joblib.dump(brand_price_map.to_dict(), "brand_price_map.pkl")
joblib.dump(model_price_map.to_dict(), "model_price_map.pkl")
joblib.dump(X.columns.tolist(), "model_features.pkl")

print("Final model saved")
