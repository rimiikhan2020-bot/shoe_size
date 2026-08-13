import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("datasets/shoe_size_dataset.csv")

# -----------------------------
# 2. Encode gender
# -----------------------------
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])

# -----------------------------
# 3. Split features / target
# -----------------------------
X = df.drop('shoe_size_us', axis=1)
y = df['shoe_size_us']

# -----------------------------
# 4. Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 5. Scale features
# -----------------------------
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# -----------------------------
# 6. Train model
# -----------------------------
lg = LinearRegression()
lg.fit(X_train, y_train)

# -----------------------------
# 7. Evaluate
# -----------------------------
y_pred = lg.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)

# -----------------------------
# 8. Save artifact (used by app.py)
# -----------------------------
artifact = {
    "model": lg,
    "scaler": sc,
    "label_encoder": le,
    "feature_names": X.columns.tolist(),
    "target_name": "shoe_size_us",
    "r2_score": r2,
}

with open("shoe_size_prediction_artifact.pkl", "wb") as f:
    pickle.dump(artifact, f)

print("\nModel artifact saved successfully as shoe_size_prediction_artifact.pkl")