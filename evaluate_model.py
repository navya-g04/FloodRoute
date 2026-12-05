
import pandas as pd
import numpy as np
import joblib

from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ------------------------------------------
# 1. LOAD DATA AND SAVED MODEL
# ------------------------------------------

print("Loading dataset and trained model...")

df = pd.read_csv("flood_data.csv")

model = load_model("flood_lstm.keras", compile=False)

feature_scaler = joblib.load("feature_scaler.pkl")
target_scaler = joblib.load("target_scaler.pkl")

feature_columns = [
    "rainfall_mm",
    "water_level_cm",
    "traffic_percent"
]

target_column = "flood_risk"
TIME_STEPS = 6

# ------------------------------------------
# 2. PREPARE VALIDATION SEQUENCES
# ------------------------------------------

X_val_raw = []
y_val_raw = []

for road_name, road_data in df.groupby("road"):

    road_data = road_data.sort_values("time_step")

    features = road_data[feature_columns].values
    targets = road_data[target_column].values

    split_index = int(len(road_data) * 0.8)

    for i in range(split_index, len(road_data)):

        X_val_raw.append(
            features[i - TIME_STEPS:i]
        )

        y_val_raw.append(targets[i])

X_val_raw = np.array(X_val_raw)
y_val_raw = np.array(y_val_raw).reshape(-1, 1)

print("Validation samples:", len(X_val_raw))

# ------------------------------------------
# 3. SCALE VALIDATION FEATURES
# ------------------------------------------

X_val = feature_scaler.transform(
    X_val_raw.reshape(-1, len(feature_columns))
)

X_val = X_val.reshape(X_val_raw.shape)

y_val_scaled = target_scaler.transform(y_val_raw)

# ------------------------------------------
# 4. PREDICT FLOOD RISK
# ------------------------------------------

print("\nGenerating predictions...")

predictions_scaled = model.predict(
    X_val,
    verbose=0
)

# Convert predictions back to percentage scale
predictions = target_scaler.inverse_transform(
    predictions_scaled
)

actual_values = target_scaler.inverse_transform(
    y_val_scaled
)

# ------------------------------------------
# 5. CALCULATE EVALUATION METRICS
# ------------------------------------------

mae = mean_absolute_error(
    actual_values,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(actual_values, predictions)
)

print("\n================================")
print("FLOODROUTE MODEL EVALUATION")
print("================================")

print("MAE:", round(mae, 2), "percentage points")
print("RMSE:", round(rmse, 2), "percentage points")

print("\nEvaluation completed successfully!")
