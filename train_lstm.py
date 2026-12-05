
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ------------------------------------------
# 1. SET RANDOM SEED
# ------------------------------------------

np.random.seed(42)
tf.random.set_seed(42)

# ------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------

print("Loading flood dataset...")

df = pd.read_csv("flood_data.csv")

print("Dataset loaded!")
print("Dataset shape:", df.shape)

# Input features
feature_columns = [
    "rainfall_mm",
    "water_level_cm",
    "traffic_percent"
]

# Output target
target_column = "flood_risk"

# ------------------------------------------
# 3. PREPARE TIME SERIES SEQUENCES
# ------------------------------------------

TIME_STEPS = 6

X_train_raw = []
y_train_raw = []

X_val_raw = []
y_val_raw = []

# Process each road separately
for road_name, road_data in df.groupby("road"):

    road_data = road_data.sort_values("time_step")

    features = road_data[feature_columns].values
    targets = road_data[target_column].values

    # 80% training data
    split_index = int(len(road_data) * 0.8)

    # Training sequences
    for i in range(TIME_STEPS, split_index):

        X_train_raw.append(
            features[i - TIME_STEPS:i]
        )

        y_train_raw.append(
            targets[i]
        )

    # Validation sequences
    for i in range(split_index, len(road_data)):

        X_val_raw.append(
            features[i - TIME_STEPS:i]
        )

        y_val_raw.append(
            targets[i]
        )

X_train_raw = np.array(X_train_raw)
y_train_raw = np.array(y_train_raw)

X_val_raw = np.array(X_val_raw)
y_val_raw = np.array(y_val_raw)

print("Training data shape:", X_train_raw.shape)
print("Validation data shape:", X_val_raw.shape)

# ------------------------------------------
# 4. SCALE DATA
# ------------------------------------------

print("Scaling data...")

feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

# Fit scaler using training data only
feature_scaler.fit(
    X_train_raw.reshape(-1, len(feature_columns))
)

target_scaler.fit(
    y_train_raw.reshape(-1, 1)
)

# Transform training features
X_train = feature_scaler.transform(
    X_train_raw.reshape(-1, len(feature_columns))
)

X_train = X_train.reshape(
    X_train_raw.shape
)

# Transform training targets
y_train = target_scaler.transform(
    y_train_raw.reshape(-1, 1)
)

# Transform validation features
X_val = feature_scaler.transform(
    X_val_raw.reshape(-1, len(feature_columns))
)

X_val = X_val.reshape(
    X_val_raw.shape
)

# Transform validation targets
y_val = target_scaler.transform(
    y_val_raw.reshape(-1, 1)
)

print("Scaling completed!")

# ------------------------------------------
# 5. BUILD LSTM MODEL
# ------------------------------------------

print("Building LSTM model...")

model = Sequential([

    LSTM(
        64,
        input_shape=(
            TIME_STEPS,
            len(feature_columns)
        ),
        return_sequences=True
    ),

    Dropout(0.2),

    LSTM(32),

    Dropout(0.2),

    Dense(
        16,
        activation="relu"
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="mean_squared_error",
    metrics=["mae"]
)

model.summary()

# ------------------------------------------
# 6. TRAIN MODEL
# ------------------------------------------

print("Starting LSTM training...")

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping],
    verbose=1
)

# ------------------------------------------
# 7. EVALUATE MODEL
# ------------------------------------------

print("Evaluating model...")

loss, mae = model.evaluate(
    X_val,
    y_val,
    verbose=0
)

print("\nModel evaluation completed!")
print("Validation Loss:", round(loss, 4))
print("Validation MAE:", round(mae, 4))

# ------------------------------------------
# 8. SAVE TRAINED MODEL
# ------------------------------------------

print("Saving trained model...")

model.save("flood_lstm.keras")

joblib.dump(
    feature_scaler,
    "feature_scaler.pkl"
)

joblib.dump(
    target_scaler,
    "target_scaler.pkl"
)

# ------------------------------------------
# 9. FINISHED
# ------------------------------------------

print("\n================================")
print("LSTM TRAINING COMPLETED!")
print("================================")

print("Created flood_lstm.keras")
print("Created feature_scaler.pkl")
print("Created target_scaler.pkl")
