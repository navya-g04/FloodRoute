import pandas as pd
import numpy as np

np.random.seed(42)

roads = [
    "Majestic-Malleshwaram",
    "Majestic-Vijayanagar",
    "Majestic-Rajajinagar",
    "Majestic-CubbonPark",
    "Majestic-Shivajinagar",
    "Malleshwaram-Rajajinagar",
    "Vijayanagar-Rajajinagar",
    "Rajajinagar-CubbonPark",
    "CubbonPark-Shivajinagar",
    "CubbonPark-Indiranagar",
    "Shivajinagar-Indiranagar",
    "CubbonPark-Jayanagar",
    "Jayanagar-Koramangala",
    "Koramangala-BTMLayout",
    "Indiranagar-Koramangala",
    "Vijayanagar-Jayanagar"
]

data = []

samples_per_road = 600

for road in roads:

    rainfall_base = np.random.uniform(5, 20)
    water_base = np.random.uniform(10, 30)
    traffic_base = np.random.uniform(25, 65)

    previous_rainfall = rainfall_base
    previous_water = water_base

    for time_step in range(samples_per_road):

        # Simulated rainfall pattern
        seasonal = 0.5 + 0.5 * np.sin(
            2 * np.pi * time_step / 120
        )

        rainfall = (
            rainfall_base
            + 35 * seasonal
            + np.random.normal(0, 8)
        )

        rainfall = np.clip(rainfall, 0, 100)

        # Simulated water-level changes
        water_level = (
            water_base
            + 0.55 * rainfall
            + 0.25 * (previous_rainfall - rainfall_base)
            + np.random.normal(0, 6)
        )

        water_level = np.clip(water_level, 0, 100)

        # Simulated traffic conditions
        traffic = (
            traffic_base
            + 18 * seasonal
            + np.random.normal(0, 10)
        )

        traffic = np.clip(traffic, 0, 100)

        # Calculate simulated flood risk
        flood_risk = (
            0.38 * rainfall
            + 0.42 * water_level
            + 0.20 * traffic
            + 0.12 * max(water_level - 45, 0)
            + np.random.normal(0, 5)
        )

        flood_risk = np.clip(flood_risk, 0, 100)

        data.append({
            "time_step": time_step,
            "road": road,
            "rainfall_mm": round(rainfall, 2),
            "water_level_cm": round(water_level, 2),
            "traffic_percent": round(traffic, 2),
            "flood_risk": round(flood_risk, 2)
        })

        previous_rainfall = rainfall
        previous_water = water_level


# Convert data into a DataFrame
df = pd.DataFrame(data)

# Save dataset
df.to_csv("flood_data.csv", index=False)

print("Dataset created successfully!")
print("Total records:", len(df))
print("Saved as flood_data.csv")
print(df.head())
