from flask import Flask, render_template, request
import networkx as nx
import folium
import math
import webbrowser
import threading
import os
import re

import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model


app = Flask(__name__)

# ==========================================
# PATHS AND MODEL SETTINGS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "flood_lstm.keras")
FEATURE_SCALER_PATH = os.path.join(BASE_DIR, "feature_scaler.pkl")
TARGET_SCALER_PATH = os.path.join(BASE_DIR, "target_scaler.pkl")
DATASET_PATH = os.path.join(BASE_DIR, "flood_data.csv")

TIME_STEPS = 6

FEATURE_COLUMNS = [
    "rainfall_mm",
    "water_level_cm",
    "traffic_percent"
]

lstm_model = None
feature_scaler = None
target_scaler = None
road_histories = {}


# ==========================================
# SIMULATED BENGALURU ROAD NETWORK
# ==========================================

places = {
    "Majestic": (12.9767, 77.5713),
    "Malleshwaram": (13.0031, 77.5643),
    "Vijayanagar": (12.9719, 77.5350),
    "Rajajinagar": (12.9910, 77.5550),
    "Cubbon Park": (12.9763, 77.5929),
    "Indiranagar": (12.9784, 77.6408),
    "Shivajinagar": (12.9857, 77.6057),
    "Jayanagar": (12.9250, 77.5838),
    "Koramangala": (12.9352, 77.6245),
    "BTM Layout": (12.9166, 77.6101)
}

roads = [
    ("Majestic", "Malleshwaram", 20),
    ("Majestic", "Rajajinagar", 15),
    ("Majestic", "Cubbon Park", 35),
    ("Majestic", "Vijayanagar", 10),
    ("Majestic", "Shivajinagar", 10),
    ("Malleshwaram", "Rajajinagar", 25),
    ("Rajajinagar", "Vijayanagar", 20),
    ("Rajajinagar", "Cubbon Park", 30),
    ("Cubbon Park", "Shivajinagar", 65),
    ("Cubbon Park", "Indiranagar", 15),
    ("Shivajinagar", "Indiranagar", 20),
    ("Cubbon Park", "Jayanagar", 25),
    ("Jayanagar", "Koramangala", 20),
    ("Koramangala", "BTM Layout", 15),
    ("Indiranagar", "Koramangala", 30),
    ("Vijayanagar", "Jayanagar", 40)
]


# ==========================================
# NORMALIZE ROAD NAMES
# ==========================================

def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def normalize_road_name(name):
    name = str(name).lower()
    name = re.sub(r"\b(to|and|road|between)\b", " ", name)
    return re.sub(r"[^a-z0-9]", "", name)


# ==========================================
# LOAD LSTM MODEL AND DATASET
# ==========================================

def load_lstm_resources():

    global lstm_model
    global feature_scaler
    global target_scaler
    global road_histories

    try:

        required_files = [
            MODEL_PATH,
            FEATURE_SCALER_PATH,
            TARGET_SCALER_PATH,
            DATASET_PATH
        ]

        for file_path in required_files:

            if not os.path.exists(file_path):
                raise FileNotFoundError(
                    f"Required file not found: {os.path.basename(file_path)}"
                )

        lstm_model = load_model(MODEL_PATH)

        feature_scaler = joblib.load(FEATURE_SCALER_PATH)
        target_scaler = joblib.load(TARGET_SCALER_PATH)

        df = pd.read_csv(DATASET_PATH)

        required_columns = [
            "time_step",
            "road",
            "rainfall_mm",
            "water_level_cm",
            "traffic_percent",
            "flood_risk"
        ]

        for column in required_columns:

            if column not in df.columns:
                raise ValueError(
                    f"Dataset is missing column: {column}"
                )

        if df.empty:
            raise ValueError("Flood dataset is empty.")

        road_histories = {}

        for road_name, road_df in df.groupby("road"):

            road_df = road_df.sort_values("time_step")

            road_key = normalize_road_name(road_name)

            road_histories[road_key] = (
                road_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            )

        print("\nLSTM model loaded successfully!")
        print("Feature and target scalers loaded!")
        print("Dataset loaded successfully!")
        print("Dataset rows:", len(df))
        print("Road histories:", len(road_histories))

    except Exception as error:

        lstm_model = None
        feature_scaler = None
        target_scaler = None
        road_histories = {}

        print("LSTM loading failed:", str(error))
        print("Using simulated flood-risk fallback.")


# ==========================================
# FIND DATASET HISTORY FOR A ROAD
# ==========================================

def get_road_history(road_start, road_end):

    start_key = normalize_name(road_start)
    end_key = normalize_name(road_end)

    possible_names = [
        start_key + end_key,
        end_key + start_key
    ]

    for road_key in possible_names:

        if road_key in road_histories:
            return road_histories[road_key]

    for road_key, history in road_histories.items():

        if start_key in road_key and end_key in road_key:
            return history

    return None


# ==========================================
# LSTM FLOOD-RISK PREDICTION
# ==========================================

def predict_road_risk(
    road_start,
    road_end,
    traffic=0,
    rain=0,
    flood=0,
    base_risk=20,
    verbose=False
):

    fallback_risk = min(
        100,
        base_risk + rain * 0.30 + flood * 0.50
    )

    if (
        lstm_model is None
        or feature_scaler is None
        or target_scaler is None
    ):

        if verbose:
            print("LSTM unavailable; using fallback.")

        return fallback_risk

    history = get_road_history(road_start, road_end)

    if history is None or len(history) == 0:

        if verbose:
            print(f"No dataset history for {road_start} - {road_end}")

        return fallback_risk

    try:

        sequence = history[-TIME_STEPS:].copy()

        if len(sequence) < TIME_STEPS:

            missing = TIME_STEPS - len(sequence)

            repeated = np.repeat(
                sequence[0:1],
                missing,
                axis=0
            )

            sequence = np.vstack([
                repeated,
                sequence
            ])

        sequence[-1, 0] = rain
        sequence[-1, 1] = flood
        sequence[-1, 2] = traffic

        scaled_sequence = feature_scaler.transform(sequence)

        model_input = np.expand_dims(
            scaled_sequence,
            axis=0
        )

        scaled_prediction = lstm_model.predict(
            model_input,
            verbose=0
        )

        prediction = target_scaler.inverse_transform(
            scaled_prediction.reshape(-1, 1)
        )

        predicted_risk = float(prediction[0][0])

        predicted_risk = max(
            0,
            min(100, predicted_risk)
        )

        if verbose:

            print(
                f"LSTM prediction: {road_start} - {road_end}: "
                f"{predicted_risk:.2f}%"
            )

        return predicted_risk

    except Exception as error:

        print(
            "Road prediction error:",
            road_start,
            road_end,
            str(error)
        )

        return fallback_risk


# ==========================================
# DISTANCE CALCULATION
# ==========================================

def haversine(point1, point2):

    lat1, lon1 = point1
    lat2, lon2 = point2

    radius = 6371

    lat1 = math.radians(lat1)
    lat2 = math.radians(lat2)

    dlat = lat2 - lat1
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    return 2 * radius * math.asin(math.sqrt(a))


# ==========================================
# BUILD GRAPH USING LSTM RISK
# ==========================================

def build_graph(traffic=0, rain=0, flood=0):

    graph = nx.Graph()

    for name, coordinates in places.items():

        graph.add_node(
            name,
            coordinates=coordinates
        )

    for road_start, road_end, base_risk in roads:

        distance = haversine(
            places[road_start],
            places[road_end]
        )

        predicted_risk = predict_road_risk(
            road_start,
            road_end,
            traffic=traffic,
            rain=rain,
            flood=flood,
            base_risk=base_risk
        )

        traffic_factor = 1 + (traffic / 100) * 0.8
        flood_factor = 1 + predicted_risk / 25

        cost = distance * traffic_factor * flood_factor

        graph.add_edge(
            road_start,
            road_end,
            distance=distance,
            base_risk=base_risk,
            risk=predicted_risk,
            cost=cost
        )

    return graph


# ==========================================
# AUTOMATIC SIMULATED CONDITIONS
# ==========================================

def get_automatic_conditions(start, destination):

    graph = nx.Graph()

    for name in places:
        graph.add_node(name)

    for road_start, road_end, base_risk in roads:

        distance = haversine(
            places[road_start],
            places[road_end]
        )

        graph.add_edge(
            road_start,
            road_end,
            distance=distance,
            base_risk=base_risk
        )

    baseline_route = nx.shortest_path(
        graph,
        source=start,
        target=destination,
        weight="distance"
    )

    route_risks = []
    route_distances = []

    for i in range(len(baseline_route) - 1):

        road_data = graph[
            baseline_route[i]
        ][
            baseline_route[i + 1]
        ]

        route_risks.append(road_data["base_risk"])
        route_distances.append(road_data["distance"])

    average_risk = (
        sum(route_risks) / len(route_risks)
        if route_risks else 0
    )

    route_length = sum(route_distances)
    number_of_roads = len(route_distances)

    traffic = round(min(
        100,
        15 + average_risk * 0.45 + number_of_roads * 3
    ))

    rain = round(min(
        100,
        10 + average_risk * 0.55
    ))

    flood = round(min(
        100,
        average_risk * 0.75 + route_length * 2
    ))

    return {
        "traffic": traffic,
        "rain": rain,
        "flood": flood
    }


# ==========================================
# A* HEURISTIC
# ==========================================

def heuristic(node, destination):

    return haversine(
        places[node],
        places[destination]
    )


# ==========================================
# ROUTE DETAILS
# ==========================================

def get_route_details(graph, route):

    total_distance = 0
    total_cost = 0
    risk_values = []

    for i in range(len(route) - 1):

        road_data = graph[
            route[i]
        ][
            route[i + 1]
        ]

        total_distance += road_data["distance"]
        total_cost += road_data["cost"]
        risk_values.append(road_data["risk"])

    average_risk = (
        sum(risk_values) / len(risk_values)
        if risk_values else 0
    )

    return {
        "route": list(route),
        "distance": total_distance,
        "average_risk": average_risk,
        "cost": total_cost
    }


# ==========================================
# ALTERNATIVE ROUTE SUGGESTIONS
# ==========================================

def get_alternative_routes(
    graph,
    start,
    destination,
    recommended_route,
    limit=3
):
    """
    Finds up to three different routes using
    NetworkX shortest_simple_paths.

    Routes are ranked by the combined route cost.
    The AI recommended route is excluded.
    """

    alternatives = []

    try:

        path_generator = nx.shortest_simple_paths(
            graph,
            source=start,
            target=destination,
            weight="cost"
        )

        for path in path_generator:

            if path == recommended_route:
                continue

            details = get_route_details(graph, path)

            details["safety"] = get_safety_rating(
                details["average_risk"]
            )

            alternatives.append(details)

            if len(alternatives) >= limit:
                break

    except nx.NetworkXNoPath:
        return []

    except Exception as error:
        print("Alternative route error:", str(error), flush=True)

    return alternatives


# ==========================================
# SHORTEST VS AI-RECOMMENDED ROUTE
# ==========================================

def compare_routes(
    start,
    destination,
    traffic=0,
    rain=0,
    flood=0
):

    graph = build_graph(
        traffic=traffic,
        rain=rain,
        flood=flood
    )

    shortest_route = nx.shortest_path(
        graph,
        source=start,
        target=destination,
        weight="distance"
    )

    recommended_route = nx.astar_path(
        graph,
        source=start,
        target=destination,
        heuristic=heuristic,
        weight="cost"
    )

    shortest_details = get_route_details(
        graph,
        shortest_route
    )

    recommended_details = get_route_details(
        graph,
        recommended_route
    )

    alternative_routes = get_alternative_routes(
        graph,
        start,
        destination,
        recommended_route,
        limit=3
    )

    if shortest_route == recommended_route:

        explanation = (
            "Both calculations selected the same route. "
            "It has the shortest distance and the lowest "
            "combined travel cost among the available routes."
        )

    else:

        explanation = (
            "The AI agent selected a different route from "
            "the shortest-distance option. A* selected it "
            "because its combined distance, traffic and "
            "predicted flood-risk cost is lower."
        )

    print("\n========== ROUTE COMPARISON ==========", flush=True)

    print("Starting Point:", start, flush=True)
    print("Destination:", destination, flush=True)

    print("\nSHORTEST DISTANCE ROUTE", flush=True)
    print("Route:", shortest_details["route"], flush=True)
    print("Distance:", round(shortest_details["distance"], 2), "km")
    print("Average Risk:", round(shortest_details["average_risk"], 2), "%")

    print("\nAI RECOMMENDED ROUTE", flush=True)
    print("Route:", recommended_details["route"], flush=True)
    print("Distance:", round(recommended_details["distance"], 2), "km")
    print("Average Risk:", round(recommended_details["average_risk"], 2), "%")
    print("Combined Cost:", round(recommended_details["cost"], 2))

    print("\nALTERNATIVE ROUTES", flush=True)

    for index, alternative in enumerate(alternative_routes, start=1):

        print(
            f"{index}. {' -> '.join(alternative['route'])} | "
            f"{alternative['distance']:.2f} km | "
            f"Risk: {alternative['average_risk']:.2f}% | "
            f"Cost: {alternative['cost']:.2f}",
            flush=True
        )

    print("\nAI Explanation:", explanation, flush=True)
    print("======================================\n", flush=True)

    return {
        "shortest": shortest_details,
        "recommended": recommended_details,
        "alternatives": alternative_routes,
        "explanation": explanation
    }


# ==========================================
# FLOOD RISK COLOUR
# ==========================================

def risk_colour(risk):

    if risk < 30:
        return "green"

    elif risk < 60:
        return "orange"

    return "red"


# ==========================================
# ROUTE SAFETY RATING
# ==========================================

def get_safety_rating(risk):

    if risk < 30:

        return {
            "label": "LOW",
            "description": "Lower predicted flood risk",
            "color": "green"
        }

    elif risk < 60:

        return {
            "label": "MODERATE",
            "description": "Moderate predicted flood risk",
            "color": "orange"
        }

    return {
        "label": "HIGH",
        "description": "High predicted flood risk",
        "color": "red"
    }


# ==========================================
# CREATE INTERACTIVE FOLIUM MAP
# ==========================================

def create_map(
    route=None,
    start=None,
    destination=None,
    traffic=0,
    rain=0,
    flood=0,
    alternative_routes=None
):

    road_map = folium.Map(
        location=[12.9650, 77.5900],
        zoom_start=12
    )

    graph = build_graph(
        traffic=traffic,
        rain=rain,
        flood=flood
    )

    # Draw all road segments.
    for road_start, road_end, base_risk in roads:

        road_data = graph[road_start][road_end]
        predicted_risk = road_data["risk"]

        folium.PolyLine(
            [
                places[road_start],
                places[road_end]
            ],
            color=risk_colour(predicted_risk),
            weight=5,
            opacity=0.65,
            tooltip=(
                f"{road_start} to {road_end} | "
                f"Predicted risk: {predicted_risk:.1f}%"
            )
        ).add_to(road_map)

    # Draw alternative routes first.
    if alternative_routes:

        alternative_colors = [
            "#f0a12b",
            "#a78bfa",
            "#22b8a7"
        ]

        for index, alternative in enumerate(alternative_routes):

            route_coordinates = [
                places[name] for name in alternative["route"]
            ]

            color = alternative_colors[
                index % len(alternative_colors)
            ]

            folium.PolyLine(
                route_coordinates,
                color=color,
                weight=6,
                opacity=0.85,
                dash_array="8, 8",
                tooltip=(
                    f"Alternative {index + 1} | "
                    f"Risk: {alternative['average_risk']:.1f}%"
                )
            ).add_to(road_map)

    # Draw AI recommended route on top.
    if route:

        route_coordinates = [
            places[name] for name in route
        ]

        folium.PolyLine(
            route_coordinates,
            color="blue",
            weight=8,
            opacity=0.95,
            tooltip="AI Recommended A* Route"
        ).add_to(road_map)

    # Add location markers.
    for name, coordinates in places.items():

        if name == start:
            colour = "green"

        elif name == destination:
            colour = "blue"

        else:
            colour = "gray"

        folium.Marker(
            location=coordinates,
            tooltip=name,
            popup=name,
            icon=folium.Icon(color=colour)
        ).add_to(road_map)

    return road_map._repr_html_()


# ==========================================
# VALIDATE SLIDER VALUES
# ==========================================

def get_slider_value(name, default=0):

    try:

        value = int(request.form.get(name, default))

        return max(0, min(100, value))

    except (ValueError, TypeError):

        return default


# ==========================================
# FLASK HOME PAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    start = "Majestic"
    destination = "Koramangala"

    route = None
    distance = None
    average_risk = None
    total_cost = None
    message = None

    mode = "automatic"

    shortest_route = None
    shortest_distance = None
    shortest_average_risk = None

    recommended_route = None
    recommended_distance = None
    recommended_average_risk = None
    recommended_cost = None

    ai_explanation = None
    safety_rating = None

    # New variable for alternative routes.
    alternative_routes = []

    conditions = get_automatic_conditions(
        start,
        destination
    )

    traffic = conditions["traffic"]
    rain = conditions["rain"]
    flood = conditions["flood"]

    if request.method == "POST":

        start = request.form.get(
            "start",
            "Majestic"
        )

        destination = request.form.get(
            "destination",
            "Koramangala"
        )

        mode = request.form.get(
            "mode",
            "automatic"
        )

        if start not in places:
            start = "Majestic"

        if destination not in places:
            destination = "Koramangala"

        if mode == "manual":

            traffic = get_slider_value("traffic", 0)
            rain = get_slider_value("rain", 0)
            flood = get_slider_value("flood", 0)

        else:

            conditions = get_automatic_conditions(
                start,
                destination
            )

            traffic = conditions["traffic"]
            rain = conditions["rain"]
            flood = conditions["flood"]

            mode = "automatic"

        if start == destination:

            message = (
                "Choose different starting and "
                "destination locations."
            )

        else:

            try:

                comparison = compare_routes(
                    start,
                    destination,
                    traffic=traffic,
                    rain=rain,
                    flood=flood
                )

                shortest_details = comparison["shortest"]
                recommended_details = comparison["recommended"]

                shortest_route = shortest_details["route"]
                shortest_distance = shortest_details["distance"]
                shortest_average_risk = shortest_details["average_risk"]

                recommended_route = recommended_details["route"]
                recommended_distance = recommended_details["distance"]
                recommended_average_risk = recommended_details["average_risk"]
                recommended_cost = recommended_details["cost"]

                alternative_routes = comparison["alternatives"]

                ai_explanation = comparison["explanation"]

                route = recommended_route
                distance = recommended_distance
                average_risk = recommended_average_risk
                total_cost = recommended_cost

                safety_rating = get_safety_rating(
                    recommended_average_risk
                )

            except nx.NetworkXNoPath:

                message = (
                    "No route found between these locations."
                )

            except Exception as error:

                message = (
                    "Route calculation error: " + str(error)
                )

                print(message, flush=True)

    map_html = create_map(
        route=route,
        start=start,
        destination=destination,
        traffic=traffic,
        rain=rain,
        flood=flood,
        alternative_routes=alternative_routes
    )

    return render_template(
        "index.html",

        places=places,
        start=start,
        destination=destination,

        route=route,
        distance=distance,
        average_risk=average_risk,
        total_cost=total_cost,

        shortest_route=shortest_route,
        shortest_distance=shortest_distance,
        shortest_average_risk=shortest_average_risk,

        recommended_route=recommended_route,
        recommended_distance=recommended_distance,
        recommended_average_risk=recommended_average_risk,
        recommended_cost=recommended_cost,

        alternative_routes=alternative_routes,

        ai_explanation=ai_explanation,
        safety_rating=safety_rating,

        message=message,
        map_html=map_html,

        traffic=traffic,
        rain=rain,
        flood=flood,
        mode=mode
    )


# ==========================================
# LSTM VERIFICATION
# ==========================================

def test_lstm_road_matching():

    print("\n========== LSTM ROAD MATCH TEST ==========")

    matched_count = 0

    for road_start, road_end, base_risk in roads:

        history = get_road_history(
            road_start,
            road_end
        )

        if history is not None and len(history) > 0:

            matched_count += 1
            status = "MATCHED"
            record_count = len(history)

        else:

            status = "NO MATCH"
            record_count = 0

        print(
            f"{road_start} - {road_end}: "
            f"{status} | Records: {record_count}",
            flush=True
        )

    print("------------------------------------------")
    print(f"Matched roads: {matched_count}/{len(roads)}")
    print("==========================================\n")


def test_lstm_prediction():

    print("\n========== LSTM PREDICTION TEST ==========")

    test_risk = predict_road_risk(
        "Majestic",
        "Malleshwaram",
        traffic=45,
        rain=35,
        flood=25,
        base_risk=20,
        verbose=True
    )

    print(
        f"Test risk result: {test_risk:.2f}%",
        flush=True
    )

    print("==========================================\n")


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    load_lstm_resources()

    test_lstm_road_matching()
    test_lstm_prediction()

    def open_browser():

        try:

            chrome_paths = [
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                os.path.expandvars(
                    r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
                )
            ]

            for chrome_path in chrome_paths:

                if os.path.exists(chrome_path):

                    webbrowser.register(
                        "floodroute_chrome",
                        None,
                        webbrowser.BackgroundBrowser(chrome_path)
                    )

                    webbrowser.get(
                        "floodroute_chrome"
                    ).open("http://127.0.0.1:5000")

                    return

            webbrowser.open("http://127.0.0.1:5000")

        except Exception as error:

            print("Browser opening error:", str(error))
            webbrowser.open("http://127.0.0.1:5000")

    threading.Timer(2, open_browser).start()

    app.run(
        debug=True,
        use_reloader=False
    )