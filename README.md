# FloodRoute – AI-Based Flood-Aware Route Prediction and Optimization System

## Project Overview
FloodRoute is a Python-based intelligent route-planning prototype that predicts flood risk and recommends safer routes using AI techniques.

## Objectives
- Predict flood risk using an LSTM deep learning model.
- Find efficient routes using the A* search algorithm.
- Compare shortest-distance and AI-recommended routes.
- Provide alternative routes based on simulated traffic and flood conditions.

## Technologies Used
- Python
- Flask
- TensorFlow / Keras
- LSTM
- NetworkX
- Folium
- HTML, CSS and JavaScript
- Pandas and NumPy

## Key Features
- Interactive route-planning dashboard.
- Manual rainfall, traffic and flood-condition controls.
- AI-based flood-risk prediction.
- A* route optimization.
- Alternative route generation.
- Route safety classification.

## Dataset
The project uses a simulated dataset representing road conditions in Bengaluru. It contains rainfall, water level, traffic and flood-risk values.

## AI Agent Workflow
1. Accepts source, destination and road-condition inputs.
2. Predicts flood risk using the trained LSTM model.
3. Calculates route costs.
4. Uses A* search to recommend a route.
5. Displays the recommended route and alternatives.

## How to Run
1. Install the required packages using `pip install -r requirements.txt`.
2. Run `python app.py`.
3. Open the local Flask URL displayed in the terminal.

## Disclaimer
FloodRoute is an academic prototype using simulated road and environmental data. It does not provide live flood alerts or real-world navigation guidance.
