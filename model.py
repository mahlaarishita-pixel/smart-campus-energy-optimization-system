import pandas as pd
from sklearn.linear_model import LinearRegression
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "energy_data.csv")

def train_model():
    df = pd.read_csv(CSV_PATH)
    X = df[["day_number"]]
    y = df["energy_kwh"]

    model = LinearRegression()
    model.fit(X, y)
    return model

def predict_next_day(model):
    df = pd.read_csv(CSV_PATH)
    next_day = df["day_number"].max() + 1
    prediction = model.predict(pd.DataFrame([[next_day]], columns=["day_number"]))[0]
    return prediction

def get_weekly_data():
    df = pd.read_csv(CSV_PATH)
    latest_7 = df.tail(7).copy()

    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    latest_7["label"] = day_names[:len(latest_7)]

    result = []
    for _, row in latest_7.iterrows():
        result.append({
            "day": row["label"],
            "energy": int(row["energy_kwh"])
        })
    return result

def get_block_data():
    return [
        {"name": "A Block", "energy": 420, "status": "Normal"},
        {"name": "B Block", "energy": 380, "status": "Normal"},
        {"name": "N Block", "energy": 410, "status": "Normal"},
        {"name": "K Block", "energy": 360, "status": "Normal"},
        {"name": "P Block", "energy": 395, "status": "Normal"},
        {"name": "M Block", "energy": 350, "status": "Normal"},
        {"name": "Gobbles Cafeteria", "energy": 280, "status": "Normal"},
        {"name": "Playgrounds", "energy": 120, "status": "Low"},
        {"name": "Security Rooms", "energy": 95, "status": "Low"}
    ]

def get_hostel_data():
    return [
        {"name": "D1 Girls Hostel", "energy": 240, "status": "Normal"},
        {"name": "D2 Girls Hostel", "energy": 235, "status": "Normal"},
        {"name": "D3 Girls Hostel", "energy": 245, "status": "Normal"},
        {"name": "D4 Girls Hostel", "energy": 260, "status": "Normal"},
        {"name": "D5 Girls Hostel", "energy": 250, "status": "Normal"},
        {"name": "D6 Girls Hostel", "energy": 255, "status": "Normal"},
        {"name": "C1 Boys Hostel", "energy": 270, "status": "Normal"},
        {"name": "C2 Boys Hostel", "energy": 265, "status": "Normal"},
        {"name": "C3 Boys Hostel", "energy": 260, "status": "Normal"},
        {"name": "C4 Boys Hostel", "energy": 275, "status": "Normal"},
        {"name": "C5 Boys Hostel", "energy": 280, "status": "Normal"},
        {"name": "C6 Boys Hostel", "energy": 290, "status": "High Usage"},
        {"name": "C7 Boys Hostel", "energy": 285, "status": "Normal"},
        {"name": "C8 Boys Hostel", "energy": 295, "status": "Normal"},
        {"name": "C9 Boys Hostel", "energy": 300, "status": "High Usage"},
        {"name": "C10 Boys Hostel", "energy": 270, "status": "Normal"},
        {"name": "C11 Boys Hostel", "energy": 260, "status": "Normal"},
        {"name": "C12 Boys Hostel", "energy": 275, "status": "Normal"}
    ]

def generate_alerts():
    alerts = []
    for item in get_hostel_data():
        if item["energy"] >= 290:
            alerts.append(f"High energy usage detected in {item['name']}.")

    prediction_value = predict_next_day(train_model())
    if prediction_value > 5500:
        alerts.append("Energy demand expected to increase tomorrow.")

    return alerts