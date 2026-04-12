from flask import Flask, jsonify
from flask_cors import CORS
from model import train_model, predict_next_day, get_weekly_data, get_block_data, get_hostel_data, generate_alerts

app = Flask(__name__)
CORS(app)

model = train_model()

@app.route("/")
def home():
    return jsonify({"message": "Smart Campus Energy Optimization System Backend is running"})

@app.route("/api/dashboard")
def dashboard():
    blocks = get_block_data()
    hostels = get_hostel_data()
    weekly = get_weekly_data()

    total_energy = sum(item["energy"] for item in blocks) + sum(item["energy"] for item in hostels)
    predicted = predict_next_day(model)

    return jsonify({
        "totalCampusEnergy": total_energy,
        "academicBlocks": 6,
        "hostels": 18,
        "predictedTomorrow": round(predicted, 2),
        "weeklyAverage": round(sum(item["energy"] for item in weekly) / len(weekly), 2)
    })

@app.route("/api/analytics")
def analytics():
    return jsonify(get_weekly_data())

@app.route("/api/blocks")
def blocks():
    return jsonify(get_block_data())

@app.route("/api/hostels")
def hostels():
    return jsonify(get_hostel_data())

@app.route("/api/prediction")
def prediction():
    predicted = predict_next_day(model)
    return jsonify({
        "predictedEnergy": round(predicted, 2),
        "modelUsed": "Linear Regression",
        "description": "Prediction generated using historical campus energy consumption data."
    })

@app.route("/api/alerts")
def alerts():
    return jsonify(generate_alerts())

@app.route("/api/settings")
def settings():
    return jsonify({
        "smart_energy_monitoring": True,
        "ai_prediction_engine": True,
        "automatic_alerts": True,
        "night_power_saving_mode": False
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)