from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

app = Flask(__name__)

# ── Model Training (runs once on startup) ──────────────────────────────────
def train_model():
    """Train a simple anomaly detection model on synthetic data."""
    np.random.seed(42)
    n = 500

    # Simulate features: cpu_usage, memory_usage, network_traffic, error_rate
    normal = np.column_stack([
        np.random.normal(40, 10, n),
        np.random.normal(50, 15, n),
        np.random.normal(200, 50, n),
        np.random.normal(0.02, 0.01, n),
    ])
    anomaly = np.column_stack([
        np.random.normal(85, 5, n // 5),
        np.random.normal(90, 5, n // 5),
        np.random.normal(800, 100, n // 5),
        np.random.normal(0.25, 0.05, n // 5),
    ])

    X = np.vstack([normal, anomaly])
    y = np.array([0] * n + [1] * (n // 5))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    return model, scaler


# Load or train model
if os.path.exists("model.pkl"):
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
else:
    model, scaler = train_model()


# ── Routes ─────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "cpu": 80, "memory": 90, "network": 750, "error_rate": 0.3 }
    Returns: { "prediction": "Anomaly", "confidence": 0.92 }
    """
    try:
        data = request.get_json()
        features = np.array([[
            float(data["cpu"]),
            float(data["memory"]),
            float(data["network"]),
            float(data["error_rate"]),
        ]])
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0][pred]

        return jsonify({
            "prediction": "Anomaly Detected" if pred == 1 else "Normal",
            "confidence": round(float(prob), 2),
            "status": "alert" if pred == 1 else "ok"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/batch", methods=["POST"])
def batch_predict():
    """
    POST /batch
    Body: { "data": [ [cpu, memory, network, error_rate], ... ] }
    Returns list of predictions.
    """
    try:
        data = request.get_json()
        df = pd.DataFrame(data["data"], columns=["cpu", "memory", "network", "error_rate"])
        scaled = scaler.transform(df.values)
        preds = model.predict(scaled)
        probs = model.predict_proba(scaled)

        results = [
            {
                "row": i,
                "prediction": "Anomaly Detected" if p == 1 else "Normal",
                "confidence": round(float(probs[i][p]), 2)
            }
            for i, p in enumerate(preds)
        ]
        return jsonify({"results": results, "total": len(results)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "running", "model": "RandomForestClassifier"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
