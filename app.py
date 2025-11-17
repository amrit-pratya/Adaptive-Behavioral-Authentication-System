import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model

# --- Configuration ---
app = Flask(__name__)
CORS(app) 

# --- Phase 1: Data Logging ---
RAW_DATA_FILE = "behavioral_data.jsonl" 

@app.route("/log_data", methods=["POST"])
def log_data():
    """ (From Phase 1) Saves raw behavioral data """
    data = request.get_json()
    user_id = data.get("user_id")
    events = data.get("events", [])
    
    if not user_id or not events:
        return jsonify({"status": "error", "message": "Missing data"}), 400

    print(f"(Log Data) Received batch of {len(events)} events for user '{user_id}'")
    try:
        with open(RAW_DATA_FILE, "a") as f:
            for event in events:
                event["user_id"] = user_id
                f.write(json.dumps(event) + "\n")
    except Exception as e:
        return jsonify({"status": "error", "message": f"File write error: {e}"}), 500

    return jsonify({"status": "success", "events_logged": len(events)})

# ==============================================================================
# --- PHASE 3: REAL-TIME ANOMALY DETECTION ENGINE ---
# ==============================================================================

# --- Load Model and Scaler at Startup ---
try:
    print("Loading behavioral profile (model and scaler)...")
    model = load_model("autoencoder_model.h5")
    scaler = joblib.load("scaler.joblib")
    # This is the exact order of features our model was trained on
    FEATURE_COLUMNS = [
        'key_event_count', 'mean_dwell_time', 'std_dwell_time',
        'mean_flight_time', 'std_flight_time', 'backspace_count',
        'mouse_event_count', 'mean_mouse_velocity', 'std_mouse_velocity',
        'total_mouse_distance'
    ]
    print("Profile loaded successfully.")
except Exception as e:
    print(f"FATAL ERROR: Could not load model or scaler. {e}")
    print("Please make sure 'autoencoder_model.h5' and 'scaler.joblib' are in the same directory.")
    model = None
    scaler = None

def live_feature_engineering(events):
    """
    Performs the *exact same* feature engineering from Phase 2,
    but in-memory on a live batch of events.
    """
    if not events:
        return pd.DataFrame(columns=FEATURE_COLUMNS) # Return empty
    
    df = pd.DataFrame(events)
    df['timestamp'] = pd.to_numeric(df['timestamp'])
    
    key_df = df[df['type'] == 'key'].copy()
    mouse_df = df[df['type'] == 'mouse'].copy()
    
    # --- Key Features ---
    if not key_df.empty:
        key_df['dwell_time'] = pd.to_numeric(key_df['dwell_time'])
        key_df['flight_time'] = pd.to_numeric(key_df['flight_time'])
        key_features = {
            'key_event_count': len(key_df),
            'mean_dwell_time': key_df['dwell_time'].mean(),
            'std_dwell_time': key_df['dwell_time'].std(),
            'mean_flight_time': key_df['flight_time'].mean(),
            'std_flight_time': key_df['flight_time'].std(),
            'backspace_count': (key_df['key'] == 'Backspace').sum()
        }
    else:
        # Fill with zeros if no key events
        key_features = {k: 0 for k in FEATURE_COLUMNS if 'key_' in k or 'backspace' in k}

    # --- Mouse Features ---
    if not mouse_df.empty:
        mouse_df['velocity'] = pd.to_numeric(mouse_df['velocity'])
        mouse_df['x'] = pd.to_numeric(mouse_df['x'])
        mouse_df['y'] = pd.to_numeric(mouse_df['y'])
        
        # Calculate total distance
        mouse_df = mouse_df.sort_values(by='timestamp')
        x_diff = mouse_df['x'].diff().fillna(0)
        y_diff = mouse_df['y'].diff().fillna(0)
        distances = np.sqrt(x_diff**2 + y_diff**2)
        
        mouse_features = {
            'mouse_event_count': len(mouse_df),
            'mean_mouse_velocity': mouse_df['velocity'].mean(),
            'std_mouse_velocity': mouse_df['velocity'].std(),
            'total_mouse_distance': distances.sum()
        }
    else:
        # Fill with zeros if no mouse events
        mouse_features = {k: 0 for k in FEATURE_COLUMNS if 'mouse_' in k}

    # Combine and ensure all columns are present and in order
    all_features = {**key_features, **mouse_features}
    feature_vector = pd.DataFrame([all_features])
    feature_vector = feature_vector.reindex(columns=FEATURE_COLUMNS).fillna(0) # Critical step
    
    return feature_vector

@app.route("/check_behavior", methods=["POST"])
def check_behavior():
    """
    This is the main Risk Engine endpoint.
    1. Receives raw events
    2. Engineers features
    3. Scales features
    4. Gets model's reconstruction error
    5. Returns a Trust Score
    """
    if model is None or scaler is None:
        return jsonify({"status": "error", "message": "Model not loaded"}), 500

    data = request.get_json()
    events = data.get("events", [])
    
    if not events:
        # No events, user is just idle. This is normal.
        return jsonify({"status": "success", "trust_score": 1.0, "anomaly_score": 0.0, "level": "TRUSTED"})

    # 1. Feature Engineering
    try:
        live_features = live_feature_engineering(events)
    except Exception as e:
        print(f"Feature engineering error: {e}")
        return jsonify({"status": "error", "message": "Feature engineering failed"}), 500

    # 2. Scale Features
    scaled_features = scaler.transform(live_features)

    # 3. Get Model Prediction (Reconstruction)
    reconstructed_features = model.predict(scaled_features)

    # 4. Calculate Anomaly Score (Reconstruction Error)
    # This is the Mean Squared Error between what we gave the model
    # and what it managed to reconstruct.
    # This is the corrected line
    mse = np.mean(np.power(scaled_features - reconstructed_features, 2), axis=1)
    anomaly_score = mse[0]

    # 5. Convert to Trust Score (0.0 to 1.0)
    # This is a simple formula to make the score intuitive.
    # An anomaly score of 0 means 100% trust.
    # An anomaly score of 1.0 (high) means 50% trust.
    trust_score = float(1.0 / (1.0 + anomaly_score))

    # 6. Determine Risk Level
    if trust_score > 0.9:
        level = "TRUSTED"
    elif trust_score > 0.7:
        level = "SUSPICIOUS"
    else:
        level = "ANOMALY"
        
    print(f"[Trust Score: {trust_score:.2f}] (Anomaly: {anomaly_score:.4f}) -> {level}")

    return jsonify({
        "status": "success",
        "trust_score": trust_score,
        "anomaly_score": float(anomaly_score),
        "level": level
    })

if __name__ == "__main__":
    app.run(debug=True)