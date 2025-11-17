AI-Driven Behavioral Authentication System
An AI-driven behavioral authentication system that continuously verifies users. It uses an autoencoder to learn unique behavioral profiles (typing, mouse, navigation). The system detects anomalies in real-time, calculates a trust score, and flags/blocks suspicious sessions.

🎯 The Problem
Traditional passwords and OTPs are no longer enough. They are single points of failure that can be bypassed. This system addresses this by moving from point-in-time authentication to continuous authentication, answering the question: "Is the user currently at the keyboard the same user who logged in?"

🧠 How It Works
This project is an end-to-end system that builds a unique ML-driven "fingerprint" for each user.

Data Collection: A simple frontend (index.html) uses JavaScript to capture behavioral biometrics in 5-second batches.

Feature Engineering: A Python script (feature_engineering.py) processes this raw data into a clean set of features (e.g., mean_dwell_time, total_mouse_distance, page_Dashboard_count).

Model Training: An Autoencoder neural network (train_model.py) is trained only on the user's "normal" behavior. It becomes an expert at recognizing that specific user's patterns.

Dynamic Thresholding: The training script auto-calculates a unique anomaly threshold for the user by finding the average error of their normal behavior and setting a boundary.

Live Detection: The Flask server (app.py) runs a "Risk Engine" that receives live data, processes it, scales it, and feeds it to the model. The model's "reconstruction error" (how different the new behavior is from "normal") is converted into a Live Trust Score.

Core Features Tracked
Keystroke Dynamics: Dwell time (key held) and flight time (between keys).

Mouse Dynamics: Velocity, total distance, and smoothness.

Navigation Profiling: Page navigation patterns (e.g., Dashboard -> Profile) and time spent on each page.

🛠 Tech Stack
Backend: Python, Flask, TensorFlow (Keras), scikit-learn, Pandas

Frontend: HTML, JavaScript

🚀 How to Run This Project
This project has a specific three-step flow: Collect Data, Train Model, and Run Detection.

Step 1: Installation
Clone this repository or ensure all files are in the same directory.

Install the required Python libraries:

Bash

pip install Flask flask-cors pandas tensorflow scikit-learn
Step 2: Phase 1 - Data Collection (Logging Mode)
You must first generate training data based on your own "normal" behavior.

Delete old model files (if they exist) to start fresh:

behavioral_data.jsonl

features.csv

autoencoder_model.h5

scaler.joblib

profile.json

Edit app.py: Change the Risk Engine endpoint to a logging endpoint.

Find: @app.route("/check_behavior", methods=["POST"])

Change to: @app.route("/log_data", methods=["POST"])

Edit index.html: Point the frontend to the logging endpoint.

Find: const API_URL = "http://127.0.0.1:5000/check_behavior";

Change to: const API_URL = "http://127.0.0.1:5000/log_data";

Run the Server:

Bash

flask run
Collect Data: Open index.html in your browser (by double-clicking the file, not with Live Server). For 2-3 minutes, behave like a normal user:

Type normally in the text box.

Move your mouse in the mouse area.

Click the navigation buttons (Dashboard, Profile, etc.) to simulate site usage.

Use the Backspace key 5-10 times.

When finished, stop the server (Ctrl+C in the terminal). You will now have a behavioral_data.jsonl file.

Step 3: Phase 2 - Model Training
Now, train the AI on the data you just collected.

Run the feature engineering script:

Bash

python feature_engineering.py
Run the model training script:

Bash

python train_model.py
This will read your data and generate three new files: autoencoder_model.h5, scaler.joblib, and profile.json. These files are your unique "behavioral profile."

Step 4: Phase 3 - Live Detection (Checking Mode)
Switch the app back to "live" mode to see the results.

Edit app.py: Change the endpoint back to the Risk Engine.

Find: @app.route("/log_data", methods=["POST"])

Change to: @app.route("/check_behavior", methods=["POST"])

Edit index.html: Point the frontend back to the Risk Engine.

Find: const API_URL = "http://127.0.0.1:5000/log_data";

Change to: const API_URL = "http://127.0.0.1:5000/check_behavior";

Run the Server:

Bash

flask run
You will see the model, scaler, and dynamic threshold load in the terminal.

Test It! Open index.html.

Be Yourself: Type and navigate normally. The score should stay high (95-100%).

Be an Imposter: Try to confuse the model. Mash the keyboard, hold Backspace, or frantically move the mouse. The score will drop, turning yellow (SUSPICIOUS) or red (ANOMALY).

📁 File Structure
.
├── app.py                  # The Flask server (Data Logger & Risk Engine)
├── index.html              # The frontend (Data Collector & Dashboard)
├── feature_engineering.py  # Script to process raw data -> features.csv
├── train_model.py          # Script to train model from features.csv
│
├── behavioral_data.jsonl   # (Output of Step 2) Raw event data
├── features.csv            # (Output of Step 3) Processed data for training
│
├── autoencoder_model.h5    # (Output of Step 3) The trained Keras model
├── scaler.joblib           # (Output of Step 3) The scikit-learn scaler
└── profile.json            # (Output of Step 3) Stores threshold & feature list
