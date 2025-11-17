import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from sklearn.preprocessing import StandardScaler
import joblib

# --- Configuration ---
FEATURES_FILE = "features.csv"
MODEL_FILE = "autoencoder_model.h5"
SCALER_FILE = "scaler.joblib"

# --- 1. Load Feature Data ---
print(f"Loading features from {FEATURES_FILE}...")
try:
    df = pd.read_csv(FEATURES_FILE, index_col='window')
except FileNotFoundError:
    print(f"Error: {FEATURES_FILE} not found. Run feature_engineering.py first.")
    exit()

if df.empty:
    print("Feature file is empty. Cannot train model.")
    exit()

# --- 2. Scale the Data ---
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

# --- 3. Build the Autoencoder ---
input_dim = data_scaled.shape[1]
encoding_dim = 4 

input_layer = Input(shape=(input_dim,))
encoder = Dense(10, activation='relu')(input_layer)
encoder = Dense(encoding_dim, activation='relu')(encoder)
decoder = Dense(10, activation='relu')(encoder)
decoder = Dense(input_dim, activation='linear')(decoder)
autoencoder = Model(inputs=input_layer, outputs=decoder)

autoencoder.compile(optimizer='adam', loss='mean_squared_error')
print(autoencoder.summary())

# --- 4. Train the Model ---
print("Training the autoencoder...")
autoencoder.fit(
    data_scaled,
    data_scaled,
    epochs=50,
    batch_size=8,
    shuffle=True,
    validation_split=0.1,
    verbose=1
)

# --- 5. Save the Model and Scaler ---
print(f"Saving model to {MODEL_FILE}...")
autoencoder.save(MODEL_FILE)

print(f"Saving scaler to {SCALER_FILE}...")
joblib.dump(scaler, SCALER_FILE)

print("\n--- Phase 2 Complete ---")