import pandas as pd
import json
import numpy as np

# --- Configuration ---
RAW_DATA_FILE = "behavioral_data.jsonl"
OUTPUT_FEATURES_FILE = "features.csv"
WINDOW_SIZE_MS = 5000  # 5 seconds, matching our frontend batch

# --- 1. Load Data ---
print(f"Loading raw data from {RAW_DATA_FILE}...")
events = []
try:
    with open(RAW_DATA_FILE, "r") as f:
        for line in f:
            events.append(json.loads(line))
except FileNotFoundError:
    print(f"Error: {RAW_DATA_FILE} not found. Please run Phase 1 (app.py and index.html) to generate data.")
    exit()
except json.JSONDecodeError:
    print(f"Error: Could not decode JSON in {RAW_DATA_FILE}. File might be empty or corrupt.")
    exit()

if not events:
    print("No events found in the data file. Exiting.")
    exit()

df = pd.DataFrame(events)

# Ensure timestamp is numeric and sort
df['timestamp'] = pd.to_numeric(df['timestamp'])
df = df.sort_values(by='timestamp')

# --- 2. Separate Data Types ---
key_df = df[df['type'] == 'key'].copy()
mouse_df = df[df['type'] == 'mouse'].copy()

print(f"Loaded {len(key_df)} key events and {len(mouse_df)} mouse events.")

# --- 3. Create Time Windows ---
start_time = df['timestamp'].min()
end_time = df['timestamp'].max()
bins = np.arange(start_time, end_time + WINDOW_SIZE_MS, WINDOW_SIZE_MS)

key_df['window'] = pd.cut(key_df['timestamp'], bins=bins, right=False, labels=bins[:-1])
mouse_df['window'] = pd.cut(mouse_df['timestamp'], bins=bins, right=False, labels=bins[:-1])

key_df = key_df.dropna(subset=['window'])
mouse_df = mouse_df.dropna(subset=['window'])

# --- 4. Engineer Keystroke Features ---
print("Engineering keystroke features...")
if not key_df.empty:
    key_df['dwell_time'] = pd.to_numeric(key_df['dwell_time'])
    key_df['flight_time'] = pd.to_numeric(key_df['flight_time'])
    grouped_key = key_df.groupby('window')
    
    key_features = pd.DataFrame({
        'key_event_count': grouped_key.size(),
        'mean_dwell_time': grouped_key['dwell_time'].mean(),
        'std_dwell_time': grouped_key['dwell_time'].std(),
        'mean_flight_time': grouped_key['flight_time'].mean(),
        'std_flight_time': grouped_key['flight_time'].std(),
        'backspace_count': grouped_key['key'].apply(lambda x: (x == 'Backspace').sum()),
    })
    key_features = key_features.fillna(0)
else:
    key_features = pd.DataFrame(columns=[
        'key_event_count', 'mean_dwell_time', 'std_dwell_time',
        'mean_flight_time', 'std_flight_time', 'backspace_count'
    ])

# --- 5. Engineer Mouse Features ---
print("Engineering mouse features...")
if not mouse_df.empty:
    mouse_df['velocity'] = pd.to_numeric(mouse_df['velocity'])
    mouse_df['x'] = pd.to_numeric(mouse_df['x'])
    mouse_df['y'] = pd.to_numeric(mouse_df['y'])
    grouped_mouse = mouse_df.groupby('window')

    def calculate_distance(group):
        group = group.sort_values(by='timestamp')
        x_diff = group['x'].diff().fillna(0)
        y_diff = group['y'].diff().fillna(0)
        distances = np.sqrt(x_diff**2 + y_diff**2)
        return distances.sum()

    mouse_features = pd.DataFrame({
        'mouse_event_count': grouped_mouse.size(),
        'mean_mouse_velocity': grouped_mouse['velocity'].mean(),
        'std_mouse_velocity': grouped_mouse['velocity'].std(),
        'total_mouse_distance': grouped_mouse.apply(calculate_distance)
    })
    mouse_features = mouse_features.fillna(0)
else:
    mouse_features = pd.DataFrame(columns=[
        'mouse_event_count', 'mean_mouse_velocity', 'std_mouse_velocity', 'total_mouse_distance'
    ])

# --- 6. Combine Features ---
print("Combining features...")
feature_matrix = pd.concat([key_features, mouse_features], axis=1)
feature_matrix = feature_matrix.fillna(0)
feature_matrix = feature_matrix[(feature_matrix.T != 0).any()]

# --- 7. Save to CSV ---
if feature_matrix.empty:
    print("No features were generated.")
else:
    feature_matrix.to_csv(OUTPUT_FEATURES_FILE)
    print(f"\nSuccess! Feature matrix saved to {OUTPUT_FEATURES_FILE}")