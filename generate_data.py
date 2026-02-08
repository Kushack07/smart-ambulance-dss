
"""
Smart Ambulance - Synthetic Data Generator
------------------------------------------

PHYSIOLOGICAL ASSUMPTIONS & RANGES:
1. Heart Rate (HR): 
   - Normal: 60-100 bpm
   - Tachycardia (Distress): >100 bpm
   - Bradycardia: <60 bpm
   - Max physiological change: ~5 bpm/sec (extreme)
   
2. SpO2 (Oxygen Saturation):
   - Normal: 95-100%
   - Hypoxia: <90%
   - Critical: <80%
   - Highly sensitive to motion artifacts.

3. Blood Pressure (BP):
   - Systolic: 90-140 mmHg (Normal/Pre-hypertension)
   - Diastolic: 60-90 mmHg
   - Shock: Systolic < 90 mmHg

CORRELATIONS:
- Pain/Distress -> Increased HR, Increased BP
- Hypoxia (Low SpO2) -> Initial HR increase (compensation), eventual drop if critical.
- Shock (Trauma) -> Increased HR, Decreased BP (classic sign).

AMBULANCE ARTIFACTS:
- Road Bumps: Sharp, short-duration spikes in HR (accelerometer noise) and motion signal spikes.
- Vibration: Continuous low-level noise on all channels.
- Sensor Disconnect: Flatline or zero values.
- Motion-induced SpO2 drops: Temporary false drops in SpO2 correlated with high motion.
"""

import numpy as np
import pandas as pd
import random

# Constants
SAMPLE_RATE = 1  # Hz
DURATION_MINUTES = 30
TOTAL_SAMPLES = DURATION_MINUTES * 60 * SAMPLE_RATE

def generate_patient_data(patient_id, condition="normal"):
    """
    Generates synthetic data for a single patient journey.
    Conditions: 'normal', 'deteriorating', 'acute_distress'
    """
    time_index = pd.date_range(start="2025-01-01 12:00:00", periods=TOTAL_SAMPLES, freq="s")
    
    # Base baselines with some random variation per patient
    base_hr = np.random.normal(75, 5)
    base_spo2 = np.random.normal(98, 1)
    base_sys = np.random.normal(120, 10)
    base_dia = np.random.normal(80, 5)
    
    # Initialize arrays
    hr = np.full(TOTAL_SAMPLES, base_hr)
    spo2 = np.full(TOTAL_SAMPLES, base_spo2)
    sys = np.full(TOTAL_SAMPLES, base_sys)
    dia = np.full(TOTAL_SAMPLES, base_dia)
    motion = np.zeros(TOTAL_SAMPLES)
    
    # Ground Truth Labels
    is_anomaly = np.zeros(TOTAL_SAMPLES, dtype=int)
    is_artifact = np.zeros(TOTAL_SAMPLES, dtype=int)
    
    # 1. Apply Trend / Condition Logic
    if condition == "deteriorating":
        # Gradual drift starting from minute 5 to 25
        start = 5 * 60
        end = 25 * 60
        length = end - start
        
        # Linear drift: HR up, SpO2 down, BP down (shock-like)
        drift_hr = np.linspace(0, 40, length)
        drift_spo2 = np.linspace(0, -10, length)
        drift_sys = np.linspace(0, -30, length)
        drift_dia = np.linspace(0, -10, length) # Diastolic also drops in shock
        
        hr[start:end] += drift_hr
        hr[end:] += 40 
        
        spo2[start:end] += drift_spo2
        spo2[end:] += -10
        
        sys[start:end] += drift_sys
        sys[end:] += -30
        
        dia[start:end] += drift_dia
        dia[end:] += -10
        
        # Mark as anomaly
        is_anomaly[start:] = 1
        
    elif condition == "acute_distress":
        # Sudden event at minute 15
        event_start = 15 * 60
        event_end = 20 * 60 # Lasts 5 mins then stabilized or treated
        
        # Sudden spike
        hr[event_start:] += 50
        spo2[event_start:] -= 15
        sys[event_start:] += 40 # Hypertensive crisis or pain
        
        is_anomaly[event_start:] = 1

    # 2. Add Natural Variability (Physiological Noise)
    hr += np.random.normal(0, 1, TOTAL_SAMPLES) # HRV
    spo2 += np.random.normal(0, 0.5, TOTAL_SAMPLES)
    sys += np.random.normal(0, 2, TOTAL_SAMPLES)
    dia += np.random.normal(0, 1, TOTAL_SAMPLES)
    
    # 3. Add Ambulance Artifacts
    
    # A. Road Bumps (HR Spikes + Motion)
    num_bumps = np.random.randint(5, 15)
    for _ in range(num_bumps):
        idx = np.random.randint(60, TOTAL_SAMPLES-60)
        # Motion spike
        motion[idx:idx+3] = np.random.uniform(0.8, 1.0, 3)
        # HR Artifact spike (non-physiological)
        hr[idx:idx+2] += np.random.uniform(20, 40)
        is_artifact[idx:idx+3] = 1
        
    # B. Motion-induced SpO2 Disconnect/Drop
    num_motion_events = np.random.randint(3, 8)
    for _ in range(num_motion_events):
        idx = np.random.randint(60, TOTAL_SAMPLES-60)
        duration = np.random.randint(5, 20)
        
        # High motion
        motion[idx:idx+duration] = np.random.uniform(0.5, 0.9, duration)
        
        # SpO2 false drop (doesn't match physiology usually)
        # Sharp drop, not gradual
        spo2[idx:idx+duration] -= np.random.uniform(10, 20)
        
        is_artifact[idx:idx+duration] = 1

    # C. Sensor Connection Noise (All channels)
    # Random dropouts to 0
    num_dropouts = np.random.randint(1, 4)
    for _ in range(num_dropouts):
        idx = np.random.randint(60, TOTAL_SAMPLES-60)
        duration = np.random.randint(2, 5)
        
        hr[idx:idx+duration] = 0
        spo2[idx:idx+duration] = 0
        sys[idx:idx+duration] = 0
        
        is_artifact[idx:idx+duration] = 1

    # Clipping to valid physiological limits (unless absolute 0 artifact)
    spo2 = np.clip(spo2, 0, 100)
    hr = np.clip(hr, 0, 250)
    sys = np.clip(sys, 0, 300)
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': time_index,
        'HR': hr,
        'SpO2': spo2,
        'BP_SYS': sys,
        'BP_DIA': dia,
        'MOTION': motion,
        'is_anomaly': is_anomaly,
        'is_artifact': is_artifact,
        'condition': condition,
        'patient_id': patient_id
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic ambulance data...")
    p1 = generate_patient_data("P001", "normal")
    p2 = generate_patient_data("P002", "deteriorating")
    p3 = generate_patient_data("P003", "acute_distress")
    
    all_data = pd.concat([p1, p2, p3])
    output_file = "ambulance_data.csv"
    all_data.to_csv(output_file, index=False)
    print(f"Data saved to {output_file}")
    print(all_data.groupby('condition')['is_anomaly'].value_counts())
