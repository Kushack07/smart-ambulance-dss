
"""
Smart Ambulance - Artifact Detection Logic
------------------------------------------

GOAL:
Identify signal segments that are likely non-physiological noise (artifacts) rather than true medical anomalies.
This step runs BEFORE anomaly detection to reduce false positive alerts.

RULES / MODELS:
1. Sensor Disconnection (Zero/Flatline):
   - IF HR == 0 OR SpO2 == 0 OR BP_SYS == 0 -> Artifact (High Confidence)
   
2. Motion-Correlated SpO2 Drops:
   - SpO2 is highly sensitive to motion.
   - IF Motion > Threshold AND SpO2 drops rapidly -> Likely Artifact.
   - Physiological hypoxia is usually gradual unless airway obstruction (which is rare compared to sensor artifacts).
   
3. Non-Physiological HR Spikes:
   - HR cannot physically jump +50 bpm in 1 second.
   - IF delta(HR) > Threshold -> Artifact.
   - IF Motion > Threshold AND HR spikes -> Likely Artifact (Road Bump).

4. BP Noise:
   - Systolic < Diastolic (Impossible).
   - Pulse Pressure (Sys - Dia) < 10 mmHg (Unlikely unless cardiac arrest, but sensors usually error out).
   
USAGE:
   metrics = ArtifactDetector.detect(df)
   df['is_artifact_detected'] = metrics['is_artifact']
   df['artifact_confidence'] = metrics['confidence']
"""

import pandas as pd
import numpy as np

class ArtifactDetector:
    def __init__(self):
        # Configuration Thresholds
        self.MOTION_THRESHOLD = 0.5
        self.HR_JUMP_THRESHOLD = 20 # bpm per second
        self.SPO2_DROP_THRESHOLD = 5 # % per second
        
    def detect(self, df: pd.DataFrame):
        """
        Input: DataFrame with columns [HR, SpO2, BP_SYS, BP_DIA, MOTION]
        Output: DataFrame with [is_artifact, confidence, detection_reason]
        """
        # Copy to avoid SettingWithCopy warnings
        results = pd.DataFrame(index=df.index)
        results['is_artifact'] = False
        results['confidence'] = 0.0
        results['reason'] = "None"
        
        # 1. Sensor Disconnect / Flatline
        mask_disconnect = (df['HR'] <= 0) | (df['SpO2'] <= 0) | (df['BP_SYS'] <= 0)
        results.loc[mask_disconnect, 'is_artifact'] = True
        results.loc[mask_disconnect, 'confidence'] = 1.0
        results.loc[mask_disconnect, 'reason'] = "Sensor Disconnect"
        
        # 2. Physiological Impossibility (HR Jump)
        hr_diff = df['HR'].diff().abs().fillna(0)
        mask_hr_jump = (hr_diff > self.HR_JUMP_THRESHOLD)
        
        # If jump is associated with Motion, confidence is higher
        mask_motion = df['MOTION'] > self.MOTION_THRESHOLD
        
        # Logic: High Jump = Artifact
        results.loc[mask_hr_jump, 'is_artifact'] = True
        results.loc[mask_hr_jump, 'confidence'] = 0.8
        results.loc[mask_hr_jump, 'reason'] = "Impossible HR Jump"
        
        # High Jump + Motion = Definite Artifact
        mask_motion_jump = mask_hr_jump & mask_motion
        results.loc[mask_motion_jump, 'confidence'] = 0.95
        results.loc[mask_motion_jump, 'reason'] = "Motion-Induced HR Spike"

        # 3. Motion-Correlated SpO2 Drop
        # SpO2 drops should be correlated with motion if it's an artifact
        spo2_diff = df['SpO2'].diff().fillna(0)
        # Drop is negative diff
        mask_spo2_drop = spo2_diff < -self.SPO2_DROP_THRESHOLD
        
        mask_motion_spo2 = mask_spo2_drop & mask_motion
        results.loc[mask_motion_spo2, 'is_artifact'] = True
        results.loc[mask_motion_spo2, 'confidence'] = 0.7
        results.loc[mask_motion_spo2, 'reason'] = "Motion-Induced SpO2 Drop"
        
        # 4. BP Validity
        mask_bp_invalid = (df['BP_SYS'] <= df['BP_DIA']) & (df['BP_SYS'] > 0)
        results.loc[mask_bp_invalid, 'is_artifact'] = True
        results.loc[mask_bp_invalid, 'confidence'] = 1.0
        results.loc[mask_bp_invalid, 'reason'] = "Invalid BP (Sys <= Dia)"

        return results

if __name__ == "__main__":
    # Test on generated data
    try:
        df = pd.read_csv("ambulance_data.csv")
        detector = ArtifactDetector()
        artifacts = detector.detect(df)
        
        df = pd.concat([df, artifacts.add_prefix("pred_")], axis=1)
        
        print("Artifact Detection Summary:")
        print(df['pred_reason'].value_counts())
        
        # Check agreement with ground truth 'is_artifact'
        # Note: Ground truth 'is_artifact' in generation might be slightly different 
        # (e.g., includes the whole bump duration, while detection catches extremities)
        tp = ((df['pred_is_artifact'] == True) & (df['is_artifact'] == 1)).sum()
        fp = ((df['pred_is_artifact'] == True) & (df['is_artifact'] == 0)).sum()
        fn = ((df['pred_is_artifact'] == False) & (df['is_artifact'] == 1)).sum()
        
        print(f"\nSimple Confusion Matrix:")
        print(f"True Artifacts Detected (TP): {tp}")
        print(f"False Artifacts Detected (FP): {fp}")
        print(f"Missed Artifacts (FN): {fn}")
        
    except FileNotFoundError:
        print("Run generate_data.py first!")
