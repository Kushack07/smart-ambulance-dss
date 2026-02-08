
"""
Smart Ambulance - Risk Scoring & Alert Logic
--------------------------------------------

GOAL: 
Translate raw anomaly signals and vital signs into a single actionable "Risk Score" (0-100).
Prioritize True Positives while suppressing False Alarms via Artifact Confidence.

LOGIC:
1. Base Risk (Vital Deviation):
   - HR > 100 -> +10, > 120 -> +30, > 140 -> +50
   - SpO2 < 95 -> +10, < 90 -> +40, < 80 -> CRITICAL (+100)
   - BP_SYS < 90 -> +50 (Shock)

2. Trend Multiplier:
   - If anomaly_detector says "Rising Trend", multiply risk by 1.5x.

3. Artifact Suppression:
   - If artifact_confidence > 0.8, Risk Score = 0 (Suppress).
   - If artifact_confidence > 0.5, Risk Score = Risk Score * 0.5 (Dampen).

4. Alert Fatigue Strategy:
   - Only Alert if Risk Score > 50 for > 10 seconds.
   - Smart Silence: If user acknowledged, silence for X minutes (not implemented here but noted).

OUTPUT:
   risk_score: 0-100
   alert_level: Low, Medium, High, Critical
"""

import pandas as pd
import numpy as np

class RiskScorer:
    def __init__(self):
        pass

    def calculate_risk(self, df: pd.DataFrame, artifact_conf: pd.Series, anomaly_preds: pd.Series):
        """
        Input: 
          df: Raw Vitals
          artifact_conf: Series of floats 0.0-1.0 (from ArtifactDetector)
          anomaly_preds: Series of bools (from AnomalyDetector)
        """
        risk_scores = np.zeros(len(df))
        
        # 1. Base Vitals Risk (Cumulative)
        # HR Risk
        hr = df['HR'].values
        risk_scores += np.where(hr > 100, 10, 0)
        risk_scores += np.where(hr > 120, 20, 0) # cumulative +30
        risk_scores += np.where(hr > 140, 20, 0) # cumulative +50
        risk_scores += np.where(hr < 45, 50, 0)  # Extreme Bradycardia
        
        # SpO2 Risk
        spo2 = df['SpO2'].values
        risk_scores += np.where(spo2 < 95, 10, 0)
        risk_scores += np.where(spo2 < 90, 30, 0) # cumulative +40
        risk_scores += np.where(spo2 < 80, 60, 0) # cumulative +100 (Critical)
        
        # BP Risk
        sys = df['BP_SYS'].values
        risk_scores += np.where(sys < 90, 50, 0) # Hypotension / Shock
        risk_scores += np.where(sys > 180, 40, 0) # Hypertensive Crisis
        
        # 2. Anomaly Booster
        # If the anomaly detector flagged it, we boost risk
        risk_scores[anomaly_preds] *= 1.2
        
        # Cap at 100 before suppression
        risk_scores = np.clip(risk_scores, 0, 100)
        
        # 3. Artifact Suppression
        # If artifact confidence is high, suppress risk
        # We start with Risk, then multiply by (1 - confidence) or sets to 0
        # Let's say confidence 1.0 -> Risk 0
        # Confidence 0.5 -> Risk * 0.5
        suppression_factor = 1.0 - artifact_conf.values
        suppression_factor = np.clip(suppression_factor, 0, 1)
        
        final_risk = risk_scores * suppression_factor
        
        return pd.Series(final_risk, index=df.index, name="RiskScore")

if __name__ == "__main__":
    # Test stub
    pass
