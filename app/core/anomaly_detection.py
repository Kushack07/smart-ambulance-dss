
"""
Smart Ambulance - Anomaly Detection Logic
-----------------------------------------

GOAL: Detect physiological anomalies (deterioration, acute distress).

APPROACH:
- Sliding Window Analysis (Window Size = 30s).
- Robust Z-Score (Modified Z-Score using Median/MAD) to handle outliers.
- Trend Detection (Slope calculation).

WHY THIS MODEL?
- Interpretable: Z-score literally means "deviations from normal".
- Robust: Median Absolute Deviation (MAD) is robust to spikes/artifacts unlike Standard Deviation.
- Ambulance context: We need to detect *changes* from the patient's own baseline, not just population norms.

FALSE POSITIVE CONTROL:
- Persistence Check: Anomaly must persist for PREDICTION_WINDOW seconds to trigger.
- Artifact filtering: Should be applied before this step (conceptually).
"""

import pandas as pd
import numpy as np

class AnomalyDetector:
    def __init__(self, window_size=30):
        self.window_size = window_size
        
        # Thresholds (Modified Z-Score)
        # > 3.5 is generally considered a potential outlier in robust stats
        self.Z_THRESHOLD = 3.0 
        
        # Slope Thresholds (per second change)
        self.HR_SLOPE_THRESH = 0.5 # bpm/s sustained
        self.SPO2_SLOPE_THRESH = -0.2 # %/s drop sustained
        
    def calculate_modified_zscore(self, series):
        """
        Computes Modified Z-Score: 0.6745 * (x - median) / MAD
        More robust to artifacts than standard Z-score.
        """
        median = series.rolling(window=self.window_size, min_periods=1).median()
        # MAD = Median Absolute Deviation
        mad = (series - median).abs().rolling(window=self.window_size, min_periods=1).median()
        
        # Avoid division by zero
        mad = mad.replace(0, 1e-6)
        
        mod_z = 0.6745 * (series - median) / mad
        return mod_z

    def detect(self, df: pd.DataFrame):
        """
        Input: DataFrame with [HR, SpO2, BP_SYS, BP_DIA, MOTION]
        Output: DataFrame with [is_anomaly_pred, anomaly_score, anomaly_reason]
        """
        results = pd.DataFrame(index=df.index)
        results['is_anomaly_pred'] = False
        results['anomaly_score'] = 0.0
        results['anomaly_reason'] = "None"
        
        # 1. Calculate Robust Z-Scores (Deviation from recent baseline)
        # using a longer baseline window for "normal" reference if available, 
        # but here we compare current value to "recent past" to detect sudden changes.
        # Actually for trend detection, we want to know if current value is far from *expected*.
        # Let's use a dual-window approach: 
        # Baseline = 5 min rolling median (stable state)
        # Current = current value
        
        BASELINE_WINDOW = 300 # 5 minutes
        
        for col in ['HR', 'SpO2', 'BP_SYS']:
            # Calculate baseline stats
            baseline_median = df[col].rolling(window=BASELINE_WINDOW, min_periods=10).median()
            baseline_mad = (df[col] - baseline_median).abs().rolling(window=BASELINE_WINDOW, min_periods=10).median()
            baseline_mad = baseline_mad.replace(0, 1e-6)
            
            # Calculate Z-score of CURRENT value against BASELINE stats
            z_score = 0.6745 * (df[col] - baseline_median) / baseline_mad
            
            # Check thresholds
            # HR: Both High and Low are bad
            if col == 'HR':
                mask = z_score.abs() > self.Z_THRESHOLD
                reason = "HR Instability"
            # SpO2: Only Low is bad
            elif col == 'SpO2':
                mask = z_score < -self.Z_THRESHOLD
                reason = "SpO2 Drop"
            # BP: Low is bad (Shock), High is bad (Crisis) -> distinct reasons?
            elif col == 'BP_SYS':
                mask = z_score.abs() > self.Z_THRESHOLD
                reason = "BP Instability"
            
            # Apply to results
            # We add to the score, so multiple anomalies increase score
            results.loc[mask, 'anomaly_score'] += z_score[mask].abs()
            results.loc[mask, 'is_anomaly_pred'] = True
            
            # Update reason (concatenate if multiple)
            current_reasons = results.loc[mask, 'anomaly_reason']
            new_reasons = current_reasons.apply(lambda x: x + f", {reason}" if x != "None" else reason)
            results.loc[mask, 'anomaly_reason'] = new_reasons

        # 2. Trend Detection (Slopes)
        # Simple linear regression slope over small window is expensive.
        # Approximate: (Current - smoothed_past) / time
        # Let's use simple diff of smoothed signals
        smooth_hr = df['HR'].rolling(window=10).mean()
        hr_slope = smooth_hr.diff()
        
        mask_hr_trend = hr_slope > self.HR_SLOPE_THRESH
        results.loc[mask_hr_trend, 'is_anomaly_pred'] = True
        results.loc[mask_hr_trend, 'anomaly_score'] += 2.0 # Boost score
        
        mask_trend_idx = results.index[mask_hr_trend]
        for idx in mask_trend_idx:
            current = results.at[idx, 'anomaly_reason']
            results.at[idx, 'anomaly_reason'] = current + ", HR Rising Trend" if current != "None" else "HR Rising Trend"

        # 3. Persistence Filter to remove short blips (that might be artifacts missed)
        # We require anomaly to be true for at least 5 consecutive seconds
        # rolling sum of boolean
        is_anomaly_int = results['is_anomaly_pred'].astype(int)
        persistence = is_anomaly_int.rolling(window=5).sum()
        
        # Only keep if sum == 5 (meaning last 5 were all True)
        # This delays detection by 5 seconds but increases precision massively.
        # Actually, let's just say if sum >= 3 in last 5 (3/5 voting)
        mask_valid = persistence >= 3
        
        final_pred = np.zeros(len(df), dtype=bool)
        final_pred[mask_valid] = True
        
        results['is_anomaly_pred'] = final_pred
        
        return results

if __name__ == "__main__":
    import sys
    try:
        df = pd.read_csv("ambulance_data.csv")
        # Load artifacts to filter? 
        # Ideally we run artifact detection first and pass that in, but for this Unit Test 
        # we will just run anomaly detection on raw data to see if it catches the generated anomalies.
        
        detector = AnomalyDetector()
        anomalies = detector.detect(df)
        
        df = pd.concat([df, anomalies.add_prefix("alo_")], axis=1)
        
        print("Anomaly Detection Summary:")
        print(df['alo_anomaly_reason'].value_counts().head(5))
        
        # Compare with ground truth 'is_anomaly'
        tp = ((df['alo_is_anomaly_pred'] == True) & (df['is_anomaly'] == 1)).sum()
        fp = ((df['alo_is_anomaly_pred'] == True) & (df['is_anomaly'] == 0)).sum()
        fn = ((df['alo_is_anomaly_pred'] == False) & (df['is_anomaly'] == 1)).sum()
        
        print(f"\nConfusion Matrix (Raw, without artifact filtering):")
        print(f"TP: {tp}")
        print(f"FP: {fp}")
        print(f"FN: {fn}")
        
    except FileNotFoundError:
        print("Run generate_data.py first!")
