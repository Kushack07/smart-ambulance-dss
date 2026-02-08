
"""
Smart Ambulance - Evaluation Metrics & Failure Analysis
-----------------------------------------------------

METRICS:
1. Alert Precision: TP / (TP + FP)
   - TP: Alert within Anomaly window.
   - FP: Alert outside Anomaly window.
   
2. Alert Recall: TP / (Total Anomaly Events)
   - Do we catch the event at all?
   
3. Mean Time To Detect (MTTD):
   - Average time from Anomaly Start to First Alert.
   
4. False Alert Rate (FAR):
   - Number of False Alerts per Hour.
   
FAILURE ANALYSIS:
   - Export 3 worst False Positives (High Risk, No Anomaly).
   - Export 3 worst False Negatives (Anomaly, No Risk).
"""

import pandas as pd
import numpy as np
from app.core.artifact_detection import ArtifactDetector
from app.core.anomaly_detection import AnomalyDetector
from app.core.risk_scoring import RiskScorer

def evaluate_system():
    # 1. Pipeline Execution
    try:
        df = pd.read_csv("ambulance_data.csv")
    except FileNotFoundError:
        print("Data missing.")
        return

    # Run Pipeline
    art_det = ArtifactDetector()
    art_res = art_det.detect(df)
    
    ano_det = AnomalyDetector()
    ano_res = ano_det.detect(df)
    
    risk_scorer = RiskScorer()
    risk_series = risk_scorer.calculate_risk(df, art_res['confidence'], ano_res['is_anomaly_pred'])
    
    df['risk_score'] = risk_series
    df['is_alert'] = df['risk_score'] > 50
    
    # 2. Event-Based Evaluation
    # We define an "Event" in ground truth as a contiguous block of is_anomaly=1
    # We define an "Alert" as a contiguous block of is_alert=1
    
    # Find Ground Truth Events
    df['anomaly_change'] = df['is_anomaly'].diff().fillna(0)
    event_starts = df.index[df['anomaly_change'] == 1].tolist()
    event_ends = df.index[df['anomaly_change'] == -1].tolist()
    
    if len(event_starts) > len(event_ends):
        event_ends.append(len(df)-1)
    
    gt_events = list(zip(event_starts, event_ends))
    
    # Metrics
    detected_events = 0
    total_latencies = []
    
    print(f"Total Ground Truth Events: {len(gt_events)}")
    
    for start, end in gt_events:
        # Check if any alert occurred in this window
        window = df.iloc[start:end]
        if window['is_alert'].any():
            detected_events += 1
            # Calculate Latency
            first_alert_idx = window[window['is_alert']].index[0]
            latency_seconds = first_alert_idx - start
            total_latencies.append(latency_seconds)
            
    recall = detected_events / len(gt_events) if gt_events else 0
    mttd = np.mean(total_latencies) if total_latencies else 0
    
    # Precision / False Alerts
    # A False Alert is an alert outside any anomaly window
    # Let's count "False Alert Epochs" (contiguous false alerts)
    
    # Mask out allow-zones (anomaly windows + maybe 30s buffer?)
    # For strict evaluation, strict window.
    
    is_in_anomaly = df['is_anomaly'] == 1
    false_alert_mask = (df['is_alert'] == 1) & (~is_in_anomaly)
    
    # Count contiguous blocks of false alerts
    df['fa_change'] = false_alert_mask.astype(int).diff().fillna(0)
    num_false_alerts = (df['fa_change'] == 1).sum()
    
    # Rate per hour
    duration_hours = len(df) / 3600
    far = num_false_alerts / duration_hours
    
    print(f"\n--- EVALUATION METRICS ---")
    print(f"Event Recall: {recall:.2%}")
    print(f"Mean Time To Detect (Latecy): {mttd:.2f} seconds")
    print(f"False Alert Rate: {far:.2f} per hour")
    
    # 3. Failure Analysis
    print(f"\n--- FAILURE ANALYSIS ---")
    
    # A. False Negatives (Missed Events)
    print("Missed Events (False Negatives):")
    for start, end in gt_events:
        window = df.iloc[start:end]
        if not window['is_alert'].any():
            condition = window['condition'].iloc[0]
            print(f" - Missed {condition} event at index {start}-{end}")
            
    # B. False Positives (High Risk, No Anomaly)
    # Find top 3 distinct FP regions by max risk score
    # We aggregate false alert regions
    fp_regions = []
    if num_false_alerts > 0:
        fa_starts = df.index[df['fa_change'] == 1].tolist()
        fa_ends = df.index[df['fa_change'] == -1].tolist()
        if len(fa_starts) > len(fa_ends): fa_ends.append(len(df))
        
        for s, e in zip(fa_starts, fa_ends):
            region = df.iloc[s:e]
            max_risk = region['risk_score'].max()
            reason = "Unknown"
            # Try to interpret why
            # Check vitals
            if region['HR'].max() > 100: reason = "HR Spike"
            elif region['SpO2'].min() < 95: reason = "SpO2 Dip"
            elif region['BP_SYS'].min() < 90: reason = "Hypotension"
            
            # Check artifact confidence
            avg_art_conf = art_res.iloc[s:e]['confidence'].mean()
            if avg_art_conf > 0.3: reason += f" (Artifact Conf: {avg_art_conf:.2f})"
            
            fp_regions.append({
                'start': s,
                'end': e,
                'max_risk': max_risk,
                'reason': reason,
                'duration': e-s
            })
            
    # Sort by max risk
    fp_regions.sort(key=lambda x: x['max_risk'], reverse=True)
    
    print("\nTop 3 False Alerts (False Positives):")
    for i, fp in enumerate(fp_regions[:3]):
        print(f" {i+1}. Risk {fp['max_risk']:.1f} at {fp['start']}-{fp['end']} ({fp['duration']}s). Reason: {fp['reason']}")

if __name__ == "__main__":
    evaluate_system()
