
import pandas as pd
import numpy as np
from app.core.artifact_detection import ArtifactDetector
from app.core.anomaly_detection import AnomalyDetector
from app.core.risk_scoring import RiskScorer

def verify():
    # 1. Load Data
    try:
        df = pd.read_csv("ambulance_data.csv")
    except FileNotFoundError:
        print("Data not found. Run generate_data.py first.")
        return

    print(f"Loaded {len(df)} samples.")

    # 2. Run Artifact Detection
    print("Running Artifact Detection...")
    artifact_detector = ArtifactDetector()
    artifact_results = artifact_detector.detect(df)
    
    # 3. Fill filtered vitals? 
    # For anomaly detection, we might want to use 'clean' vitals or just rely on robust stats.
    # Logic: AnomalyDetector uses Median/MAD so it handles some artifacts, but 
    # RiskScorer explicitly uses artifact confidence to suppress.
    
    # 4. Run Anomaly Detection
    print("Running Anomaly Detection...")
    anomaly_detector = AnomalyDetector()
    anomaly_results = anomaly_detector.detect(df)
    
    # 5. Run Risk Scoring
    print("Running Risk Scoring...")
    risk_scorer = RiskScorer()
    risk_scores = risk_scorer.calculate_risk(df, artifact_results['confidence'], anomaly_results['is_anomaly_pred'])
    
    # 6. Combine all constraints
    full_df = pd.concat([df, artifact_results.add_prefix("art_"), anomaly_results.add_prefix("alo_")], axis=1)
    full_df['risk_score'] = risk_scores
    
    # 7. Evaluate
    print("\n--- RESULTS ---")
    
    # A. Anomaly Detection Performance (ignoring artifacts for now, or just raw performance)
    # We want to know if we caught the 'is_anomaly' ground truth.
    tp = ((full_df['alo_is_anomaly_pred'] == True) & (full_df['is_anomaly'] == 1)).sum()
    fp = ((full_df['alo_is_anomaly_pred'] == True) & (full_df['is_anomaly'] == 0)).sum()
    fn = ((full_df['alo_is_anomaly_pred'] == False) & (full_df['is_anomaly'] == 1)).sum()
    
    print(f"Anomaly Detection (Raw):")
    print(f"TP: {tp}, FP: {fp}, FN: {fn}")
    print(f"Precision: {tp / (tp+fp):.2f}")
    print(f"Recall: {tp / (tp+fn):.2f}")
    
    # B. Risk Score Analysis
    # Mean Risk Score for Normal vs Deteriorating vs Acute
    print("\nMean Risk Score by Condition:")
    print(full_df.groupby('condition')['risk_score'].mean())
    
    # C. High Risk Alert Counts (> 50)
    high_risk_counts = full_df[full_df['risk_score'] > 50].groupby('condition').size()
    print("\nHigh Risk Alerts (>50) Count by Condition:")
    print(high_risk_counts)
    
    # D. Artifact Suppression Check
    # Check if artifacts have low risk scores
    artifact_risk = full_df[full_df['art_is_artifact'] == True]['risk_score'].mean()
    clean_risk = full_df[full_df['art_is_artifact'] == False]['risk_score'].mean()
    print(f"\nArtifact Mean Risk: {artifact_risk:.2f}")
    print(f"Clean Mean Risk: {clean_risk:.2f}")
    
    # Save for inspection
    full_df.to_csv("verified_results.csv", index=False)
    print("\nSaved verified_results.csv")

if __name__ == "__main__":
    verify()
