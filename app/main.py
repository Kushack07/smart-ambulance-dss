
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from collections import deque
import pandas as pd
import numpy as np
from app.models import VitalsInput, RiskResponse
from app.core.artifact_detection import ArtifactDetector
from app.core.anomaly_detection import AnomalyDetector
from app.core.risk_scoring import RiskScorer

app = FastAPI(title="Smart Ambulance AI Service", version="1.0")

# In-memory monitoring state (Simulated "Database/Redis")
# key: patient_id, value: DataFrame buffer
patient_buffers = {}
BUFFER_SIZE = 60 # Keep 60 seconds of history

# Initialize Logic Units
artifact_detector = ArtifactDetector()
anomaly_detector = AnomalyDetector()
risk_scorer = RiskScorer()

@app.post("/predict", response_model=RiskResponse)
def predict(data: VitalsInput, patient_id: str = "default_patient"):
    # 1. Update State
    if patient_id not in patient_buffers:
        # Initialize buffer with empty DF structure
        patient_buffers[patient_id] = pd.DataFrame(columns=['HR', 'SpO2', 'BP_SYS', 'BP_DIA', 'MOTION'])
        
    # Append new data point
    new_row = pd.DataFrame([data.dict()])
    # We need to rename fields from snake_case (pydantic) to columns expected by logic if different
    # input: hr, spo2, bp_sys... 
    # logic expects: HR, SpO2, BP_SYS...
    new_row = new_row.rename(columns={
        'hr': 'HR', 'spo2': 'SpO2', 
        'bp_sys': 'BP_SYS', 'bp_dia': 'BP_DIA', 
        'motion': 'MOTION'
    })
    
    current_buffer = patient_buffers[patient_id]
    current_buffer = pd.concat([current_buffer, new_row], ignore_index=True)
    
    # Trim buffer
    if len(current_buffer) > BUFFER_SIZE:
        current_buffer = current_buffer.iloc[-BUFFER_SIZE:]
    
    patient_buffers[patient_id] = current_buffer
    
    # 2. Run Inference
    # We need to run detection on the buffer, but only care about the *latest* result
    # For efficiency we could optimize, but for 60 points it's negligible.
    
    # Artifacts
    art_res = artifact_detector.detect(current_buffer)
    latest_art = art_res.iloc[-1]
    
    # Anomalies (needs history)
    # The anomaly detector works on the whole dataframe passed
    ano_res = anomaly_detector.detect(current_buffer)
    latest_ano = ano_res.iloc[-1]
    
    # Risk
    # We pass the full buffer related results, but logically risk is instant based on checks 
    # plus trend (which is in anomaly)
    # The risk scorer function takes whole series.
    risk_series = risk_scorer.calculate_risk(
        current_buffer, 
        art_res['confidence'], 
        ano_res['is_anomaly_pred']
    )
    latest_risk = risk_series.iloc[-1]
    
    # 3. Construct Response
    reasons = []
    if latest_ano['anomaly_reason'] and latest_ano['anomaly_reason'] != "None":
        reasons.append(f"Anomaly: {latest_ano['anomaly_reason']}")
    if latest_art['reason'] and latest_art['reason'] != "None":
        reasons.append(f"Artifact: {latest_art['reason']}")
        
    return RiskResponse(
        risk_score=latest_risk,
        is_anomaly=bool(latest_ano['is_anomaly_pred']),
        artifact_confidence=latest_art['confidence'],
        reasons=reasons
    )

@app.get("/health")
def health():
    return {"status": "ok", "monitored_patients": list(patient_buffers.keys())}
