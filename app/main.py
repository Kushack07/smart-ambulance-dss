
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from collections import deque
import pandas as pd
import numpy as np
import json
import asyncio

from app.models import VitalsInput, RiskResponse
from app.core.artifact_detection import ArtifactDetector
from app.core.anomaly_detection import AnomalyDetector
from app.core.risk_scoring import RiskScorer
from app.core.simulator import Simulator

app = FastAPI(title="Smart Ambulance AI Service", version="1.0")

# Mount Static Files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Root to serve index.html
@app.get("/")
async def read_index():
    return FileResponse('app/static/index.html')

# In-memory monitoring state (Simulated "Database/Redis")
# key: patient_id, value: DataFrame buffer
patient_buffers = {}
BUFFER_SIZE = 60 # Keep 60 seconds of history

# Initialize Logic Units
artifact_detector = ArtifactDetector()
anomaly_detector = AnomalyDetector()
risk_scorer = RiskScorer()

def process_vitals(patient_id: str, data: dict):
    """
    Helper to process a single data point through the ML pipeline.
    Returns the analysis result.
    """
    # 1. Update State
    if patient_id not in patient_buffers:
        patient_buffers[patient_id] = pd.DataFrame(columns=['HR', 'SpO2', 'BP_SYS', 'BP_DIA', 'MOTION'])
        
    # Append new data point
    # Map input keys to DataFrame columns
    # Simulator/API gives lowercase keys usually, let's normalize
    new_row = pd.DataFrame([{
        'HR': data.get('hr', 0), 
        'SpO2': data.get('spo2', 0), 
        'BP_SYS': data.get('bp_sys', 0), 
        'BP_DIA': data.get('bp_dia', 0), 
        'MOTION': data.get('motion', 0)
    }])
    
    current_buffer = patient_buffers[patient_id]
    current_buffer = pd.concat([current_buffer, new_row], ignore_index=True)
    
    # Trim buffer
    if len(current_buffer) > BUFFER_SIZE:
        current_buffer = current_buffer.iloc[-BUFFER_SIZE:]
    
    patient_buffers[patient_id] = current_buffer
    
    # 2. Run Inference
    # Artifacts
    art_res = artifact_detector.detect(current_buffer)
    latest_art = art_res.iloc[-1]
    
    # Anomalies
    ano_res = anomaly_detector.detect(current_buffer)
    latest_ano = ano_res.iloc[-1]
    
    # Risk
    risk_series = risk_scorer.calculate_risk(
        current_buffer, 
        art_res['confidence'], 
        ano_res['is_anomaly_pred']
    )
    latest_risk = risk_series.iloc[-1]
    
    # 3. Construct Result
    reasons = []
    if latest_ano['anomaly_reason'] and latest_ano['anomaly_reason'] != "None":
        reasons.append(f"Anomaly: {latest_ano['anomaly_reason']}")
    if latest_art['reason'] and latest_art['reason'] != "None":
        reasons.append(f"Artifact: {latest_art['reason']}")
    
    return {
        "risk_score": float(latest_risk),
        "is_anomaly": bool(latest_ano['is_anomaly_pred']),
        "is_artifact": bool(latest_art['is_artifact']),
        "artifact_confidence": float(latest_art['confidence']),
        "reasons": reasons,
        "timestamp": data.get('timestamp')
    }

@app.post("/predict", response_model=RiskResponse)
def predict(data: VitalsInput, patient_id: str = "default_patient"):
    result = process_vitals(patient_id, data.dict())
    return RiskResponse(
        risk_score=result['risk_score'],
        is_anomaly=result['is_anomaly'],
        artifact_confidence=result['artifact_confidence'],
        reasons=result['reasons']
    )

@app.websocket("/ws/simulate/{scenario}")
async def websocket_endpoint(websocket: WebSocket, scenario: str):
    await websocket.accept()
    patient_id = f"sim_{scenario}_{id(websocket)}"
    
    simulator = Simulator(patient_id=patient_id, scenario=scenario)
    
    try:
        async for data_point in simulator.stream(interval=1.0):
            # Process data through ML pipeline
            analysis = process_vitals(patient_id, data_point)
            
            # Send combined data
            response = {
                "vitals": data_point,
                "analysis": analysis
            }
            await websocket.send_json(response)
            
    except WebSocketDisconnect:
        # Cleanup
        if patient_id in patient_buffers:
            del patient_buffers[patient_id]
        print(f"Client disconnected: {patient_id}")

@app.get("/health")
def health():
    return {"status": "ok", "monitored_patients": list(patient_buffers.keys())}
