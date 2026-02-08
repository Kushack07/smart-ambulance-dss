
# Smart Ambulance ML Decision-Support System

A safety-critical ML system for real-time patient monitoring in ambulances.
Designed to detect deterioration and acute distress while minimizing false alarms caused by motion artifacts.

## Architecture

- **Data Generator**: `generate_data.py` (Synthetic physiological models + artifacts).
- **Core Logic**:
  - `app/core/artifact_detection.py`: Identifies sensor disconnects and motion noise.
  - `app/core/anomaly_detection.py`: Sliding-window robust Z-score analysis.
  - `app/core/risk_scoring.py`: Fuses vitals + trends - artifacts = Risk Score (0-100).
- **Service**: `app/main.py` (FastAPI + WebSockets).
- **Interface**: `app/static/index.html` (Medical Dashboard).

## Setup & Usage

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Service**:
   ```bash
   uvicorn app.main:app --reload
   ```

3. **Open Dashboard**:
   Visit **[http://localhost:8000](http://localhost:8000)** in your browser.
   
4. **API Predict (Example)**:
   ```bash
   curl -X POST "http://127.0.0.1:8000/predict?patient_id=p1" \
     -H "Content-Type: application/json" \
     -d '{"hr": 110, "spo2": 96, "bp_sys": 130, "bp_dia": 85, "motion": 0.1}'
   ```

## Development

- **Generate Data**: `python3 generate_data.py`
- **Verify Logic**: `python3 verify_part2.py`
- **Evaluate**: `python3 evaluation.py` (Generates metrics report)

## Key Features

- **Artifact Suppression**: Uses motion correlation to silence false SpO2 alarms.
- **Trend Detection**: Flags rising HR or falling SpO2 even before critical thresholds are crossed.
- **Stateful Monitoring**: The API maintains a sliding window per patient for robust trend analysis.
