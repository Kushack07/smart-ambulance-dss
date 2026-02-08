
import asyncio
import pandas as pd
import numpy as np
import datetime
from app.core.data_generator import generate_patient_data

class Simulator:
    def __init__(self, patient_id="sim_001", scenario="normal"):
        self.patient_id = patient_id
        self.scenario = scenario
        self.df = generate_patient_data(patient_id, condition=scenario)
        self.current_idx = 0
        
    async def stream(self, interval=1.0):
        """
        Async generator that yields one data point at a time.
        Updates the timestamp to current server time.
        """
        total_rows = len(self.df)
        
        while self.current_idx < total_rows:
            row = self.df.iloc[self.current_idx].to_dict()
            
            # Identify columns to send
            # We want: HR, SpO2, BP_SYS, BP_DIA, MOTION
            # Also helpful: is_anomaly, is_artifact, condition
            
            # key mapping
            data = {
                "hr": float(row['HR']),
                "spo2": float(row['SpO2']),
                "bp_sys": float(row['BP_SYS']),
                "bp_dia": float(row['BP_DIA']),
                "motion": float(row['MOTION']),
                "timestamp": datetime.datetime.now().isoformat(),
                "frame_index": int(self.current_idx)
            }
            
            yield data
            
            self.current_idx += 1
            await asyncio.sleep(interval)
            
            # Loop for demo purposes if we run out?
            # Or just stop? Let's stop to be realistic, or loop if requested.
            # Let's loop for infinite demo.
            if self.current_idx >= total_rows:
                self.current_idx = 0 
                # Regenerate to get new noise variation? 
                # For now just loop same data for simplicity, maybe add small random offset?
                # Actually, regenerating is better for realistic demo behavior.
                self.df = generate_patient_data(self.patient_id, condition=self.scenario)
