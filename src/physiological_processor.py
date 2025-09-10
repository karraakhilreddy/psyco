"""
Physiological Signal Processor for Depression Detection
Handles heart rate, blood pressure, and other physiological measurements
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
import logging
from collections import deque
import time

logger = logging.getLogger(__name__)

class PhysiologicalProcessor:
    """Processes physiological signals for depression detection"""
    
    def __init__(self, window_size: int = 30):
        """
        Initialize physiological processor
        
        Args:
            window_size: Number of frames to consider for temporal analysis
        """
        self.window_size = window_size
        
        # Heart rate detection parameters
        self.hr_history = deque(maxlen=window_size)
        self.bp_history = deque(maxlen=window_size)
        
        # Physiological thresholds
        self.normal_hr_range = (60, 100)  # Normal heart rate range (bpm)
        self.normal_systolic_range = (90, 140)  # Normal systolic BP range (mmHg)
        self.normal_diastolic_range = (60, 90)  # Normal diastolic BP range (mmHg)
        
        # Depression-related physiological indicators
        self.depression_hr_indicators = {
            'elevated_hr': 0.0,  # Elevated heart rate
            'hr_variability': 0.0,  # Reduced heart rate variability
            'resting_hr': 0.0,  # Elevated resting heart rate
            'stress_response': 0.0  # Exaggerated stress response
        }
        
        self.depression_bp_indicators = {
            'elevated_bp': 0.0,  # Elevated blood pressure
            'bp_variability': 0.0,  # Blood pressure variability
            'hypertension_risk': 0.0,  # Risk of hypertension
            'stress_reactivity': 0.0  # Stress reactivity
        }
        
        # Initialize signal processing
        self.last_hr_measurement = None
        self.last_bp_measurement = None
        self.measurement_timestamps = deque(maxlen=window_size)
        
    def process_heart_rate(self, hr_value: float, timestamp: float = None) -> Dict:
        """
        Process heart rate measurements
        
        Args:
            hr_value: Heart rate in BPM
            timestamp: Measurement timestamp
            
        Returns:
            Dictionary containing heart rate analysis
        """
        if timestamp is None:
            timestamp = time.time()
        
        # Store measurement
        self.hr_history.append(hr_value)
        self.measurement_timestamps.append(timestamp)
        
        # Calculate heart rate indicators
        indicators = self._calculate_hr_indicators(hr_value)
        
        # Update depression indicators
        self._update_hr_depression_indicators(hr_value)
        
        return {
            'heart_rate': hr_value,
            'timestamp': timestamp,
            'indicators': indicators,
            'depression_indicators': self.depression_hr_indicators.copy()
        }
    
    def process_blood_pressure(self, systolic: float, diastolic: float, 
                             timestamp: float = None) -> Dict:
        """
        Process blood pressure measurements
        
        Args:
            systolic: Systolic blood pressure (mmHg)
            diastolic: Diastolic blood pressure (mmHg)
            timestamp: Measurement timestamp
            
        Returns:
            Dictionary containing blood pressure analysis
        """
        if timestamp is None:
            timestamp = time.time()
        
        # Calculate mean arterial pressure
        map_value = (systolic + 2 * diastolic) / 3
        
        # Store measurement
        bp_measurement = {
            'systolic': systolic,
            'diastolic': diastolic,
            'map': map_value,
            'timestamp': timestamp
        }
        self.bp_history.append(bp_measurement)
        
        # Calculate blood pressure indicators
        indicators = self._calculate_bp_indicators(systolic, diastolic, map_value)
        
        # Update depression indicators
        self._update_bp_depression_indicators(systolic, diastolic, map_value)
        
        return {
            'systolic': systolic,
            'diastolic': diastolic,
            'map': map_value,
            'timestamp': timestamp,
            'indicators': indicators,
            'depression_indicators': self.depression_bp_indicators.copy()
        }
    
    def _calculate_hr_indicators(self, hr_value: float) -> Dict:
        """Calculate heart rate indicators"""
        indicators = {}
        
        # Normal range check
        indicators['within_normal_range'] = self.normal_hr_range[0] <= hr_value <= self.normal_hr_range[1]
        
        # Elevated heart rate
        indicators['elevated_hr'] = hr_value > self.normal_hr_range[1]
        
        # Heart rate variability (if we have history)
        if len(self.hr_history) > 1:
            hr_values = list(self.hr_history)
            hr_variance = np.var(hr_values)
            indicators['hr_variance'] = hr_variance
            indicators['hr_std'] = np.std(hr_values)
            
            # Reduced HRV is associated with depression
            indicators['reduced_hrv'] = hr_variance < 50  # Threshold for reduced HRV
        else:
            indicators['hr_variance'] = 0.0
            indicators['hr_std'] = 0.0
            indicators['reduced_hrv'] = False
        
        # Resting heart rate analysis
        if len(self.hr_history) >= 10:
            recent_hr = np.mean(list(self.hr_history)[-10:])
            indicators['elevated_resting_hr'] = recent_hr > 80  # Elevated resting HR
        else:
            indicators['elevated_resting_hr'] = False
        
        return indicators
    
    def _calculate_bp_indicators(self, systolic: float, diastolic: float, map_value: float) -> Dict:
        """Calculate blood pressure indicators"""
        indicators = {}
        
        # Normal range checks
        indicators['systolic_normal'] = self.normal_systolic_range[0] <= systolic <= self.normal_systolic_range[1]
        indicators['diastolic_normal'] = self.normal_diastolic_range[0] <= diastolic <= self.normal_diastolic_range[1]
        
        # Elevated blood pressure
        indicators['elevated_systolic'] = systolic > self.normal_systolic_range[1]
        indicators['elevated_diastolic'] = diastolic > self.normal_diastolic_range[1]
        indicators['elevated_bp'] = indicators['elevated_systolic'] or indicators['elevated_diastolic']
        
        # Hypertension classification
        if systolic >= 140 or diastolic >= 90:
            indicators['hypertension'] = True
        elif systolic >= 130 or diastolic >= 80:
            indicators['pre_hypertension'] = True
        else:
            indicators['hypertension'] = False
            indicators['pre_hypertension'] = False
        
        # Blood pressure variability (if we have history)
        if len(self.bp_history) > 1:
            systolic_values = [bp['systolic'] for bp in self.bp_history]
            diastolic_values = [bp['diastolic'] for bp in self.bp_history]
            
            indicators['systolic_variance'] = np.var(systolic_values)
            indicators['diastolic_variance'] = np.var(diastolic_values)
            indicators['bp_variability'] = np.mean([indicators['systolic_variance'], indicators['diastolic_variance']])
        else:
            indicators['systolic_variance'] = 0.0
            indicators['diastolic_variance'] = 0.0
            indicators['bp_variability'] = 0.0
        
        return indicators
    
    def _update_hr_depression_indicators(self, hr_value: float):
        """Update heart rate depression indicators"""
        # Elevated heart rate (common in depression)
        if hr_value > self.normal_hr_range[1]:
            self.depression_hr_indicators['elevated_hr'] = min(1.0, (hr_value - self.normal_hr_range[1]) / 20)
        else:
            self.depression_hr_indicators['elevated_hr'] = 0.0
        
        # Heart rate variability (reduced HRV is associated with depression)
        if len(self.hr_history) > 5:
            hr_values = list(self.hr_history)
            hr_variance = np.var(hr_values)
            # Normal HRV is typically > 50, reduced HRV < 30
            if hr_variance < 30:
                self.depression_hr_indicators['hr_variability'] = (30 - hr_variance) / 30
            else:
                self.depression_hr_indicators['hr_variability'] = 0.0
        
        # Elevated resting heart rate
        if len(self.hr_history) >= 10:
            recent_hr = np.mean(list(self.hr_history)[-10:])
            if recent_hr > 80:
                self.depression_hr_indicators['resting_hr'] = min(1.0, (recent_hr - 80) / 20)
            else:
                self.depression_hr_indicators['resting_hr'] = 0.0
        
        # Stress response (exaggerated response to stress)
        if len(self.hr_history) >= 3:
            recent_trend = np.mean(list(self.hr_history)[-3:]) - np.mean(list(self.hr_history)[-6:-3])
            if recent_trend > 10:  # Significant increase
                self.depression_hr_indicators['stress_response'] = min(1.0, recent_trend / 20)
            else:
                self.depression_hr_indicators['stress_response'] = 0.0
    
    def _update_bp_depression_indicators(self, systolic: float, diastolic: float, map_value: float):
        """Update blood pressure depression indicators"""
        # Elevated blood pressure
        if systolic > self.normal_systolic_range[1] or diastolic > self.normal_diastolic_range[1]:
            systolic_elevation = max(0, (systolic - self.normal_systolic_range[1]) / 20)
            diastolic_elevation = max(0, (diastolic - self.normal_diastolic_range[1]) / 15)
            self.depression_bp_indicators['elevated_bp'] = max(systolic_elevation, diastolic_elevation)
        else:
            self.depression_bp_indicators['elevated_bp'] = 0.0
        
        # Blood pressure variability
        if len(self.bp_history) > 3:
            systolic_values = [bp['systolic'] for bp in self.bp_history]
            diastolic_values = [bp['diastolic'] for bp in self.bp_history]
            
            systolic_var = np.var(systolic_values)
            diastolic_var = np.var(diastolic_values)
            
            # High BP variability is associated with stress and depression
            if systolic_var > 100 or diastolic_var > 50:
                self.depression_bp_indicators['bp_variability'] = min(1.0, (systolic_var + diastolic_var) / 200)
            else:
                self.depression_bp_indicators['bp_variability'] = 0.0
        
        # Hypertension risk
        if systolic >= 140 or diastolic >= 90:
            self.depression_bp_indicators['hypertension_risk'] = 1.0
        elif systolic >= 130 or diastolic >= 80:
            self.depression_bp_indicators['hypertension_risk'] = 0.5
        else:
            self.depression_bp_indicators['hypertension_risk'] = 0.0
        
        # Stress reactivity
        if len(self.bp_history) >= 3:
            recent_systolic = np.mean([bp['systolic'] for bp in list(self.bp_history)[-3:]])
            previous_systolic = np.mean([bp['systolic'] for bp in list(self.bp_history)[-6:-3]])
            bp_change = recent_systolic - previous_systolic
            
            if bp_change > 10:  # Significant increase
                self.depression_bp_indicators['stress_reactivity'] = min(1.0, bp_change / 20)
            else:
                self.depression_bp_indicators['stress_reactivity'] = 0.0
    
    def get_combined_physiological_risk(self) -> Dict:
        """Calculate combined physiological risk score"""
        # Combine HR and BP indicators
        hr_risk = np.mean(list(self.depression_hr_indicators.values()))
        bp_risk = np.mean(list(self.depression_bp_indicators.values()))
        
        # Weighted combination (HR typically more important for depression)
        combined_risk = 0.6 * hr_risk + 0.4 * bp_risk
        
        # Risk classification
        if combined_risk < 0.3:
            risk_level = "Low Risk"
        elif combined_risk < 0.6:
            risk_level = "Moderate Risk"
        elif combined_risk < 0.8:
            risk_level = "High Risk"
        else:
            risk_level = "Very High Risk"
        
        return {
            'combined_risk_score': combined_risk,
            'risk_level': risk_level,
            'hr_risk': hr_risk,
            'bp_risk': bp_risk,
            'hr_indicators': self.depression_hr_indicators.copy(),
            'bp_indicators': self.depression_bp_indicators.copy()
        }
    
    def reset(self):
        """Reset physiological processor state"""
        self.hr_history.clear()
        self.bp_history.clear()
        self.measurement_timestamps.clear()
        
        # Reset depression indicators
        for key in self.depression_hr_indicators:
            self.depression_hr_indicators[key] = 0.0
        for key in self.depression_bp_indicators:
            self.depression_bp_indicators[key] = 0.0 