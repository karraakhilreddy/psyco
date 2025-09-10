"""
Physiological Sensors Configuration
Settings for heart rate and blood pressure monitoring
"""

# Physiological sensor settings
PHYSIOLOGICAL_CONFIG = {
    # Heart rate monitoring
    'heart_rate': {
        'enabled': True,
        'sampling_rate': 1.0,  # Hz
        'normal_range': (60, 100),  # BPM
        'elevated_threshold': 100,  # BPM
        'depression_indicators': {
            'elevated_resting_hr': 80,  # BPM
            'reduced_hrv_threshold': 30,  # ms²
            'stress_response_threshold': 10  # BPM increase
        }
    },
    
    # Blood pressure monitoring
    'blood_pressure': {
        'enabled': True,
        'sampling_rate': 0.2,  # Hz (less frequent than HR)
        'normal_ranges': {
            'systolic': (90, 140),  # mmHg
            'diastolic': (60, 90),  # mmHg
        },
        'hypertension_thresholds': {
            'stage1': (130, 139, 80, 89),
            'stage2': (140, 159, 90, 99),
            'crisis': (180, 200, 110, 120)
        },
        'depression_indicators': {
            'elevated_bp_threshold': 140,  # mmHg systolic
            'bp_variability_threshold': 100,  # mmHg²
            'stress_reactivity_threshold': 10  # mmHg increase
        }
    },
    
    # Sensor connection settings
    'sensors': {
        'heart_rate': {
            'type': 'bluetooth',  # or 'serial', 'usb'
            'port': None,  # Auto-detect
            'baud_rate': 9600,
            'timeout': 5.0
        },
        'blood_pressure': {
            'type': 'bluetooth',
            'port': None,
            'baud_rate': 9600,
            'timeout': 10.0
        }
    },
    
    # Data processing
    'processing': {
        'window_size': 30,  # Number of samples for analysis
        'smoothing_factor': 0.8,  # Exponential smoothing
        'outlier_threshold': 3.0,  # Standard deviations
        'min_valid_samples': 5  # Minimum samples for analysis
    },
    
    # Risk assessment weights
    'risk_weights': {
        'heart_rate': 0.6,
        'blood_pressure': 0.4,
        'hr_elevated': 0.25,
        'hr_variability': 0.20,
        'resting_hr': 0.15,
        'stress_response': 0.10,
        'bp_elevated': 0.15,
        'bp_variability': 0.15,
        'hypertension': 0.10
    }
}

# Supported sensor types
SUPPORTED_SENSORS = {
    'heart_rate': [
        'polar_h10',
        'wahoo_tickr',
        'garmin_hr',
        'fitbit_hr',
        'apple_watch',
        'generic_bluetooth'
    ],
    'blood_pressure': [
        'omron_connect',
        'qardio_arm',
        'withings_bpm',
        'generic_bp_monitor'
    ]
}

# Depression-related physiological patterns
DEPRESSION_PATTERNS = {
    'heart_rate': {
        'elevated_resting': '>80 BPM at rest',
        'reduced_variability': '<30 ms² HRV',
        'exaggerated_stress_response': '>15 BPM increase to stress',
        'tachycardia': '>100 BPM sustained'
    },
    'blood_pressure': {
        'elevated_baseline': '>140/90 mmHg',
        'increased_variability': '>100 mmHg² variance',
        'stress_reactivity': '>10 mmHg increase to stress',
        'hypertension': '>130/80 mmHg'
    },
    'combined': {
        'autonomic_dysfunction': 'Reduced HRV + elevated BP',
        'stress_hyperreactivity': 'Exaggerated response to stressors',
        'cardiovascular_risk': 'Multiple elevated parameters'
    }
}

def get_sensor_config(sensor_type: str) -> dict:
    """Get configuration for a specific sensor type"""
    if sensor_type in PHYSIOLOGICAL_CONFIG['sensors']:
        return PHYSIOLOGICAL_CONFIG['sensors'][sensor_type]
    else:
        raise ValueError(f"Unknown sensor type: {sensor_type}")

def get_depression_thresholds(signal_type: str) -> dict:
    """Get depression-related thresholds for a signal type"""
    if signal_type in PHYSIOLOGICAL_CONFIG:
        return PHYSIOLOGICAL_CONFIG[signal_type]['depression_indicators']
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")

def validate_physiological_data(data: dict) -> bool:
    """Validate physiological data ranges"""
    if 'heart_rate' in data:
        hr = data['heart_rate']
        if not (40 <= hr <= 200):
            return False
    
    if 'systolic' in data and 'diastolic' in data:
        systolic = data['systolic']
        diastolic = data['diastolic']
        if not (70 <= systolic <= 200) or not (40 <= diastolic <= 120):
            return False
    
    return True

def calculate_physiological_risk_score(hr_data: dict, bp_data: dict) -> float:
    """Calculate combined physiological risk score"""
    risk_score = 0.0
    weights = PHYSIOLOGICAL_CONFIG['risk_weights']
    
    # Heart rate risk factors
    if 'elevated_hr' in hr_data:
        risk_score += weights['hr_elevated'] * hr_data['elevated_hr']
    
    if 'hr_variability' in hr_data:
        risk_score += weights['hr_variability'] * hr_data['hr_variability']
    
    if 'resting_hr' in hr_data:
        risk_score += weights['resting_hr'] * hr_data['resting_hr']
    
    if 'stress_response' in hr_data:
        risk_score += weights['stress_response'] * hr_data['stress_response']
    
    # Blood pressure risk factors
    if 'elevated_bp' in bp_data:
        risk_score += weights['bp_elevated'] * bp_data['elevated_bp']
    
    if 'bp_variability' in bp_data:
        risk_score += weights['bp_variability'] * bp_data['bp_variability']
    
    if 'hypertension' in bp_data:
        risk_score += weights['hypertension'] * bp_data['hypertension']
    
    return min(1.0, risk_score) 