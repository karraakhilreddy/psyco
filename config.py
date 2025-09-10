"""
Configuration settings for Depression Detection Project
"""

import os
from typing import Dict, Any

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
LOGS_DIR = os.path.join(PROJECT_ROOT, 'logs')

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Video processing settings
VIDEO_CONFIG = {
    'camera_id': 0,
    'frame_width': 640,
    'frame_height': 480,
    'fps': 30,
    'display_width': 800,
    'display_height': 600
}

# Feature extraction settings
FEATURE_CONFIG = {
    'window_size': 30,  # Number of frames for temporal features
    'ear_threshold': 0.2,  # Eye aspect ratio threshold
    'mar_threshold': 0.5,  # Mouth aspect ratio threshold
    'blink_duration_threshold': 0.15,  # Minimum blink duration (seconds)
    'min_face_confidence': 0.5,  # Minimum confidence for face detection
    'min_tracking_confidence': 0.5  # Minimum confidence for landmark tracking
}

# Machine learning model settings
ML_CONFIG = {
    'default_model_type': 'random_forest',
    'test_size': 0.2,
    'random_state': 42,
    'cv_folds': 5,
    'model_params': {
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42
        },
        'gradient_boosting': {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 5,
            'random_state': 42
        },
        'svm': {
            'C': 1.0,
            'kernel': 'rbf',
            'random_state': 42,
            'probability': True
        },
        'logistic': {
            'C': 1.0,
            'random_state': 42
        }
    }
}

# Depression risk assessment settings
RISK_CONFIG = {
    'weights': {
        'flat_affect_indicator': 0.25,
        'sadness_indicator': 0.20,
        'fatigue_indicator': 0.15,
        'social_withdrawal': 0.15,
        'emotional_blunting': 0.15,
        'reduced_blink_rate': 0.10
    },
    'risk_thresholds': {
        'low': 0.3,
        'moderate': 0.6,
        'high': 0.8,
        'very_high': 1.0
    }
}

# Logging settings
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': os.path.join(LOGS_DIR, 'depression_detection.log')
}

# Model file paths
MODEL_PATHS = {
    'dlib_shape_predictor': os.path.join(MODELS_DIR, 'shape_predictor_68_face_landmarks.dat'),
    'trained_model': os.path.join(MODELS_DIR, 'depression_detector.pkl'),
    'scaler': os.path.join(MODELS_DIR, 'feature_scaler.pkl')
}

# Feature columns for model training
FEATURE_COLUMNS = [
    'average_eye_aspect_ratio',
    'mouth_aspect_ratio',
    'blink_rate',
    'eye_movement_variance',
    'expression_stability',
    'temporal_consistency',
    'facial_expressiveness',
    'eye_contact_quality',
    'flat_affect_indicator',
    'reduced_blink_rate',
    'sadness_indicator',
    'fatigue_indicator',
    'social_withdrawal',
    'emotional_blunting'
]

# MediaPipe face mesh landmark indices
LANDMARK_INDICES = {
    'left_eye': [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    'right_eye': [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    'mouth': [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
}

# Application settings
APP_CONFIG = {
    'save_results': True,
    'auto_save_interval': 300,  # Save every 5 minutes
    'max_history_size': 1000,  # Maximum number of frames to keep in history
    'confidence_threshold': 0.7,  # Minimum confidence for predictions
    'enable_demo_mode': False
}

def get_config() -> Dict[str, Any]:
    """Get all configuration settings"""
    return {
        'video': VIDEO_CONFIG,
        'feature': FEATURE_CONFIG,
        'ml': ML_CONFIG,
        'risk': RISK_CONFIG,
        'logging': LOGGING_CONFIG,
        'model_paths': MODEL_PATHS,
        'feature_columns': FEATURE_COLUMNS,
        'landmark_indices': LANDMARK_INDICES,
        'app': APP_CONFIG
    }

def update_config(section: str, key: str, value: Any) -> None:
    """Update a specific configuration value"""
    if section == 'video':
        VIDEO_CONFIG[key] = value
    elif section == 'feature':
        FEATURE_CONFIG[key] = value
    elif section == 'ml':
        ML_CONFIG[key] = value
    elif section == 'risk':
        RISK_CONFIG[key] = value
    elif section == 'app':
        APP_CONFIG[key] = value
    else:
        raise ValueError(f"Unknown configuration section: {section}") 