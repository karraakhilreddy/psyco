"""
Feature Extraction Module for Depression Detection
Extracts behavioral and facial features that indicate depression
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from collections import deque
import cv2
try:
    from .physiological_processor import PhysiologicalProcessor
except ImportError:
    from physiological_processor import PhysiologicalProcessor

logger = logging.getLogger(__name__)

class FeatureExtractor:
    """Extracts features from video frames for depression detection"""
    
    def __init__(self, window_size: int = 30):
        """
        Initialize feature extractor
        
        Args:
            window_size: Number of frames to consider for temporal features
        """
        self.window_size = window_size
        self.feature_history = deque(maxlen=window_size)
        
        # Thresholds for feature detection
        self.EAR_THRESHOLD = 0.2  # Eye aspect ratio threshold for blink detection
        self.MAR_THRESHOLD = 0.5  # Mouth aspect ratio threshold for expression
        self.BLINK_DURATION_THRESHOLD = 0.15  # Minimum blink duration (seconds)
        
        # Initialize feature tracking
        self.blink_count = 0
        self.last_blink_time = 0
        self.eye_movement_history = []
        self.expression_history = []
        
        # Initialize physiological processor
        self.physiological_processor = PhysiologicalProcessor(window_size=window_size)
        
    def extract_features(self, frame_data: Dict) -> Dict:
        """
        Extract comprehensive features from frame data
        
        Args:
            frame_data: Dictionary containing facial features and landmarks
            
        Returns:
            Dictionary containing extracted features
        """
        features = {}
        
        if not frame_data.get('face_detected', False):
            return self._get_default_features()
        
        facial_features = frame_data.get('facial_features', {})
        
        # Basic facial features
        features.update(self._extract_basic_features(facial_features))
        
        # Temporal features (if we have history)
        if len(self.feature_history) > 0:
            features.update(self._extract_temporal_features(facial_features))
        
        # Behavioral features
        features.update(self._extract_behavioral_features(facial_features))
        
        # Depression-specific indicators
        features.update(self._extract_depression_indicators(facial_features))
        
        # Physiological indicators (if available)
        if 'physiological_data' in frame_data:
            features.update(self._extract_physiological_features(frame_data['physiological_data']))
        
        # Gender classification (if available)
        if 'gender' in frame_data:
            features.update(self._extract_gender_features(frame_data['gender']))
        
        # Update history
        self.feature_history.append(facial_features)
        
        return features
    
    def _extract_gender_features(self, gender_data: Dict) -> Dict:
        """Extract gender-related features"""
        features = {}
        
        # Gender classification
        gender = gender_data.get('gender', 'Unknown')
        confidence = gender_data.get('confidence', 0.0)
        male_prob = gender_data.get('male_prob', 0.5)
        female_prob = gender_data.get('female_prob', 0.5)
        
        # Encode gender as numerical features
        features['gender_male'] = 1.0 if gender == 'Male' else 0.0
        features['gender_female'] = 1.0 if gender == 'Female' else 0.0
        features['gender_unknown'] = 1.0 if gender == 'Unknown' else 0.0
        
        # Gender confidence
        features['gender_confidence'] = confidence
        
        # Gender probabilities
        features['male_probability'] = male_prob
        features['female_probability'] = female_prob
        
        # Gender-based depression risk factors (research shows different patterns)
        if gender == 'Male':
            features['male_depression_risk'] = 0.0  # Baseline for males
        elif gender == 'Female':
            features['female_depression_risk'] = 0.0  # Baseline for females
        else:
            features['unknown_gender_risk'] = 0.0
        
        return features
    
    def _extract_basic_features(self, facial_features: Dict) -> Dict:
        """Extract basic facial features"""
        features = {}
        
        # Eye features
        features['left_eye_aspect_ratio'] = facial_features.get('left_eye_aspect_ratio', 0.0)
        features['right_eye_aspect_ratio'] = facial_features.get('right_eye_aspect_ratio', 0.0)
        features['average_eye_aspect_ratio'] = facial_features.get('average_eye_aspect_ratio', 0.0)
        
        # Mouth features
        features['mouth_aspect_ratio'] = facial_features.get('mouth_aspect_ratio', 0.0)
        
        # Eye openness indicators
        features['left_eye_open'] = features['left_eye_aspect_ratio'] > self.EAR_THRESHOLD
        features['right_eye_open'] = features['right_eye_aspect_ratio'] > self.EAR_THRESHOLD
        features['both_eyes_open'] = features['left_eye_open'] and features['right_eye_open']
        
        return features
    
    def _extract_temporal_features(self, current_features: Dict) -> Dict:
        """Extract temporal features based on feature history"""
        features = {}
        
        if len(self.feature_history) < 2:
            return features
        
        # Calculate blink rate
        blink_events = self._detect_blinks()
        features['blink_rate'] = blink_events / len(self.feature_history) if len(self.feature_history) > 0 else 0
        
        # Eye movement patterns
        eye_movement_variance = self._calculate_eye_movement_variance()
        features['eye_movement_variance'] = eye_movement_variance
        
        # Expression stability
        expression_stability = self._calculate_expression_stability()
        features['expression_stability'] = expression_stability
        
        # Temporal consistency
        features['temporal_consistency'] = self._calculate_temporal_consistency()
        
        return features
    
    def _extract_behavioral_features(self, facial_features: Dict) -> Dict:
        """Extract behavioral features that indicate depression"""
        features = {}
        
        # Reduced facial expressiveness (common in depression)
        ear = facial_features.get('average_eye_aspect_ratio', 0.0)
        mar = facial_features.get('mouth_aspect_ratio', 0.0)
        
        # Calculate expressiveness score
        expressiveness_score = (ear + mar) / 2
        features['facial_expressiveness'] = expressiveness_score
        
        # Reduced eye contact (indicated by low eye aspect ratio)
        features['eye_contact_quality'] = ear
        
        # Flat affect indicators
        features['flat_affect_indicator'] = self._detect_flat_affect(facial_features)
        
        # Reduced blink rate (common in depression)
        features['reduced_blink_rate'] = self._detect_reduced_blink_rate()
        
        return features
    
    def _extract_depression_indicators(self, facial_features: Dict) -> Dict:
        """Extract specific indicators of depression"""
        indicators = {}
        
        # Sadness indicators
        indicators['sadness_indicator'] = self._detect_sadness(facial_features)
        
        # Fatigue indicators
        indicators['fatigue_indicator'] = self._detect_fatigue(facial_features)
        
        # Social withdrawal indicators
        indicators['social_withdrawal'] = self._detect_social_withdrawal(facial_features)
        
        # Emotional blunting
        indicators['emotional_blunting'] = self._detect_emotional_blunting(facial_features)
        
        return indicators
    
    def _detect_blinks(self) -> int:
        """Detect blink events in the feature history"""
        blink_count = 0
        in_blink = False
        
        for features in self.feature_history:
            ear = features.get('average_eye_aspect_ratio', 0.0)
            
            if ear < self.EAR_THRESHOLD and not in_blink:
                blink_count += 1
                in_blink = True
            elif ear >= self.EAR_THRESHOLD:
                in_blink = False
        
        return blink_count
    
    def _calculate_eye_movement_variance(self) -> float:
        """Calculate variance in eye movements"""
        if len(self.feature_history) < 2:
            return 0.0
        
        ear_values = [f.get('average_eye_aspect_ratio', 0.0) for f in self.feature_history]
        return np.var(ear_values)
    
    def _calculate_expression_stability(self) -> float:
        """Calculate stability of facial expressions"""
        if len(self.feature_history) < 2:
            return 0.0
        
        mar_values = [f.get('mouth_aspect_ratio', 0.0) for f in self.feature_history]
        return 1.0 - np.var(mar_values)  # Higher stability = lower variance
    
    def _calculate_temporal_consistency(self) -> float:
        """Calculate temporal consistency of features"""
        if len(self.feature_history) < 2:
            return 0.0
        
        # Calculate correlation between consecutive frames
        features_list = list(self.feature_history)
        consistency_scores = []
        
        for i in range(1, len(features_list)):
            prev = features_list[i-1]
            curr = features_list[i]
            
            # Calculate similarity between consecutive frames
            similarity = self._calculate_feature_similarity(prev, curr)
            consistency_scores.append(similarity)
        
        return np.mean(consistency_scores) if consistency_scores else 0.0
    
    def _calculate_feature_similarity(self, features1: Dict, features2: Dict) -> float:
        """Calculate similarity between two feature sets"""
        keys = ['average_eye_aspect_ratio', 'mouth_aspect_ratio']
        
        similarities = []
        for key in keys:
            val1 = features1.get(key, 0.0)
            val2 = features2.get(key, 0.0)
            
            # Normalize difference
            diff = abs(val1 - val2)
            max_val = max(val1, val2) if max(val1, val2) > 0 else 1.0
            similarity = 1.0 - (diff / max_val)
            similarities.append(similarity)
        
        return np.mean(similarities)
    
    def _detect_flat_affect(self, facial_features: Dict) -> float:
        """Detect flat affect (reduced emotional expression)"""
        ear = facial_features.get('average_eye_aspect_ratio', 0.0)
        mar = facial_features.get('mouth_aspect_ratio', 0.0)
        
        # Flat affect is indicated by reduced expressiveness
        # Normal ranges: EAR ~0.2-0.3, MAR ~0.2-0.4
        ear_score = max(0, (0.25 - ear) / 0.25)  # Higher score for lower EAR
        mar_score = max(0, (0.3 - mar) / 0.3)     # Higher score for lower MAR
        
        return (ear_score + mar_score) / 2
    
    def _detect_reduced_blink_rate(self) -> float:
        """Detect reduced blink rate (common in depression)"""
        if len(self.feature_history) < 10:
            return 0.0
        
        # Calculate blink rate
        blink_count = self._detect_blinks()
        blink_rate = blink_count / len(self.feature_history)
        
        # Normal blink rate is ~15-20 blinks per minute
        # Convert to per-frame rate (assuming 30 fps)
        normal_blink_rate = 0.01  # ~15 blinks per minute at 30 fps
        reduced_score = max(0, (normal_blink_rate - blink_rate) / normal_blink_rate)
        
        return min(1.0, reduced_score)
    
    def _detect_sadness(self, facial_features: Dict) -> float:
        """Detect sadness indicators"""
        mar = facial_features.get('mouth_aspect_ratio', 0.0)
        ear = facial_features.get('average_eye_aspect_ratio', 0.0)
        
        # Sadness indicators: downturned mouth, drooping eyes
        mouth_sadness = max(0, (0.2 - mar) / 0.2)  # Lower MAR indicates sadness
        eye_sadness = max(0, (0.25 - ear) / 0.25)   # Lower EAR indicates drooping
        
        return (mouth_sadness + eye_sadness) / 2
    
    def _detect_fatigue(self, facial_features: Dict) -> float:
        """Detect fatigue indicators"""
        ear = facial_features.get('average_eye_aspect_ratio', 0.0)
        
        # Fatigue indicators: drooping eyelids, reduced eye openness
        fatigue_score = max(0, (0.25 - ear) / 0.25)
        
        return fatigue_score
    
    def _detect_social_withdrawal(self, facial_features: Dict) -> float:
        """Detect social withdrawal indicators"""
        ear = facial_features.get('average_eye_aspect_ratio', 0.0)
        
        # Social withdrawal: reduced eye contact, avoiding gaze
        withdrawal_score = max(0, (0.25 - ear) / 0.25)
        
        return withdrawal_score
    
    def _detect_emotional_blunting(self, facial_features: Dict) -> float:
        """Detect emotional blunting (reduced emotional expression)"""
        mar = facial_features.get('mouth_aspect_ratio', 0.0)
        
        # Emotional blunting: reduced mouth movement, flat expressions
        blunting_score = max(0, (0.3 - mar) / 0.3)
        
        return blunting_score
    
    def _extract_physiological_features(self, physiological_data: Dict) -> Dict:
        """Extract physiological features for depression detection"""
        features = {}
        
        # Process heart rate if available
        if 'heart_rate' in physiological_data:
            hr_result = self.physiological_processor.process_heart_rate(
                physiological_data['heart_rate'],
                physiological_data.get('timestamp')
            )
            features.update({
                'heart_rate': hr_result['heart_rate'],
                'hr_elevated': hr_result['indicators'].get('elevated_hr', False),
                'hr_variability': hr_result['indicators'].get('hr_variance', 0.0),
                'reduced_hrv': hr_result['indicators'].get('reduced_hrv', False),
                'elevated_resting_hr': hr_result['indicators'].get('elevated_resting_hr', False),
                'hr_depression_risk': hr_result['depression_indicators']['elevated_hr'],
                'hrv_depression_risk': hr_result['depression_indicators']['hr_variability'],
                'resting_hr_depression_risk': hr_result['depression_indicators']['resting_hr'],
                'stress_response_hr': hr_result['depression_indicators']['stress_response']
            })
        
        # Process blood pressure if available
        if 'systolic' in physiological_data and 'diastolic' in physiological_data:
            bp_result = self.physiological_processor.process_blood_pressure(
                physiological_data['systolic'],
                physiological_data['diastolic'],
                physiological_data.get('timestamp')
            )
            features.update({
                'systolic_bp': bp_result['systolic'],
                'diastolic_bp': bp_result['diastolic'],
                'map_bp': bp_result['map'],
                'elevated_bp': bp_result['indicators'].get('elevated_bp', False),
                'hypertension': bp_result['indicators'].get('hypertension', False),
                'bp_variability': bp_result['indicators'].get('bp_variability', 0.0),
                'bp_depression_risk': bp_result['depression_indicators']['elevated_bp'],
                'bp_variability_risk': bp_result['depression_indicators']['bp_variability'],
                'hypertension_risk': bp_result['depression_indicators']['hypertension_risk'],
                'stress_reactivity_bp': bp_result['depression_indicators']['stress_reactivity']
            })
        
        # Combined physiological risk
        combined_risk = self.physiological_processor.get_combined_physiological_risk()
        features.update({
            'physiological_risk_score': combined_risk['combined_risk_score'],
            'physiological_risk_level': combined_risk['risk_level'],
            'hr_risk_score': combined_risk['hr_risk'],
            'bp_risk_score': combined_risk['bp_risk']
        })
        
        return features
    
    def _get_default_features(self) -> Dict:
        """Return default features when no face is detected"""
        return {
            'face_detected': False,
            'left_eye_aspect_ratio': 0.0,
            'right_eye_aspect_ratio': 0.0,
            'average_eye_aspect_ratio': 0.0,
            'mouth_aspect_ratio': 0.0,
            'left_eye_open': False,
            'right_eye_open': False,
            'both_eyes_open': False,
            'blink_rate': 0.0,
            'eye_movement_variance': 0.0,
            'expression_stability': 0.0,
            'temporal_consistency': 0.0,
            'facial_expressiveness': 0.0,
            'eye_contact_quality': 0.0,
            'flat_affect_indicator': 0.0,
            'reduced_blink_rate': 0.0,
            'sadness_indicator': 0.0,
            'fatigue_indicator': 0.0,
            'social_withdrawal': 0.0,
            'emotional_blunting': 0.0,
            # Physiological features (default values)
            'heart_rate': 0.0,
            'hr_elevated': False,
            'hr_variability': 0.0,
            'reduced_hrv': False,
            'elevated_resting_hr': False,
            'hr_depression_risk': 0.0,
            'hrv_depression_risk': 0.0,
            'resting_hr_depression_risk': 0.0,
            'stress_response_hr': 0.0,
            'systolic_bp': 0.0,
            'diastolic_bp': 0.0,
            'map_bp': 0.0,
            'elevated_bp': False,
            'hypertension': False,
            'bp_variability': 0.0,
            'bp_depression_risk': 0.0,
            'bp_variability_risk': 0.0,
            'hypertension_risk': 0.0,
            'stress_reactivity_bp': 0.0,
            'physiological_risk_score': 0.0,
            'physiological_risk_level': 'Unknown',
            'hr_risk_score': 0.0,
            'bp_risk_score': 0.0,
            # Gender features (default values)
            'gender_male': 0.0,
            'gender_female': 0.0,
            'gender_unknown': 1.0,
            'gender_confidence': 0.0,
            'male_probability': 0.5,
            'female_probability': 0.5,
            'male_depression_risk': 0.0,
            'female_depression_risk': 0.0,
            'unknown_gender_risk': 0.0
        }
    
    def reset(self):
        """Reset feature extractor state"""
        self.feature_history.clear()
        self.blink_count = 0
        self.last_blink_time = 0
        self.eye_movement_history.clear()
        self.expression_history.clear() 