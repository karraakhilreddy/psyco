"""
Machine Learning Model for Depression Detection
Trains and uses models to classify depression based on extracted features
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import logging
from typing import Dict, List, Tuple, Optional, Union
import os

logger = logging.getLogger(__name__)

class DepressionDetectionModel:
    """Machine learning model for depression detection"""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize depression detection model
        
        Args:
            model_type: Type of model to use ('random_forest', 'gradient_boosting', 'svm', 'logistic')
        """
        self.model_type = model_type
        
        # Model parameters
        self.model_params = {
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
                'random_state': 42
            },
            'logistic': {
                'C': 1.0,
                'random_state': 42
            }
        }
        
        self.model = self._create_model()
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []
    
    def _create_model(self):
        """Create the specified model"""
        if self.model_type == 'random_forest':
            return RandomForestClassifier(**self.model_params['random_forest'])
        elif self.model_type == 'gradient_boosting':
            return GradientBoostingClassifier(**self.model_params['gradient_boosting'])
        elif self.model_type == 'svm':
            return SVC(**self.model_params['svm'], probability=True)
        elif self.model_type == 'logistic':
            return LogisticRegression(**self.model_params['logistic'])
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def prepare_features(self, features_list: List[Dict]) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare features for training/prediction
        
        Args:
            features_list: List of feature dictionaries
            
        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        if not features_list:
            raise ValueError("No features provided")
        
        # Convert to DataFrame
        df = pd.DataFrame(features_list)
        
        # Select relevant features for depression detection
        feature_columns = [
            # Facial features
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
            'emotional_blunting',
            # Physiological features
            'heart_rate',
            'hr_variability',
            'hr_depression_risk',
            'hrv_depression_risk',
            'resting_hr_depression_risk',
            'stress_response_hr',
            'systolic_bp',
            'diastolic_bp',
            'map_bp',
            'bp_variability',
            'bp_depression_risk',
            'bp_variability_risk',
            'hypertension_risk',
            'stress_reactivity_bp',
            'physiological_risk_score',
            'hr_risk_score',
            'bp_risk_score',
            # Gender features
            'gender_male',
            'gender_female',
            'gender_unknown',
            'gender_confidence',
            'male_probability',
            'female_probability',
            'male_depression_risk',
            'female_depression_risk',
            'unknown_gender_risk'
        ]
        
        # Filter available features
        available_features = [col for col in feature_columns if col in df.columns]
        
        if not available_features:
            raise ValueError("No relevant features found in data")
        
        # Extract feature matrix
        X = df[available_features].fillna(0).values
        self.feature_names = available_features
        
        return X, available_features
    
    def train(self, features_list: List[Dict], labels: List[int], 
              test_size: float = 0.2, random_state: int = 42) -> Dict:
        """
        Train the depression detection model
        
        Args:
            features_list: List of feature dictionaries
            labels: List of labels (0: non-depressed, 1: depressed)
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary containing training results
        """
        try:
            # Prepare features
            X, feature_names = self.prepare_features(features_list)
            y = np.array(labels)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            logger.info(f"Training {self.model_type} model...")
            self.model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_pred = self.model.predict(X_test_scaled)
            y_pred_proba = self.model.predict_proba(X_test_scaled)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            conf_matrix = confusion_matrix(y_test, y_pred)
            class_report = classification_report(y_test, y_pred, output_dict=True)
            
            # Cross-validation score
            cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
            
            self.is_trained = True
            
            results = {
                'accuracy': accuracy,
                'confusion_matrix': conf_matrix,
                'classification_report': class_report,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'feature_importance': self._get_feature_importance(),
                'test_predictions': y_pred,
                'test_probabilities': y_pred_proba,
                'test_labels': y_test
            }
            
            logger.info(f"Training completed. Accuracy: {accuracy:.3f}")
            return results
            
        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise
    
    def predict(self, features: Dict) -> Dict:
        """
        Predict depression probability for a single feature set
        
        Args:
            features: Dictionary containing extracted features
            
        Returns:
            Dictionary containing prediction results
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        try:
            # Prepare features
            X, _ = self.prepare_features([features])
            X_scaled = self.scaler.transform(X)
            
            # Make prediction
            prediction = self.model.predict(X_scaled)[0]
            probability = self.model.predict_proba(X_scaled)[0]
            
            # Calculate depression risk score
            depression_risk = self._calculate_depression_risk(features)
            
            result = {
                'prediction': int(prediction),
                'probability': float(probability[1]),  # Probability of depression
                'depression_risk_score': depression_risk,
                'confidence': self._calculate_confidence(probability),
                'risk_level': self._classify_risk_level(depression_risk)
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise
    
    def predict_batch(self, features_list: List[Dict]) -> List[Dict]:
        """
        Predict depression for multiple feature sets
        
        Args:
            features_list: List of feature dictionaries
            
        Returns:
            List of prediction results
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        try:
            # Prepare features
            X, _ = self.prepare_features(features_list)
            X_scaled = self.scaler.transform(X)
            
            # Make predictions
            predictions = self.model.predict(X_scaled)
            probabilities = self.model.predict_proba(X_scaled)
            
            results = []
            for i, features in enumerate(features_list):
                depression_risk = self._calculate_depression_risk(features)
                
                result = {
                    'prediction': int(predictions[i]),
                    'probability': float(probabilities[i][1]),
                    'depression_risk_score': depression_risk,
                    'confidence': self._calculate_confidence(probabilities[i]),
                    'risk_level': self._classify_risk_level(depression_risk)
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Error during batch prediction: {e}")
            raise
    
    def _calculate_depression_risk(self, features: Dict) -> float:
        """
        Calculate depression risk score based on features
        
        Args:
            features: Dictionary containing extracted features
            
        Returns:
            Depression risk score (0-1)
        """
        # Weighted combination of depression indicators
        weights = {
            # Behavioral indicators
            'flat_affect_indicator': 0.20,
            'sadness_indicator': 0.15,
            'fatigue_indicator': 0.10,
            'social_withdrawal': 0.10,
            'emotional_blunting': 0.10,
            'reduced_blink_rate': 0.05,
            # Physiological indicators
            'hr_depression_risk': 0.10,
            'hrv_depression_risk': 0.05,
            'resting_hr_depression_risk': 0.05,
            'stress_response_hr': 0.03,
            'bp_depression_risk': 0.03,
            'hypertension_risk': 0.02,
            'stress_reactivity_bp': 0.02
        }
        
        risk_score = 0.0
        total_weight = 0.0
        
        for feature, weight in weights.items():
            if feature in features:
                risk_score += features[feature] * weight
                total_weight += weight
        
        # Normalize by total weight
        if total_weight > 0:
            risk_score /= total_weight
        
        return min(1.0, max(0.0, risk_score))
    
    def _calculate_confidence(self, probability: np.ndarray) -> float:
        """
        Calculate confidence in prediction
        
        Args:
            probability: Probability array from model
            
        Returns:
            Confidence score (0-1)
        """
        # Confidence is based on how certain the model is
        max_prob = np.max(probability)
        return float(max_prob)
    
    def _classify_risk_level(self, risk_score: float) -> str:
        """
        Classify depression risk level
        
        Args:
            risk_score: Depression risk score (0-1)
            
        Returns:
            Risk level classification
        """
        if risk_score < 0.3:
            return "Low Risk"
        elif risk_score < 0.6:
            return "Moderate Risk"
        elif risk_score < 0.8:
            return "High Risk"
        else:
            return "Very High Risk"
    
    def _get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores"""
        if not self.is_trained:
            return {}
        
        if hasattr(self.model, 'feature_importances_'):
            importance_dict = dict(zip(self.feature_names, self.model.feature_importances_))
        elif hasattr(self.model, 'coef_'):
            # For linear models, use absolute coefficients
            importance_dict = dict(zip(self.feature_names, np.abs(self.model.coef_[0])))
        else:
            importance_dict = {}
        
        return importance_dict
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        try:
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'model_type': self.model_type,
                'is_trained': self.is_trained
            }
            joblib.dump(model_data, filepath)
            logger.info(f"Model saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        try:
            model_data = joblib.load(filepath)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.model_type = model_data['model_type']
            self.is_trained = model_data['is_trained']
            logger.info(f"Model loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def get_model_info(self) -> Dict:
        """Get information about the current model"""
        return {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'feature_names': self.feature_names,
            'n_features': len(self.feature_names) if self.feature_names else 0
        } 