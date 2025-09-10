"""
Physiological Signals Demo for Depression Detection
Demonstrates how to integrate heart rate and blood pressure data
"""

import time
import random
import numpy as np
from typing import Dict, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def simulate_physiological_data(duration_seconds: int = 60, 
                              sampling_rate: float = 1.0) -> List[Dict]:
    """
    Simulate physiological data for demonstration
    
    Args:
        duration_seconds: Duration of simulation in seconds
        sampling_rate: Sampling rate in Hz
        
    Returns:
        List of physiological data dictionaries
    """
    num_samples = int(duration_seconds * sampling_rate)
    data = []
    
    # Base values
    base_hr = 75  # Base heart rate
    base_systolic = 120  # Base systolic BP
    base_diastolic = 80  # Base diastolic BP
    
    # Depression-related variations
    depression_factor = 0.3  # 30% chance of depression-like patterns
    
    for i in range(num_samples):
        timestamp = time.time() + i / sampling_rate
        
        # Simulate heart rate with depression patterns
        if random.random() < depression_factor:
            # Depression-like patterns: elevated HR, reduced variability
            hr = base_hr + np.random.normal(15, 5)  # Elevated HR
            hr_variability = random.uniform(5, 15)  # Reduced variability
        else:
            # Normal patterns
            hr = base_hr + np.random.normal(0, 8)
            hr_variability = random.uniform(20, 40)
        
        # Simulate blood pressure
        if random.random() < depression_factor:
            # Depression-like patterns: elevated BP, increased variability
            systolic = base_systolic + np.random.normal(10, 8)
            diastolic = base_diastolic + np.random.normal(5, 6)
        else:
            # Normal patterns
            systolic = base_systolic + np.random.normal(0, 5)
            diastolic = base_diastolic + np.random.normal(0, 3)
        
        # Add some stress events
        if i % 20 == 0:  # Stress event every 20 seconds
            hr += random.uniform(10, 20)
            systolic += random.uniform(5, 15)
            diastolic += random.uniform(3, 10)
        
        data.append({
            'timestamp': timestamp,
            'heart_rate': max(40, min(200, hr)),  # Clamp to realistic range
            'systolic': max(70, min(200, systolic)),
            'diastolic': max(40, min(120, diastolic))
        })
    
    return data

def demonstrate_physiological_integration():
    """Demonstrate physiological signal integration"""
    print("="*60)
    print("PHYSIOLOGICAL SIGNALS INTEGRATION DEMO")
    print("="*60)
    
    # Import required modules
    try:
        from physiological_processor import PhysiologicalProcessor
        from feature_extractor import FeatureExtractor
        from ml_model import DepressionDetectionModel
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure you're running from the src directory")
        return
    
    # Initialize processors
    phys_processor = PhysiologicalProcessor(window_size=30)
    feature_extractor = FeatureExtractor(window_size=30)
    
    # Simulate physiological data
    print("\n1. Simulating physiological data...")
    phys_data = simulate_physiological_data(duration_seconds=30, sampling_rate=1.0)
    print(f"   Generated {len(phys_data)} data points")
    
    # Process physiological data
    print("\n2. Processing physiological signals...")
    hr_results = []
    bp_results = []
    
    for data_point in phys_data:
        # Process heart rate
        hr_result = phys_processor.process_heart_rate(
            data_point['heart_rate'], 
            data_point['timestamp']
        )
        hr_results.append(hr_result)
        
        # Process blood pressure
        bp_result = phys_processor.process_blood_pressure(
            data_point['systolic'],
            data_point['diastolic'],
            data_point['timestamp']
        )
        bp_results.append(bp_result)
    
    # Show results
    print("\n3. Physiological Analysis Results:")
    print("-" * 40)
    
    # Heart rate analysis
    recent_hr = hr_results[-5:]  # Last 5 measurements
    avg_hr = np.mean([r['heart_rate'] for r in recent_hr])
    hr_risk = np.mean([r['depression_indicators']['elevated_hr'] for r in recent_hr])
    
    print(f"   Average Heart Rate: {avg_hr:.1f} BPM")
    print(f"   HR Depression Risk: {hr_risk:.3f}")
    
    # Blood pressure analysis
    recent_bp = bp_results[-5:]
    avg_systolic = np.mean([r['systolic'] for r in recent_bp])
    avg_diastolic = np.mean([r['diastolic'] for r in recent_bp])
    bp_risk = np.mean([r['depression_indicators']['elevated_bp'] for r in recent_bp])
    
    print(f"   Average BP: {avg_systolic:.0f}/{avg_diastolic:.0f} mmHg")
    print(f"   BP Depression Risk: {bp_risk:.3f}")
    
    # Combined risk assessment
    combined_risk = phys_processor.get_combined_physiological_risk()
    print(f"   Combined Physiological Risk: {combined_risk['combined_risk_score']:.3f}")
    print(f"   Risk Level: {combined_risk['risk_level']}")
    
    # Demonstrate feature extraction
    print("\n4. Feature Extraction Demo:")
    print("-" * 40)
    
    # Create sample frame data with physiological data
    sample_frame_data = {
        'face_detected': True,
        'facial_features': {
            'average_eye_aspect_ratio': 0.25,
            'mouth_aspect_ratio': 0.35
        },
        'physiological_data': {
            'heart_rate': avg_hr,
            'systolic': avg_systolic,
            'diastolic': avg_diastolic,
            'timestamp': time.time()
        }
    }
    
    # Extract features
    features = feature_extractor.extract_features(sample_frame_data)
    
    # Show key physiological features
    print(f"   Heart Rate: {features.get('heart_rate', 0):.1f} BPM")
    print(f"   HR Variability: {features.get('hr_variability', 0):.2f}")
    print(f"   HR Depression Risk: {features.get('hr_depression_risk', 0):.3f}")
    print(f"   Systolic BP: {features.get('systolic_bp', 0):.0f} mmHg")
    print(f"   Diastolic BP: {features.get('diastolic_bp', 0):.0f} mmHg")
    print(f"   BP Depression Risk: {features.get('bp_depression_risk', 0):.3f}")
    print(f"   Physiological Risk Score: {features.get('physiological_risk_score', 0):.3f}")
    print(f"   Risk Level: {features.get('physiological_risk_level', 'Unknown')}")
    
    # Show integration with ML model
    print("\n5. Machine Learning Integration:")
    print("-" * 40)
    
    # Initialize model (for demonstration)
    model = DepressionDetectionModel()
    
    # Show available features for training
    available_features = [k for k, v in features.items() if isinstance(v, (int, float)) and v != 0]
    print(f"   Available features for training: {len(available_features)}")
    print(f"   Feature names: {available_features[:10]}...")  # Show first 10
    
    print("\n" + "="*60)
    print("DEMO COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("1. Connect real physiological sensors")
    print("2. Train model with physiological data")
    print("3. Integrate with main application")
    print("4. Customize risk thresholds")

if __name__ == "__main__":
    demonstrate_physiological_integration() 