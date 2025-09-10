"""
rPPG (Remote Photoplethysmography) Demo
Demonstrates heart rate extraction from video using facial color changes
"""

import cv2
import numpy as np
import time
import logging
from typing import Dict, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def simulate_video_with_heart_rate(duration_seconds: int = 30, fps: float = 30.0) -> List[np.ndarray]:
    """
    Simulate video frames with heart rate variations
    
    Args:
        duration_seconds: Duration of simulation
        fps: Frame rate
        
    Returns:
        List of video frames
    """
    frames = []
    num_frames = int(duration_seconds * fps)
    
    # Video parameters
    width, height = 640, 480
    
    # Heart rate simulation parameters
    base_hr = 75  # Base heart rate
    hr_variation = 5  # Heart rate variation
    breathing_rate = 0.2  # Hz
    
    for i in range(num_frames):
        # Create a frame with a face-like region
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Simulate face region (oval)
        center_x, center_y = width // 2, height // 2
        face_width, face_height = 200, 250
        
        # Heart rate affects color intensity
        time_factor = i / fps
        hr_factor = np.sin(2 * np.pi * base_hr / 60 * time_factor)  # Heart rate oscillation
        breathing_factor = np.sin(2 * np.pi * breathing_rate * time_factor)  # Breathing
        
        # Combine effects
        color_intensity = 128 + 30 * hr_factor + 10 * breathing_factor
        
        # Draw face region with varying color
        cv2.ellipse(frame, (center_x, center_y), (face_width//2, face_height//2), 
                   0, 0, 360, (int(color_intensity), int(color_intensity//2), int(color_intensity//3)), -1)
        
        # Add some noise to simulate real video
        noise = np.random.normal(0, 5, frame.shape).astype(np.uint8)
        frame = cv2.add(frame, noise)
        
        frames.append(frame)
    
    return frames

def demonstrate_rppg():
    """Demonstrate rPPG functionality"""
    print("="*60)
    print("rPPG (Remote Photoplethysmography) DEMO")
    print("="*60)
    
    try:
        from rppg_processor import rPPGProcessor
        from video_processor import VideoProcessor
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure you're running from the src directory")
        return
    
    # Initialize processors
    rppg_processor = rPPGProcessor(window_size=300, fps=30.0)
    video_processor = VideoProcessor()
    
    # Simulate video data
    print("\n1. Simulating video with heart rate variations...")
    frames = simulate_video_with_heart_rate(duration_seconds=20, fps=30.0)
    print(f"   Generated {len(frames)} frames")
    
    # Process frames
    print("\n2. Processing frames with rPPG...")
    hr_results = []
    hrv_results = []
    
    for i, frame in enumerate(frames):
        # Process with rPPG
        rppg_result = rppg_processor.process_frame(frame)
        
        if rppg_result['heart_rate'] > 0:
            hr_results.append(rppg_result['heart_rate'])
            hrv_results.append(rppg_result['hrv'])
        
        # Show progress
        if i % 100 == 0:
            print(f"   Processed {i}/{len(frames)} frames")
    
    # Analyze results
    print("\n3. rPPG Analysis Results:")
    print("-" * 40)
    
    if hr_results:
        avg_hr = np.mean(hr_results)
        hr_std = np.std(hr_results)
        print(f"   Average Heart Rate: {avg_hr:.1f} ± {hr_std:.1f} BPM")
        print(f"   Heart Rate Range: {min(hr_results):.1f} - {max(hr_results):.1f} BPM")
        
        # Check for depression indicators
        depression_indicators = rppg_processor.depression_indicators
        print(f"   Elevated HR: {depression_indicators['elevated_hr']:.3f}")
        print(f"   Reduced HRV: {depression_indicators['reduced_hrv']:.3f}")
        print(f"   Stress Response: {depression_indicators['stress_response']:.3f}")
        print(f"   Autonomic Dysfunction: {depression_indicators['autonomic_dysfunction']:.3f}")
        
        # Signal quality
        signal_quality = rppg_processor._get_signal_quality()
        print(f"   Signal Quality: {signal_quality:.3f}")
        
        # Risk assessment
        if avg_hr > 80:
            print("   ⚠️  Elevated heart rate detected")
        if depression_indicators['reduced_hrv'] > 0.5:
            print("   ⚠️  Reduced heart rate variability detected")
        if depression_indicators['autonomic_dysfunction'] > 0.5:
            print("   ⚠️  Autonomic dysfunction indicators present")
        
    else:
        print("   No heart rate data extracted")
    
    # Show integration with video processor
    print("\n4. Video Processor Integration:")
    print("-" * 40)
    
    # Test with a sample frame
    sample_frame = frames[0]
    video_result = video_processor.process_frame(sample_frame)
    
    print(f"   Face Detected: {video_result.get('face_detected', False)}")
    if 'physiological_data' in video_result:
        phys_data = video_result['physiological_data']
        print(f"   Heart Rate: {phys_data.get('heart_rate', 0):.1f} BPM")
        print(f"   Signal Quality: {phys_data.get('signal_quality', 0):.3f}")
    
    print("\n" + "="*60)
    print("rPPG DEMO COMPLETE!")
    print("="*60)
    print("\nKey Benefits of rPPG:")
    print("✅ Non-invasive heart rate monitoring")
    print("✅ No external sensors required")
    print("✅ Real-time physiological assessment")
    print("✅ Depression-related physiological patterns")
    print("✅ Integration with facial analysis")

if __name__ == "__main__":
    demonstrate_rppg() 