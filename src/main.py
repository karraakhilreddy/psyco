"""
Main Application for Depression Detection
Real-time video analysis for depression detection
"""

import cv2
import numpy as np
import time
import logging
import threading
import signal
from typing import Dict, List, Optional
import argparse
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from video_processor import VideoProcessor
from feature_extractor import FeatureExtractor
from ml_model import DepressionDetectionModel
try:
    from utils import setup_models, print_setup_status
except ImportError:
    from .utils import setup_models, print_setup_status

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DepressionDetectionApp:
    """Main application for depression detection"""
    
    def __init__(self, model_path: Optional[str] = None, camera_id: int = 0, auto_setup: bool = True):
        """
        Initialize the depression detection application
        
        Args:
            model_path: Path to pre-trained model (optional)
            camera_id: Camera device ID
            auto_setup: Whether to automatically set up model files
        """
        self.camera_id = camera_id
        
        # Set up model files if requested
        if auto_setup:
            logger.info("Setting up model files...")
            setup_models()
        
        self.video_processor = VideoProcessor()
        self.feature_extractor = FeatureExtractor()
        self.ml_model = DepressionDetectionModel()
        
        # Load pre-trained model if provided
        if model_path and os.path.exists(model_path):
            try:
                self.ml_model.load_model(model_path)
                logger.info(f"Loaded pre-trained model from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load model from {model_path}: {e}")
        
        # Application state
        self.is_running = False
        self.frame_count = 0
        self.prediction_history = []
        self.feature_history = []
        
        # Display settings
        self.display_width = 800
        self.display_height = 600
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.thickness = 2
        
        # Real-time plotter
        self.plotter = None
        self.plotter_thread = None
        
        # Set up signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
    def start(self):
        """Start the depression detection application"""
        try:
            # Start camera
            if not self.video_processor.start_camera(self.camera_id):
                logger.error("Failed to start camera")
                return
            
            self.is_running = True
            logger.info("Depression detection application started")
            
            # Start real-time plotter
            self._start_plotter()
            
            # Main processing loop
            self._main_loop()
            
        except KeyboardInterrupt:
            logger.info("Application interrupted by user")
        except Exception as e:
            logger.error(f"Application error: {e}")
        finally:
            self.stop()
    
    def _main_loop(self):
        """Main processing loop"""
        while self.is_running:
            # Get frame from camera
            frame = self.video_processor.get_frame()
            if frame is None:
                logger.warning("Failed to get frame from camera")
                continue
            
            # Process frame
            frame_data = self.video_processor.process_frame(frame)
            
            # Extract features
            features = self.feature_extractor.extract_features(frame_data)
            self.feature_history.append(features)
            
            # Make prediction if model is trained
            prediction_result = None
            if self.ml_model.is_trained:
                try:
                    prediction_result = self.ml_model.predict(features)
                    self.prediction_history.append(prediction_result)
                except Exception as e:
                    logger.warning(f"Prediction failed: {e}")
            
            # Update real-time plotter with physiological data
            if 'physiological_data' in frame_data:
                self._update_plotter(frame_data['physiological_data'])
            
            # Display results
            display_frame = self._create_display_frame(frame, frame_data, features, prediction_result)
            
            # Show frame
            cv2.imshow('Depression Detection', display_frame)
            
            # Handle key presses with shorter timeout for more responsive shutdown
            key = cv2.waitKey(10) & 0xFF  # 10ms timeout instead of 1ms
            if key == ord('q'):
                logger.info("Quit command received")
                break
            elif key == ord('s'):
                self._save_results()
            elif key == ord('r'):
                self._reset_analysis()
            
            self.frame_count += 1
    
    def _create_display_frame(self, frame: np.ndarray, frame_data: Dict, 
                            features: Dict, prediction_result: Optional[Dict]) -> np.ndarray:
        """Create display frame with analysis results"""
        # Resize frame for display
        display_frame = cv2.resize(frame, (self.display_width, self.display_height))
        
        # Create overlay for information
        overlay = display_frame.copy()
        
        # Draw face detection status with background
        face_detected = frame_data.get('face_detected', False)
        status_color = (0, 255, 0) if face_detected else (0, 0, 255)
        status_text = "Face Detected" if face_detected else "No Face Detected"
        
        # Create background for status
        text_size = cv2.getTextSize(status_text, self.font, self.font_scale, self.thickness)[0]
        bg_width = text_size[0] + 20
        bg_height = text_size[1] + 10
        cv2.rectangle(overlay, (5, 5), (5 + bg_width, 5 + bg_height), 
                     (0, 0, 0, 180), -1)
        cv2.rectangle(overlay, (5, 5), (5 + bg_width, 5 + bg_height), 
                     status_color, 2)
        
        cv2.putText(overlay, status_text, (15, 25), self.font, self.font_scale, status_color, self.thickness)
        
        # Draw facial features if face is detected
        if face_detected:
            self._draw_facial_features(overlay, features)
        
        # Draw prediction results if available
        if prediction_result:
            self._draw_prediction_results(overlay, prediction_result)
        
        # Draw gender information
        if 'gender' in frame_data:
            self._draw_gender_info(overlay, frame_data['gender'])
        
        # Draw physiological information
        if 'physiological_data' in frame_data:
            self._draw_physiological_info(overlay, frame_data['physiological_data'])
        
        # Draw instructions
        self._draw_instructions(overlay)
        
        # Blend overlay with original frame
        alpha = 0.7
        display_frame = cv2.addWeighted(display_frame, 1-alpha, overlay, alpha, 0)
        
        return display_frame
    
    def _draw_facial_features(self, frame: np.ndarray, features: Dict):
        """Draw facial feature information"""
        y_offset = 60
        line_height = 25
        
        # Create background rectangle for facial features
        bg_width = 300
        bg_height = 140
        cv2.rectangle(frame, (5, y_offset - 25), (5 + bg_width, y_offset + bg_height), 
                     (0, 0, 0, 180), -1)
        cv2.rectangle(frame, (5, y_offset - 25), (5 + bg_width, y_offset + bg_height), 
                     (255, 255, 255), 1)
        
        # Eye features
        ear = features.get('average_eye_aspect_ratio', 0.0)
        cv2.putText(frame, f"Eye Aspect Ratio: {ear:.3f}", (10, y_offset), 
                   self.font, 0.5, (255, 255, 255), 1)
        y_offset += line_height
        
        # Mouth features
        mar = features.get('mouth_aspect_ratio', 0.0)
        cv2.putText(frame, f"Mouth Aspect Ratio: {mar:.3f}", (10, y_offset), 
                   self.font, 0.5, (255, 255, 255), 1)
        y_offset += line_height
        
        # Behavioral features
        expressiveness = features.get('facial_expressiveness', 0.0)
        cv2.putText(frame, f"Expressiveness: {expressiveness:.3f}", (10, y_offset), 
                   self.font, 0.5, (255, 255, 255), 1)
        y_offset += line_height
        
        # Depression indicators
        flat_affect = features.get('flat_affect_indicator', 0.0)
        cv2.putText(frame, f"Flat Affect: {flat_affect:.3f}", (10, y_offset), 
                   self.font, 0.5, (255, 255, 255), 1)
        y_offset += line_height
        
        sadness = features.get('sadness_indicator', 0.0)
        cv2.putText(frame, f"Sadness: {sadness:.3f}", (10, y_offset), 
                   self.font, 0.5, (255, 255, 255), 1)
    
    def _draw_prediction_results(self, frame: np.ndarray, prediction_result: Dict):
        """Draw prediction results"""
        y_offset = 430
        line_height = 30
        
        # Create background rectangle for prediction results
        bg_width = 350
        bg_height = 140
        cv2.rectangle(frame, (5, y_offset - 25), (5 + bg_width, y_offset + bg_height), 
                     (0, 0, 0, 180), -1)
        cv2.rectangle(frame, (5, y_offset - 25), (5 + bg_width, y_offset + bg_height), 
                     (255, 255, 255), 1)
        
        # Risk level with color coding
        risk_level = prediction_result.get('risk_level', 'Unknown')
        risk_color = self._get_risk_color(risk_level)
        cv2.putText(frame, f"Risk Level: {risk_level}", (10, y_offset), 
                   self.font, 0.7, risk_color, 2)
        y_offset += line_height
        
        # Probability
        probability = prediction_result.get('probability', 0.0)
        cv2.putText(frame, f"Depression Probability: {probability:.1%}", (10, y_offset), 
                   self.font, 0.6, (255, 255, 255), 1)
        y_offset += line_height
        
        # Risk score
        risk_score = prediction_result.get('depression_risk_score', 0.0)
        cv2.putText(frame, f"Risk Score: {risk_score:.3f}", (10, y_offset), 
                   self.font, 0.6, (255, 255, 255), 1)
        y_offset += line_height
        
        # Confidence
        confidence = prediction_result.get('confidence', 0.0)
        cv2.putText(frame, f"Confidence: {confidence:.1%}", (10, y_offset), 
                   self.font, 0.6, (255, 255, 255), 1)
    
    def _draw_physiological_info(self, frame: np.ndarray, phys_data: Dict):
        """Draw physiological information on frame"""
        y_offset = 290
        line_height = 20
        
        # Create background rectangle for physiological info
        bg_width = 320
        bg_height = 120
        cv2.rectangle(frame, (5, y_offset - 20), (5 + bg_width, y_offset + bg_height), 
                     (0, 0, 0, 180), -1)
        cv2.rectangle(frame, (5, y_offset - 20), (5 + bg_width, y_offset + bg_height), 
                     (255, 255, 255), 1)
        
        # Heart rate
        hr = phys_data.get('heart_rate', 0)
        hr_confidence = phys_data.get('hr_confidence', 0)
        if hr > 0:
            color = (0, 255, 0) if hr_confidence > 0.5 else (0, 165, 255)
            cv2.putText(frame, f"Heart Rate: {hr:.0f} BPM ({hr_confidence:.2f})", 
                       (10, y_offset), self.font, 0.5, color, 1)
            y_offset += line_height
        
        # Heart rate variability
        hrv = phys_data.get('hrv', 0)
        if hrv > 0:
            cv2.putText(frame, f"HRV: {hrv:.1f} ms", (10, y_offset), 
                       self.font, 0.5, (255, 255, 255), 1)
            y_offset += line_height
        
        # Signal quality
        signal_quality = phys_data.get('signal_quality', 0)
        cv2.putText(frame, f"Signal Quality: {signal_quality:.2f}", (10, y_offset), 
                   self.font, 0.5, (255, 255, 255), 1)
        y_offset += line_height
        
        # Depression indicators
        indicators = phys_data.get('depression_indicators', {})
        if indicators:
            y_offset += 10
            cv2.putText(frame, "Physiological Indicators:", (10, y_offset), 
                       self.font, 0.5, (255, 255, 0), 1)
            y_offset += line_height
            
            for indicator, value in indicators.items():
                if value > 0:
                    color = (0, 165, 255) if value > 0.5 else (255, 255, 255)
                    cv2.putText(frame, f"  {indicator}: {value:.2f}", (10, y_offset), 
                               self.font, 0.4, color, 1)
                    y_offset += line_height - 5
    
    def _draw_gender_info(self, frame: np.ndarray, gender_data: Dict):
        """Draw gender information on frame"""
        y_offset = 220
        line_height = 20
        
        # Create background rectangle for gender info
        bg_width = 280
        bg_height = 50
        cv2.rectangle(frame, (5, y_offset - 20), (5 + bg_width, y_offset + bg_height), 
                     (0, 0, 0, 180), -1)
        cv2.rectangle(frame, (5, y_offset - 20), (5 + bg_width, y_offset + bg_height), 
                     (255, 255, 255), 1)
        
        # Gender classification
        gender = gender_data.get('gender', 'Unknown')
        confidence = gender_data.get('confidence', 0.0)
        
        # Color based on confidence
        if confidence > 0.7:
            color = (0, 255, 0)  # Green for high confidence
        elif confidence > 0.5:
            color = (0, 255, 255)  # Yellow for medium confidence
        else:
            color = (0, 165, 255)  # Orange for low confidence
        
        cv2.putText(frame, f"Gender: {gender} ({confidence:.1%})", 
                   (10, y_offset), self.font, 0.6, color, 1)
        y_offset += line_height
        
        # Gender probabilities
        male_prob = gender_data.get('male_prob', 0.5)
        female_prob = gender_data.get('female_prob', 0.5)
        
        cv2.putText(frame, f"Male: {male_prob:.1%} | Female: {female_prob:.1%}", 
                   (10, y_offset), self.font, 0.5, (255, 255, 255), 1)
    
    def _get_risk_color(self, risk_level: str) -> tuple:
        """Get color for risk level display"""
        if risk_level == "Low Risk":
            return (0, 255, 0)  # Green
        elif risk_level == "Moderate Risk":
            return (0, 255, 255)  # Yellow
        elif risk_level == "High Risk":
            return (0, 165, 255)  # Orange
        elif risk_level == "Very High Risk":
            return (0, 0, 255)  # Red
        else:
            return (255, 255, 255)  # White
    
    def _draw_instructions(self, frame: np.ndarray):
        """Draw user instructions"""
        instructions = [
            "Press 'q' to quit",
            "Press 's' to save results",
            "Press 'r' to reset analysis"
        ]
        
        # Create background for instructions
        bg_width = 200
        bg_height = 80
        y_offset = self.display_height - 90
        cv2.rectangle(frame, (5, y_offset - 10), (5 + bg_width, y_offset + bg_height), 
                     (0, 0, 0, 180), -1)
        cv2.rectangle(frame, (5, y_offset - 10), (5 + bg_width, y_offset + bg_height), 
                     (255, 255, 255), 1)
        
        for instruction in instructions:
            cv2.putText(frame, instruction, (10, y_offset), 
                       self.font, 0.4, (200, 200, 200), 1)
            y_offset += 20
    
    def _save_results(self):
        """Save current analysis results"""
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"depression_analysis_{timestamp}.txt"
            
            with open(filename, 'w') as f:
                f.write("Depression Detection Analysis Results\n")
                f.write("=" * 40 + "\n\n")
                
                f.write(f"Analysis Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total Frames Processed: {self.frame_count}\n\n")
                
                if self.prediction_history:
                    f.write("Prediction Summary:\n")
                    f.write("-" * 20 + "\n")
                    
                    recent_predictions = self.prediction_history[-10:]  # Last 10 predictions
                    avg_probability = np.mean([p.get('probability', 0) for p in recent_predictions])
                    avg_risk_score = np.mean([p.get('depression_risk_score', 0) for p in recent_predictions])
                    
                    f.write(f"Average Depression Probability: {avg_probability:.1%}\n")
                    f.write(f"Average Risk Score: {avg_risk_score:.3f}\n")
                    
                    # Most common risk level
                    risk_levels = [p.get('risk_level', 'Unknown') for p in recent_predictions]
                    most_common = max(set(risk_levels), key=risk_levels.count)
                    f.write(f"Most Common Risk Level: {most_common}\n\n")
                
                if self.feature_history:
                    f.write("Feature Analysis:\n")
                    f.write("-" * 20 + "\n")
                    
                    recent_features = self.feature_history[-10:]  # Last 10 feature sets
                    avg_expressiveness = np.mean([f.get('facial_expressiveness', 0) for f in recent_features])
                    avg_flat_affect = np.mean([f.get('flat_affect_indicator', 0) for f in recent_features])
                    avg_sadness = np.mean([f.get('sadness_indicator', 0) for f in recent_features])
                    
                    f.write(f"Average Facial Expressiveness: {avg_expressiveness:.3f}\n")
                    f.write(f"Average Flat Affect Indicator: {avg_flat_affect:.3f}\n")
                    f.write(f"Average Sadness Indicator: {avg_sadness:.3f}\n")
            
            logger.info(f"Results saved to {filename}")
            
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
    
    def _reset_analysis(self):
        """Reset analysis state"""
        self.feature_extractor.reset()
        self.prediction_history.clear()
        self.feature_history.clear()
        self.frame_count = 0
        logger.info("Analysis reset")
    
    def _start_plotter(self):
        """Start the real-time plotter in a separate thread"""
        try:
            from realtime_plotter import create_realtime_plotter
            self.plotter = create_realtime_plotter()
            
            # Start plotter in separate thread
            self.plotter_thread = threading.Thread(target=self.plotter.start_gui)
            self.plotter_thread.daemon = True
            self.plotter_thread.start()
            
            logger.info("Real-time plotter started")
        except Exception as e:
            logger.warning(f"Failed to start real-time plotter: {e}")
    
    def _update_plotter(self, physiological_data: Dict):
        """Update the real-time plotter with new data"""
        if self.plotter:
            try:
                self.plotter.update_data(physiological_data)
            except Exception as e:
                logger.warning(f"Failed to update plotter: {e}")
    
    def stop(self):
        """Stop the application"""
        self.is_running = False
        
        # Stop plotter with timeout
        if self.plotter:
            try:
                self.plotter.stop_gui()
                # Wait for plotter thread to finish with timeout
                if self.plotter_thread and self.plotter_thread.is_alive():
                    self.plotter_thread.join(timeout=2.0)  # Wait max 2 seconds
                    if self.plotter_thread.is_alive():
                        logger.warning("Plotter thread did not terminate gracefully")
            except Exception as e:
                logger.warning(f"Error stopping plotter: {e}")
        
        # Release video processor
        try:
            self.video_processor.release()
        except Exception as e:
            logger.warning(f"Error releasing video processor: {e}")
        
        # Close all OpenCV windows
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)  # Force window close
        except Exception as e:
            logger.warning(f"Error closing windows: {e}")
        
        logger.info("Application stopped")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.stop()
        sys.exit(0)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Depression Detection Application')
    parser.add_argument('--model', type=str, help='Path to pre-trained model')
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID')
    parser.add_argument('--demo', action='store_true', help='Run in demo mode with sample data')
    parser.add_argument('--physiological', action='store_true', help='Enable physiological data input')
    parser.add_argument('--hr-port', type=str, help='Heart rate sensor port')
    parser.add_argument('--bp-port', type=str, help='Blood pressure sensor port')
    
    args = parser.parse_args()
    
    # Create and start application
    app = DepressionDetectionApp(model_path=args.model, camera_id=args.camera)
    
    if args.demo:
        print("Demo mode: Running with sample data")
        # TODO: Implement demo mode with sample video or synthetic data
        pass
    
    app.start()

if __name__ == "__main__":
    main() 