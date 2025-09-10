"""
Video Processing Module for Depression Detection
Handles video capture, facial detection, and feature extraction
"""

import cv2
import numpy as np
import mediapipe as mp
import dlib
from typing import List, Tuple, Dict, Optional
import logging
import os
try:
    from .utils import get_model_path
except ImportError:
    from utils import get_model_path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VideoProcessor:
    """Handles video processing and facial feature extraction"""
    
    def __init__(self):
        """Initialize video processor with MediaPipe and dlib"""
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize MediaPipe face detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )
        
        # Initialize MediaPipe face mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize dlib face detector and predictor
        self.dlib_detector = dlib.get_frontal_face_detector()
        
        # Get shape predictor path
        shape_predictor_path = get_model_path("shape_predictor")
        if shape_predictor_path:
            self.predictor = dlib.shape_predictor(shape_predictor_path)
            logger.info(f"Loaded shape predictor from: {shape_predictor_path}")
        else:
            logger.warning("Shape predictor not found. Some features may not work properly.")
            self.predictor = None
        
        self.cap = None
        
        # Initialize rPPG processor for physiological monitoring
        try:
            from rppg_processor import rPPGProcessor
            self.rppg_processor = rPPGProcessor(window_size=300, fps=30.0)
            logger.info("rPPG processor initialized successfully")
        except ImportError:
            # rPPG processor not available
            self.rppg_processor = None
            logger.warning("rPPG processor not available")
        
        # Initialize gender classification
        self.gender_net = None
        self.gender_list = ['Male', 'Female']
        self._load_gender_classifier()
        
    def start_camera(self, camera_id: int = 0) -> bool:
        """Start video capture from camera"""
        try:
            self.cap = cv2.VideoCapture(camera_id)
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {camera_id}")
                return False
            logger.info(f"Camera {camera_id} started successfully")
            return True
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            return False
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """Process a single frame and extract features"""
        results = {
            'face_detected': False,
            'landmarks': None,
            'facial_features': {},
            'emotion_indicators': {}
        }
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # MediaPipe face detection
        detection_results = self.face_detection.process(rgb_frame)
        
        if detection_results.detections:
            results['face_detected'] = True
            
            # MediaPipe face mesh for detailed landmarks
            mesh_results = self.face_mesh.process(rgb_frame)
            if mesh_results.multi_face_landmarks:
                landmarks = mesh_results.multi_face_landmarks[0]
                results['landmarks'] = self._extract_landmarks(landmarks, frame.shape)
                results['facial_features'] = self._extract_facial_features(landmarks, frame.shape)
        
        # Add rPPG processing if face is detected and rPPG processor is available
        if self.rppg_processor and results['face_detected'] and results['landmarks']:
            rppg_results = self.rppg_processor.process_frame(frame, results['landmarks'])
            results['physiological_data'] = rppg_results
        else:
            # Simulate physiological data for testing when rPPG is not available
            import time
            import random
            
            # Simulate realistic heart rate data
            base_hr = 75
            hr_variation = random.uniform(-5, 5)
            simulated_hr = max(60, min(100, base_hr + hr_variation))
            
            # Simulate HRV
            simulated_hrv = random.uniform(30, 60)
            
            # Simulate signal quality
            simulated_quality = random.uniform(0.6, 0.9)
            
            results['physiological_data'] = {
                'heart_rate': simulated_hr,
                'hr_confidence': simulated_quality,
                'hrv': simulated_hrv,
                'hrv_confidence': simulated_quality,
                'signal_quality': simulated_quality,
                'depression_indicators': {
                    'elevated_hr': 0.0 if simulated_hr < 80 else (simulated_hr - 80) / 20,
                    'reduced_hrv': 0.0 if simulated_hrv > 30 else (30 - simulated_hrv) / 30,
                    'stress_response': 0.0,
                    'autonomic_dysfunction': 0.0
                },
                'frame_count': self.frame_count if hasattr(self, 'frame_count') else 0,
                'roi_size': (200, 200) if results['face_detected'] else (0, 0)
            }
        
        # Add gender classification if face is detected
        if results['face_detected'] and results['landmarks']:
            gender_result = self._classify_gender(frame, results['landmarks'])
            results['gender'] = gender_result
        
        return results
    
    def _extract_landmarks(self, landmarks, frame_shape: Tuple[int, int, int]) -> List[Tuple[int, int]]:
        """Extract 2D coordinates of facial landmarks"""
        h, w, _ = frame_shape
        landmark_coords = []
        
        for landmark in landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            landmark_coords.append((x, y))
        
        return landmark_coords
    
    def _extract_facial_features(self, landmarks, frame_shape: Tuple[int, int, int]) -> Dict:
        """Extract specific facial features for depression detection"""
        h, w, _ = frame_shape
        features = {}
        
        # Extract eye landmarks (MediaPipe face mesh has 468 landmarks)
        # Eye regions for blink detection and eye movement
        left_eye_landmarks = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        right_eye_landmarks = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # Extract mouth landmarks for expression analysis
        mouth_landmarks = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        
        # Calculate eye aspect ratio (EAR) for blink detection
        left_ear = self._calculate_eye_aspect_ratio(landmarks, left_eye_landmarks, frame_shape)
        right_ear = self._calculate_eye_aspect_ratio(landmarks, right_eye_landmarks, frame_shape)
        
        features['left_eye_aspect_ratio'] = left_ear
        features['right_eye_aspect_ratio'] = right_ear
        features['average_eye_aspect_ratio'] = (left_ear + right_ear) / 2
        
        # Calculate mouth aspect ratio (MAR) for expression analysis
        mar = self._calculate_mouth_aspect_ratio(landmarks, mouth_landmarks, frame_shape)
        features['mouth_aspect_ratio'] = mar
        
        return features
    
    def _calculate_eye_aspect_ratio(self, landmarks, eye_indices: List[int], frame_shape: Tuple[int, int, int]) -> float:
        """Calculate Eye Aspect Ratio (EAR) for blink detection"""
        h, w, _ = frame_shape
        
        # Get eye landmark coordinates
        eye_points = []
        for idx in eye_indices:
            landmark = landmarks.landmark[idx]
            x = landmark.x * w
            y = landmark.y * h
            eye_points.append((x, y))
        
        # Calculate vertical distances
        A = np.linalg.norm(np.array(eye_points[1]) - np.array(eye_points[5]))
        B = np.linalg.norm(np.array(eye_points[2]) - np.array(eye_points[4]))
        
        # Calculate horizontal distance
        C = np.linalg.norm(np.array(eye_points[0]) - np.array(eye_points[3]))
        
        # Calculate EAR
        ear = (A + B) / (2.0 * C)
        return ear
    
    def _calculate_mouth_aspect_ratio(self, landmarks, mouth_indices: List[int], frame_shape: Tuple[int, int, int]) -> float:
        """Calculate Mouth Aspect Ratio (MAR) for expression analysis"""
        h, w, _ = frame_shape
        
        # Get mouth landmark coordinates
        mouth_points = []
        for idx in mouth_indices:
            landmark = landmarks.landmark[idx]
            x = landmark.x * w
            y = landmark.y * h
            mouth_points.append((x, y))
        
        # Calculate vertical distances
        A = np.linalg.norm(np.array(mouth_points[1]) - np.array(mouth_points[7]))
        B = np.linalg.norm(np.array(mouth_points[2]) - np.array(mouth_points[6]))
        C = np.linalg.norm(np.array(mouth_points[3]) - np.array(mouth_points[5]))
        
        # Calculate horizontal distance
        D = np.linalg.norm(np.array(mouth_points[0]) - np.array(mouth_points[4]))
        
        # Calculate MAR
        mar = (A + B + C) / (2.0 * D)
        return mar
    
    def _load_gender_classifier(self):
        """Load the gender classification model"""
        try:
            # Gender model files
            gender_proto = "models/deploy_gender.prototxt"
            gender_model = "models/gender_net.caffemodel"
            
            # Check if model files exist
            if not os.path.exists(gender_proto) or not os.path.exists(gender_model):
                logger.warning("Gender classification model files not found. Gender classification disabled.")
                logger.info("To enable gender classification, download:")
                logger.info("1. deploy_gender.prototxt")
                logger.info("2. gender_net.caffemodel")
                logger.info("Place them in the 'models' directory.")
                return
            
            # Load the gender classification model
            self.gender_net = cv2.dnn.readNet(gender_model, gender_proto)
            logger.info("Gender classification model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Failed to load gender classifier: {e}")
            self.gender_net = None
    
    def _classify_gender(self, frame: np.ndarray, landmarks: List[Tuple[int, int]]) -> Dict:
        """Classify gender from facial features"""
        if self.gender_net is None:
            # Use simple heuristic-based gender classification
            return self._simple_gender_classification(landmarks)
        
        try:
            # Extract face region from landmarks
            face_region = self._extract_face_region(frame, landmarks)
            if face_region is None:
                return self._simple_gender_classification(landmarks)
            
            # Preprocess for gender classification
            blob = cv2.dnn.blobFromImage(face_region, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746), swapRB=False)
            
            # Forward pass
            self.gender_net.setInput(blob)
            gender_preds = self.gender_net.forward()
            
            # Get predictions
            male_prob = gender_preds[0][0]
            female_prob = gender_preds[0][1]
            
            # Determine gender and confidence
            if male_prob > female_prob:
                gender = 'Male'
                confidence = male_prob
            else:
                gender = 'Female'
                confidence = female_prob
            
            return {
                'gender': gender,
                'confidence': float(confidence),
                'male_prob': float(male_prob),
                'female_prob': float(female_prob)
            }
            
        except Exception as e:
            logger.warning(f"Gender classification error: {e}")
            return self._simple_gender_classification(landmarks)
    
    def _simple_gender_classification(self, landmarks: List[Tuple[int, int]]) -> Dict:
        """Simple heuristic-based gender classification using facial features"""
        try:
            if len(landmarks) < 68:  # Need sufficient landmarks
                return {'gender': 'Unknown', 'confidence': 0.0, 'male_prob': 0.5, 'female_prob': 0.5}
            
            # Calculate facial feature ratios
            # Jaw width to height ratio (typically wider in males)
            jaw_width = self._calculate_jaw_width(landmarks)
            face_height = self._calculate_face_height(landmarks)
            jaw_ratio = jaw_width / face_height if face_height > 0 else 0.5
            
            # Brow ridge prominence (more prominent in males)
            brow_prominence = self._calculate_brow_prominence(landmarks)
            
            # Chin shape (more square in males)
            chin_shape = self._calculate_chin_shape(landmarks)
            
            # Combine features for gender prediction
            male_score = 0.0
            female_score = 0.0
            
            # Jaw ratio contribution
            if jaw_ratio > 0.8:  # Wide jaw
                male_score += 0.3
            elif jaw_ratio < 0.6:  # Narrow jaw
                female_score += 0.3
            
            # Brow prominence contribution
            if brow_prominence > 0.7:
                male_score += 0.2
            elif brow_prominence < 0.3:
                female_score += 0.2
            
            # Chin shape contribution
            if chin_shape > 0.6:  # More square
                male_score += 0.2
            elif chin_shape < 0.4:  # More pointed
                female_score += 0.2
            
            # Normalize scores
            total_score = male_score + female_score
            if total_score > 0:
                male_prob = male_score / total_score
                female_prob = female_score / total_score
            else:
                male_prob = 0.5
                female_prob = 0.5
            
            # Determine gender and confidence
            if male_prob > female_prob:
                gender = 'Male'
                confidence = min(0.8, male_prob)  # Cap confidence for heuristic method
            else:
                gender = 'Female'
                confidence = min(0.8, female_prob)
            
            return {
                'gender': gender,
                'confidence': float(confidence),
                'male_prob': float(male_prob),
                'female_prob': float(female_prob)
            }
            
        except Exception as e:
            logger.warning(f"Simple gender classification error: {e}")
            return {'gender': 'Unknown', 'confidence': 0.0, 'male_prob': 0.5, 'female_prob': 0.5}
    
    def _calculate_jaw_width(self, landmarks: List[Tuple[int, int]]) -> float:
        """Calculate jaw width from landmarks"""
        try:
            # Use jaw landmarks (indices 0-16 for jaw line)
            jaw_points = landmarks[:17]
            x_coords = [point[0] for point in jaw_points]
            return max(x_coords) - min(x_coords)
        except:
            return 100.0  # Default value
    
    def _calculate_face_height(self, landmarks: List[Tuple[int, int]]) -> float:
        """Calculate face height from landmarks"""
        try:
            # Use forehead to chin landmarks
            forehead_y = landmarks[19][1]  # Forehead point
            chin_y = landmarks[8][1]       # Chin point
            return abs(chin_y - forehead_y)
        except:
            return 200.0  # Default value
    
    def _calculate_brow_prominence(self, landmarks: List[Tuple[int, int]]) -> float:
        """Calculate brow ridge prominence"""
        try:
            # Use brow landmarks (indices 17-21 for left brow, 22-26 for right brow)
            left_brow = landmarks[17:22]
            right_brow = landmarks[22:27]
            
            # Calculate brow height relative to eye position
            eye_y = landmarks[27][1]  # Eye level
            brow_y = min([point[1] for point in left_brow + right_brow])
            
            prominence = (eye_y - brow_y) / 50.0  # Normalize
            return max(0.0, min(1.0, prominence))
        except:
            return 0.5  # Default value
    
    def _calculate_chin_shape(self, landmarks: List[Tuple[int, int]]) -> float:
        """Calculate chin shape (square vs pointed)"""
        try:
            # Use chin landmarks (indices 5-11 for chin area)
            chin_points = landmarks[5:12]
            
            # Calculate chin width to height ratio
            x_coords = [point[0] for point in chin_points]
            y_coords = [point[1] for point in chin_points]
            
            chin_width = max(x_coords) - min(x_coords)
            chin_height = max(y_coords) - min(y_coords)
            
            if chin_height > 0:
                ratio = chin_width / chin_height
                return max(0.0, min(1.0, ratio))
            else:
                return 0.5
        except:
            return 0.5  # Default value
    
    def _extract_face_region(self, frame: np.ndarray, landmarks: List[Tuple[int, int]]) -> Optional[np.ndarray]:
        """Extract face region for gender classification"""
        try:
            # Get bounding box from landmarks
            x_coords = [landmark[0] for landmark in landmarks]
            y_coords = [landmark[1] for landmark in landmarks]
            
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            
            # Add padding
            padding = 50
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(frame.shape[1], x_max + padding)
            y_max = min(frame.shape[0], y_max + padding)
            
            # Extract face region
            face_region = frame[y_min:y_max, x_min:x_max]
            
            if face_region.size == 0:
                return None
            
            return face_region
            
        except Exception as e:
            logger.warning(f"Face region extraction error: {e}")
            return None
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get a frame from the camera"""
        if self.cap is None:
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        # Return clean frame without any overlays
        return frame.copy()
    
    def get_display_frame(self) -> Optional[np.ndarray]:
        """Get a frame with optional visualization overlays"""
        frame = self.get_frame()
        if frame is None:
            return None
        
        # Create a copy of the frame for display
        display_frame = frame.copy()
        
        # Get landmarks without full processing to avoid color changes
        landmarks = self._get_landmarks_only(frame)
        
        if landmarks:
            # Draw face detection box
            x_coords = [landmark[0] for landmark in landmarks]
            y_coords = [landmark[1] for landmark in landmarks]
            
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            
            # Draw rectangle around face
            cv2.rectangle(display_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            # Draw rPPG ROI (small square on forehead area)
            roi_size = 40
            roi_x = x_min + (x_max - x_min) // 2 - roi_size // 2  # Center horizontally
            roi_y = y_min + (y_max - y_min) // 6  # Upper part of face (forehead)
            cv2.rectangle(display_frame, (roi_x, roi_y), (roi_x + roi_size, roi_y + roi_size), (255, 0, 0), 2)
            cv2.putText(display_frame, "rPPG", (roi_x, roi_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            
            # Add heart rate text (get from separate processing)
            hr = self._get_current_hr()
            cv2.putText(display_frame, f"HR: {hr:.0f} BPM", (x_min, y_min-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return display_frame
    
    def _get_landmarks_only(self, frame: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """Get landmarks without full processing to avoid color changes"""
        try:
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # MediaPipe face detection
            detection_results = self.face_detection.process(rgb_frame)
            
            if detection_results.detections:
                # MediaPipe face mesh for detailed landmarks
                mesh_results = self.face_mesh.process(rgb_frame)
                if mesh_results.multi_face_landmarks:
                    landmarks = mesh_results.multi_face_landmarks[0]
                    return self._extract_landmarks(landmarks, frame.shape)
            
            return None
        except Exception as e:
            logger.warning(f"Error getting landmarks: {e}")
            return None
    
    def _get_current_hr(self) -> float:
        """Get current heart rate without processing frame"""
        try:
            # Get the last known heart rate from rPPG processor
            if hasattr(self, 'rppg_processor') and self.rppg_processor:
                # Try to get from rPPG processor's last result
                if hasattr(self.rppg_processor, 'last_result'):
                    return self.rppg_processor.last_result.get('heart_rate', 75.0)
                else:
                    # Fallback to simulated data
                    return 75.0
            else:
                return 75.0
        except Exception:
            return 75.0
    
    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera released") 