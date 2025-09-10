"""
Unit tests for video processor module
"""

import unittest
import numpy as np
import cv2
from unittest.mock import Mock, patch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from video_processor import VideoProcessor

class TestVideoProcessor(unittest.TestCase):
    """Test cases for VideoProcessor class"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.processor = VideoProcessor()
    
    def test_initialization(self):
        """Test VideoProcessor initialization"""
        self.assertIsNotNone(self.processor)
        self.assertIsNotNone(self.processor.face_detection)
        self.assertIsNotNone(self.processor.face_mesh)
        self.assertIsNone(self.processor.cap)
    
    @patch('cv2.VideoCapture')
    def test_start_camera_success(self, mock_cv2):
        """Test successful camera start"""
        # Mock successful camera opening
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cv2.return_value = mock_cap
        
        result = self.processor.start_camera(0)
        
        self.assertTrue(result)
        self.assertEqual(self.processor.cap, mock_cap)
        mock_cv2.assert_called_once_with(0)
    
    @patch('cv2.VideoCapture')
    def test_start_camera_failure(self, mock_cv2):
        """Test camera start failure"""
        # Mock failed camera opening
        mock_cap = Mock()
        mock_cap.isOpened.return_value = False
        mock_cv2.return_value = mock_cap
        
        result = self.processor.start_camera(0)
        
        self.assertFalse(result)
        self.assertIsNone(self.processor.cap)
    
    def test_process_frame_no_face(self):
        """Test frame processing when no face is detected"""
        # Create a dummy frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = self.processor.process_frame(frame)
        
        self.assertIsInstance(result, dict)
        self.assertFalse(result['face_detected'])
        self.assertIsNone(result['landmarks'])
        self.assertEqual(result['facial_features'], {})
    
    def test_extract_landmarks(self):
        """Test landmark extraction"""
        # Mock landmarks
        mock_landmarks = Mock()
        mock_landmarks.landmark = []
        
        # Add some mock landmark points
        for i in range(5):
            landmark = Mock()
            landmark.x = 0.5
            landmark.y = 0.5
            mock_landmarks.landmark.append(landmark)
        
        frame_shape = (480, 640, 3)
        landmarks = self.processor._extract_landmarks(mock_landmarks, frame_shape)
        
        self.assertEqual(len(landmarks), 5)
        for x, y in landmarks:
            self.assertEqual(x, 320)  # 0.5 * 640
            self.assertEqual(y, 240)  # 0.5 * 480
    
    def test_calculate_eye_aspect_ratio(self):
        """Test eye aspect ratio calculation"""
        # Mock landmarks with eye points
        mock_landmarks = Mock()
        mock_landmarks.landmark = []
        
        # Create mock eye landmark points
        eye_indices = [0, 1, 2, 3, 4, 5]
        for i in range(6):
            landmark = Mock()
            if i == 0:  # Top point
                landmark.x = 0.5
                landmark.y = 0.4
            elif i == 3:  # Bottom point
                landmark.x = 0.5
                landmark.y = 0.6
            else:  # Side points
                landmark.x = 0.4 + (i * 0.02)
                landmark.y = 0.5
            mock_landmarks.landmark.append(landmark)
        
        frame_shape = (480, 640, 3)
        ear = self.processor._calculate_eye_aspect_ratio(mock_landmarks, eye_indices, frame_shape)
        
        self.assertIsInstance(ear, float)
        self.assertGreater(ear, 0)
    
    def test_calculate_mouth_aspect_ratio(self):
        """Test mouth aspect ratio calculation"""
        # Mock landmarks with mouth points
        mock_landmarks = Mock()
        mock_landmarks.landmark = []
        
        # Create mock mouth landmark points
        mouth_indices = [0, 1, 2, 3, 4, 5, 6, 7]
        for i in range(8):
            landmark = Mock()
            if i == 0:  # Top point
                landmark.x = 0.5
                landmark.y = 0.4
            elif i == 4:  # Bottom point
                landmark.x = 0.5
                landmark.y = 0.6
            else:  # Side points
                landmark.x = 0.4 + (i * 0.02)
                landmark.y = 0.5
            mock_landmarks.landmark.append(landmark)
        
        frame_shape = (480, 640, 3)
        mar = self.processor._calculate_mouth_aspect_ratio(mock_landmarks, mouth_indices, frame_shape)
        
        self.assertIsInstance(mar, float)
        self.assertGreater(mar, 0)
    
    def test_release(self):
        """Test camera release"""
        # Mock camera
        mock_cap = Mock()
        self.processor.cap = mock_cap
        
        self.processor.release()
        
        mock_cap.release.assert_called_once()
        self.assertIsNone(self.processor.cap)

if __name__ == '__main__':
    unittest.main() 