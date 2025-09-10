"""
PHQ-9 Assessment System
Combines questionnaire with real-time behavioral analysis
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import time
import json
import csv
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging

from video_processor import VideoProcessor
from feature_extractor import FeatureExtractor
from ml_model import DepressionDetectionModel

logger = logging.getLogger(__name__)

class PHQ9Assessment:
    """PHQ-9 Assessment with behavioral analysis"""
    
    def __init__(self):
        self.phq9_questions = [
            "Little interest or pleasure in doing things",
            "Feeling down, depressed, or hopeless",
            "Trouble falling/staying asleep, sleeping too much",
            "Feeling tired or having little energy",
            "Poor appetite or overeating",
            "Feeling bad about yourself (feeling like a failure, letting family down)",
            "Trouble concentrating (reading newspaper, watching TV)",
            "Moving or speaking slowly (others noticed)",
            "Thoughts of being better off dead or self-harm"
        ]
        
        self.response_options = [
            "Not at all",
            "Several days", 
            "More than half the days",
            "Nearly every day"
        ]
        
        self.scores = [0, 1, 2, 3]  # Corresponding scores
        
        # Assessment state
        self.current_question = 0
        self.responses = []
        self.behavioral_data = []
        self.start_time = None
        
        # Video processing
        self.video_processor = VideoProcessor()
        self.feature_extractor = FeatureExtractor()
        self.ml_model = DepressionDetectionModel()
        
        # GUI components
        self.root = None
        self.video_label = None
        self.metrics_frame = None
        self.question_frame = None
        self.progress_bar = None
        
        # Analysis results
        self.phq9_score = 0
        self.severity_level = ""
        self.truthfulness_score = 0.0
        self.behavioral_insights = {}
        
    def start_assessment(self):
        """Start the PHQ-9 assessment"""
        self.root = tk.Tk()
        self.root.title("PHQ-9 Depression Assessment")
        self.root.geometry("1400x900")
        self.root.configure(bg='#2C3E50')
        
        # Create main layout
        self._create_layout()
        
        # Start video processing
        self._start_video_processing()
        
        # Start assessment
        self.start_time = time.time()
        self._show_question()
        
        self.root.mainloop()
    
    def _create_layout(self):
        """Create the main assessment layout"""
        # Main container
        main_frame = tk.Frame(self.root, bg='#2C3E50')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Top section - Video and Metrics
        top_frame = tk.Frame(main_frame, bg='#2C3E50')
        top_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Create left and right panels with proper weights
        left_panel = tk.Frame(top_frame, bg='#2C3E50')
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        right_panel = tk.Frame(top_frame, bg='#2C3E50')
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        
        # Video frame (top-right)
        video_frame = tk.Frame(right_panel, bg='#34495E', relief=tk.RAISED, bd=2)
        video_frame.pack(side=tk.TOP, padx=(10, 0), pady=(0, 10))
        
        video_title = tk.Label(video_frame, text="Live Video Analysis", 
                              bg='#34495E', fg='white', font=('Arial', 12, 'bold'))
        video_title.pack(pady=5)
        
        self.video_label = tk.Label(video_frame, bg='black', width=320, height=240)
        self.video_label.pack(padx=10, pady=10)
        
        # Metrics frame (right side, below video)
        self.metrics_frame = tk.Frame(right_panel, bg='#34495E', relief=tk.RAISED, bd=2)
        self.metrics_frame.pack(side=tk.TOP, padx=(10, 0), fill=tk.X)
        
        metrics_title = tk.Label(self.metrics_frame, text="Real-time Metrics", 
                                bg='#34495E', fg='white', font=('Arial', 12, 'bold'))
        metrics_title.pack(pady=5)
        
        # Create metrics labels
        self._create_metrics_labels()
        
        # Center section - Question (left panel)
        self.question_frame = tk.Frame(left_panel, bg='#34495E', relief=tk.RAISED, bd=2)
        self.question_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Progress bar (left panel)
        progress_frame = tk.Frame(left_panel, bg='#2C3E50')
        progress_frame.pack(fill=tk.X, pady=(0, 10))
        
        progress_label = tk.Label(progress_frame, text="Assessment Progress", 
                                bg='#2C3E50', fg='white', font=('Arial', 10))
        progress_label.pack()
        
        self.progress_bar = ttk.Progressbar(progress_frame, length=600, mode='determinate')
        self.progress_bar.pack(pady=5)
        
        # Bottom section - Navigation (left panel)
        nav_frame = tk.Frame(left_panel, bg='#2C3E50')
        nav_frame.pack(fill=tk.X)
        
        self.prev_button = tk.Button(nav_frame, text="Previous", command=self._previous_question,
                                    bg='#95A5A6', fg='white', font=('Arial', 10))
        self.prev_button.pack(side=tk.LEFT, padx=5)
        
        self.next_button = tk.Button(nav_frame, text="Next", command=self._next_question,
                                    bg='#3498DB', fg='white', font=('Arial', 10))
        self.next_button.pack(side=tk.RIGHT, padx=5)
        
        # Initialize button states
        self._update_navigation_buttons()
    
    def _create_metrics_labels(self):
        """Create labels for real-time metrics"""
        self.metric_labels = {}
        
        # Create a scrollable frame for metrics
        metrics_canvas = tk.Canvas(self.metrics_frame, bg='#34495E', highlightthickness=0, height=300)
        metrics_scrollbar = tk.Scrollbar(self.metrics_frame, orient="vertical", command=metrics_canvas.yview)
        metrics_frame_inner = tk.Frame(metrics_canvas, bg='#34495E')
        
        metrics_frame_inner.bind(
            "<Configure>",
            lambda e: metrics_canvas.configure(scrollregion=metrics_canvas.bbox("all"))
        )
        
        metrics_canvas.create_window((0, 0), window=metrics_frame_inner, anchor="nw")
        metrics_canvas.configure(yscrollcommand=metrics_scrollbar.set)
        
        metrics = [
            ("Face Detected", "No"),
            ("Eye Aspect Ratio", "0.000"),
            ("Mouth Aspect Ratio", "0.000"),
            ("Expressiveness", "0.000"),
            ("Heart Rate", "0 BPM"),
            ("HRV", "0 ms"),
            ("Signal Quality", "0.00"),
            ("Gender", "Unknown"),
            ("Response Time", "0.0s"),
            ("Stress Level", "Low")
        ]
        
        for metric_name, default_value in metrics:
            frame = tk.Frame(metrics_frame_inner, bg='#34495E')
            frame.pack(fill=tk.X, padx=5, pady=2)
            
            label = tk.Label(frame, text=f"{metric_name}:", 
                           bg='#34495E', fg='white', font=('Arial', 9))
            label.pack(side=tk.LEFT)
            
            value_label = tk.Label(frame, text=default_value, 
                                 bg='#34495E', fg='#3498DB', font=('Arial', 9, 'bold'))
            value_label.pack(side=tk.RIGHT)
            
            self.metric_labels[metric_name] = value_label
        
        # Pack the scrollable metrics
        metrics_canvas.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        metrics_scrollbar.pack(side="right", fill="y")
    
    def _start_video_processing(self):
        """Start video processing in background"""
        try:
            if not self.video_processor.start_camera(0):
                messagebox.showerror("Error", "Failed to start camera")
                return
            
            # Start video update thread
            self.video_thread = threading.Thread(target=self._update_video, daemon=True)
            self.video_thread.start()
            
            # Start metrics update thread
            self.metrics_thread = threading.Thread(target=self._update_metrics, daemon=True)
            self.metrics_thread.start()
            
        except Exception as e:
            logger.error(f"Failed to start video processing: {e}")
            messagebox.showerror("Error", f"Video processing error: {e}")
    
    def _update_video(self):
        """Update video feed"""
        while self.root and self.root.winfo_exists():
            try:
                frame = self.video_processor.get_display_frame()  # Use display frame with overlays
                if frame is not None:
                    # Resize frame for display
                    frame = cv2.resize(frame, (320, 240))
                    
                    # Convert BGR to RGB for proper color display
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Convert to PIL format for tkinter
                    frame_pil = tk.PhotoImage(data=cv2.imencode('.ppm', frame_rgb)[1].tobytes())
                    
                    # Update video label
                    self.video_label.configure(image=frame_pil)
                    self.video_label.image = frame_pil
                
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                logger.error(f"Video update error: {e}")
                time.sleep(1)
    
    def _update_metrics(self):
        """Update real-time metrics"""
        while self.root and self.root.winfo_exists():
            try:
                frame = self.video_processor.get_frame()
                if frame is not None:
                    # Process frame
                    frame_data = self.video_processor.process_frame(frame)
                    features = self.feature_extractor.extract_features(frame_data)
                    
                    # Update metrics
                    self._update_metric_display(frame_data, features)
                    
                    # Store behavioral data for current question
                    if hasattr(self, 'question_start_time'):
                        response_time = time.time() - self.question_start_time
                        self._store_behavioral_data(frame_data, features, response_time)
                
                time.sleep(0.5)  # Update every 500ms
                
            except Exception as e:
                logger.error(f"Metrics update error: {e}")
                time.sleep(1)
    
    def _update_metric_display(self, frame_data: Dict, features: Dict):
        """Update metric labels with current values"""
        try:
            # Face detection
            face_detected = "Yes" if frame_data.get('face_detected', False) else "No"
            self.metric_labels["Face Detected"].config(text=face_detected)
            
            # Facial features
            ear = features.get('average_eye_aspect_ratio', 0.0)
            self.metric_labels["Eye Aspect Ratio"].config(text=f"{ear:.3f}")
            
            mar = features.get('mouth_aspect_ratio', 0.0)
            self.metric_labels["Mouth Aspect Ratio"].config(text=f"{mar:.3f}")
            
            expressiveness = features.get('facial_expressiveness', 0.0)
            self.metric_labels["Expressiveness"].config(text=f"{expressiveness:.3f}")
            
            # Physiological data
            if 'physiological_data' in frame_data:
                phys_data = frame_data['physiological_data']
                hr = phys_data.get('heart_rate', 0)
                self.metric_labels["Heart Rate"].config(text=f"{hr:.0f} BPM")
                
                hrv = phys_data.get('hrv', 0)
                self.metric_labels["HRV"].config(text=f"{hrv:.1f} ms")
                
                quality = phys_data.get('signal_quality', 0)
                self.metric_labels["Signal Quality"].config(text=f"{quality:.2f}")
            
            # Gender
            if 'gender' in frame_data:
                gender_data = frame_data['gender']
                gender = gender_data.get('gender', 'Unknown')
                confidence = gender_data.get('confidence', 0.0)
                self.metric_labels["Gender"].config(text=f"{gender} ({confidence:.1%})")
            
            # Response time
            if hasattr(self, 'question_start_time'):
                response_time = time.time() - self.question_start_time
                self.metric_labels["Response Time"].config(text=f"{response_time:.1f}s")
            
            # Stress level (based on HR and HRV)
            stress_level = self._calculate_stress_level(frame_data, features)
            self.metric_labels["Stress Level"].config(text=stress_level)
            
        except Exception as e:
            logger.error(f"Metric display update error: {e}")
    
    def _calculate_stress_level(self, frame_data: Dict, features: Dict) -> str:
        """Calculate stress level based on physiological and behavioral data"""
        try:
            stress_score = 0
            
            # Heart rate stress indicators
            if 'physiological_data' in frame_data:
                phys_data = frame_data['physiological_data']
                hr = phys_data.get('heart_rate', 0)
                hrv = phys_data.get('hrv', 0)
                
                if hr > 100:
                    stress_score += 3
                elif hr > 80:
                    stress_score += 2
                elif hr > 60:
                    stress_score += 1
                
                if hrv < 30:
                    stress_score += 3
                elif hrv < 50:
                    stress_score += 2
                elif hrv < 70:
                    stress_score += 1
            
            # Behavioral stress indicators
            expressiveness = features.get('facial_expressiveness', 0.0)
            if expressiveness < 0.5:
                stress_score += 1
            
            flat_affect = features.get('flat_affect_indicator', 0.0)
            if flat_affect > 0.5:
                stress_score += 2
            
            # Determine stress level
            if stress_score >= 6:
                return "High"
            elif stress_score >= 3:
                return "Medium"
            else:
                return "Low"
                
        except Exception as e:
            logger.error(f"Stress level calculation error: {e}")
            return "Unknown"
    
    def _show_question(self):
        """Display current PHQ-9 question"""
        # Clear previous question
        for widget in self.question_frame.winfo_children():
            widget.destroy()
        
        # Question header
        header_frame = tk.Frame(self.question_frame, bg='#34495E')
        header_frame.pack(fill=tk.X, padx=20, pady=20)
        
        question_num = self.current_question + 1
        header_text = f"Question {question_num} of {len(self.phq9_questions)}"
        header_label = tk.Label(header_frame, text=header_text, 
                              bg='#34495E', fg='#3498DB', font=('Arial', 14, 'bold'))
        header_label.pack()
        
        # Question text
        question_text = self.phq9_questions[self.current_question]
        question_label = tk.Label(self.question_frame, text=question_text, 
                                bg='#34495E', fg='white', font=('Arial', 12),
                                wraplength=600, justify=tk.LEFT)
        question_label.pack(padx=20, pady=20)
        
        # Response options
        self.response_var = tk.StringVar()
        response_frame = tk.Frame(self.question_frame, bg='#34495E')
        response_frame.pack(pady=20)
        
        for i, option in enumerate(self.response_options):
            radio = tk.Radiobutton(response_frame, text=option, 
                                 variable=self.response_var, value=str(i),
                                 bg='#34495E', fg='white', font=('Arial', 11),
                                 selectcolor='#2C3E50', activebackground='#34495E')
            radio.pack(anchor=tk.W, pady=5, padx=20)
        
        # Update progress bar
        progress = ((self.current_question + 1) / len(self.phq9_questions)) * 100
        self.progress_bar['value'] = progress
        
        # Start timing for this question
        self.question_start_time = time.time()
        
        # Update navigation buttons
        self._update_navigation_buttons()
    
    def _update_navigation_buttons(self):
        """Update navigation button states"""
        self.prev_button['state'] = 'normal' if self.current_question > 0 else 'disabled'
        
        if self.current_question == len(self.phq9_questions) - 1:
            self.next_button['text'] = "Finish Assessment"
        else:
            self.next_button['text'] = "Next"
    
    def _previous_question(self):
        """Go to previous question"""
        if self.current_question > 0:
            self.current_question -= 1
            self._show_question()
    
    def _next_question(self):
        """Go to next question or finish assessment"""
        # Store current response
        if hasattr(self, 'response_var'):
            response = self.response_var.get()
            if response:
                self.responses.append(int(response))
            else:
                messagebox.showwarning("Warning", "Please select an answer before continuing.")
                return
        
        # Store behavioral data for this question
        if hasattr(self, 'question_start_time'):
            response_time = time.time() - self.question_start_time
            self._store_behavioral_data({}, {}, response_time)
        
        if self.current_question < len(self.phq9_questions) - 1:
            self.current_question += 1
            self._show_question()
        else:
            self._finish_assessment()
    
    def _store_behavioral_data(self, frame_data: Dict, features: Dict, response_time: float):
        """Store behavioral data for current question"""
        behavioral_data = {
            'question': self.current_question,
            'response_time': response_time,
            'timestamp': time.time(),
            'facial_features': features,
            'physiological_data': frame_data.get('physiological_data', {}),
            'gender_data': frame_data.get('gender', {}),
            'face_detected': frame_data.get('face_detected', False)
        }
        
        self.behavioral_data.append(behavioral_data)
    
    def _finish_assessment(self):
        """Complete the assessment and show results"""
        # Calculate PHQ-9 score
        self.phq9_score = sum(self.responses)
        self.severity_level = self._get_severity_level(self.phq9_score)
        
        # Analyze truthfulness
        self.truthfulness_score = self._analyze_truthfulness()
        
        # Generate behavioral insights
        self.behavioral_insights = self._generate_behavioral_insights()
        
        # Show results
        self._show_results()
    
    def _get_severity_level(self, score: int) -> str:
        """Get depression severity level based on PHQ-9 score"""
        if score <= 4:
            return "Minimal depression"
        elif score <= 9:
            return "Mild depression"
        elif score <= 14:
            return "Moderate depression"
        elif score <= 19:
            return "Moderately severe depression"
        else:
            return "Severe depression"
    
    def _analyze_truthfulness(self) -> Dict:
        """Analyze how truthfully the person answered based on sophisticated behavioral analysis"""
        try:
            truthfulness_analysis = {
                'overall_score': 0.0,
                'response_time_consistency': 0.0,
                'facial_expression_stability': 0.0,
                'physiological_consistency': 0.0,
                'behavioral_patterns': 0.0,
                'stress_response_analysis': 0.0,
                'confidence_indicators': 0.0,
                'detailed_breakdown': {},
                'red_flags': [],
                'recommendations': []
            }
            
            if not self.behavioral_data:
                return truthfulness_analysis
            
            # 1. Response Time Analysis (Enhanced)
            response_times = [data.get('response_time', 0) for data in self.behavioral_data]
            avg_response_time = np.mean(response_times)
            response_time_std = np.std(response_times)
            
            # Analyze response time patterns
            if 2.0 <= avg_response_time <= 8.0 and response_time_std < 3.0:
                truthfulness_analysis['response_time_consistency'] = 1.0
            elif 1.0 <= avg_response_time <= 12.0:
                truthfulness_analysis['response_time_consistency'] = 0.8
            else:
                truthfulness_analysis['response_time_consistency'] = 0.4
                truthfulness_analysis['red_flags'].append("Inconsistent response times detected")
            
            # 2. Facial Expression Stability Analysis
            expressiveness_values = []
            for data in self.behavioral_data:
                facial_features = data.get('facial_features', {})
                expressiveness = facial_features.get('facial_expressiveness', 0.0)
                expressiveness_values.append(expressiveness)
            
            if expressiveness_values:
                expressiveness_std = np.std(expressiveness_values)
                avg_expressiveness = np.mean(expressiveness_values)
                
                # Check for natural expression patterns
                if 0.2 <= avg_expressiveness <= 0.9 and expressiveness_std < 0.3:
                    truthfulness_analysis['facial_expression_stability'] = 1.0
                elif 0.1 <= avg_expressiveness <= 1.0:
                    truthfulness_analysis['facial_expression_stability'] = 0.7
                else:
                    truthfulness_analysis['facial_expression_stability'] = 0.3
                    truthfulness_analysis['red_flags'].append("Unusual facial expression patterns")
            
            # 3. Physiological Consistency Analysis
            hr_values = []
            hrv_values = []
            for data in self.behavioral_data:
                phys_data = data.get('physiological_data', {})
                hr = phys_data.get('heart_rate', 0)
                hrv = phys_data.get('hrv', 0)
                if hr > 0:
                    hr_values.append(hr)
                if hrv > 0:
                    hrv_values.append(hrv)
            
            if hr_values:
                hr_std = np.std(hr_values)
                avg_hr = np.mean(hr_values)
                
                # Check for physiological consistency
                if 60 <= avg_hr <= 100 and hr_std < 15:
                    truthfulness_analysis['physiological_consistency'] = 1.0
                elif 50 <= avg_hr <= 110:
                    truthfulness_analysis['physiological_consistency'] = 0.8
                else:
                    truthfulness_analysis['physiological_consistency'] = 0.5
                    truthfulness_analysis['red_flags'].append("Unusual physiological patterns")
            
            # 4. Behavioral Pattern Analysis
            stress_levels = []
            for data in self.behavioral_data:
                stress_level = self._calculate_stress_level_from_data(data)
                stress_levels.append(stress_level)
            
            high_stress_count = sum(1 for level in stress_levels if level == "High")
            stress_percentage = (high_stress_count / len(stress_levels)) * 100 if stress_levels else 0
            
            if stress_percentage < 30:
                truthfulness_analysis['behavioral_patterns'] = 1.0
            elif stress_percentage < 50:
                truthfulness_analysis['behavioral_patterns'] = 0.8
            else:
                truthfulness_analysis['behavioral_patterns'] = 0.4
                truthfulness_analysis['red_flags'].append("Elevated stress levels during assessment")
            
            # 5. Stress Response Analysis
            if len(self.behavioral_data) >= 3:
                # Analyze stress progression throughout assessment
                early_stress = self._calculate_stress_level_from_data(self.behavioral_data[0])
                mid_stress = self._calculate_stress_level_from_data(self.behavioral_data[len(self.behavioral_data)//2])
                late_stress = self._calculate_stress_level_from_data(self.behavioral_data[-1])
                
                stress_progression = [early_stress, mid_stress, late_stress]
                if stress_progression.count("High") <= 1:
                    truthfulness_analysis['stress_response_analysis'] = 1.0
                else:
                    truthfulness_analysis['stress_response_analysis'] = 0.6
                    truthfulness_analysis['red_flags'].append("Progressive stress increase detected")
            
            # 6. Confidence Indicators
            confidence_score = 0.0
            confidence_factors = 0
            
            # Check for natural response patterns
            if len(response_times) >= 3:
                # Look for natural variation in response times
                response_variation = max(response_times) - min(response_times)
                if 1.0 <= response_variation <= 5.0:
                    confidence_score += 1.0
                    confidence_factors += 1
            
            # Check for consistent physiological signals
            if hr_values and len(hr_values) >= 3:
                hr_variation = max(hr_values) - min(hr_values)
                if 5 <= hr_variation <= 20:
                    confidence_score += 1.0
                    confidence_factors += 1
            
            # Check for natural facial expression variation
            if expressiveness_values and len(expressiveness_values) >= 3:
                expressiveness_variation = max(expressiveness_values) - min(expressiveness_values)
                if 0.1 <= expressiveness_variation <= 0.5:
                    confidence_score += 1.0
                    confidence_factors += 1
            
            if confidence_factors > 0:
                truthfulness_analysis['confidence_indicators'] = confidence_score / confidence_factors
            else:
                truthfulness_analysis['confidence_indicators'] = 0.5
            
            # Calculate overall truthfulness score
            components = [
                truthfulness_analysis['response_time_consistency'],
                truthfulness_analysis['facial_expression_stability'],
                truthfulness_analysis['physiological_consistency'],
                truthfulness_analysis['behavioral_patterns'],
                truthfulness_analysis['stress_response_analysis'],
                truthfulness_analysis['confidence_indicators']
            ]
            
            truthfulness_analysis['overall_score'] = np.mean(components)
            
            # Generate detailed breakdown
            truthfulness_analysis['detailed_breakdown'] = {
                'response_time_analysis': {
                    'average_time': avg_response_time,
                    'consistency': response_time_std,
                    'pattern': 'Natural' if truthfulness_analysis['response_time_consistency'] > 0.7 else 'Suspicious'
                },
                'facial_analysis': {
                    'average_expressiveness': np.mean(expressiveness_values) if expressiveness_values else 0,
                    'stability': np.std(expressiveness_values) if expressiveness_values else 0,
                    'pattern': 'Natural' if truthfulness_analysis['facial_expression_stability'] > 0.7 else 'Unusual'
                },
                'physiological_analysis': {
                    'average_hr': np.mean(hr_values) if hr_values else 0,
                    'hr_stability': np.std(hr_values) if hr_values else 0,
                    'stress_percentage': stress_percentage
                }
            }
            
            # Generate recommendations
            if truthfulness_analysis['overall_score'] < 0.7:
                truthfulness_analysis['recommendations'].append("Consider retaking assessment in a more comfortable environment")
                truthfulness_analysis['recommendations'].append("Ensure privacy and minimize distractions")
            if len(truthfulness_analysis['red_flags']) > 2:
                truthfulness_analysis['recommendations'].append("Multiple behavioral inconsistencies detected - consider professional evaluation")
            
            return truthfulness_analysis
            
        except Exception as e:
            logger.error(f"Enhanced truthfulness analysis error: {e}")
            return {
                'overall_score': 0.8,
                'response_time_consistency': 0.8,
                'facial_expression_stability': 0.8,
                'physiological_consistency': 0.8,
                'behavioral_patterns': 0.8,
                'stress_response_analysis': 0.8,
                'confidence_indicators': 0.8,
                'detailed_breakdown': {},
                'red_flags': [],
                'recommendations': []
            }
    
    def _generate_behavioral_insights(self) -> Dict:
        """Generate insights from behavioral data"""
        insights = {}
        
        try:
            # Average response time
            response_times = [data.get('response_time', 0) for data in self.behavioral_data]
            avg_response_time = sum(response_times) / len(response_times) if response_times else 0
            insights['avg_response_time'] = avg_response_time
            
            # Facial expression patterns
            expressiveness_values = []
            for data in self.behavioral_data:
                facial_features = data.get('facial_features', {})
                expressiveness = facial_features.get('facial_expressiveness', 0.0)
                expressiveness_values.append(expressiveness)
            
            if expressiveness_values:
                insights['avg_expressiveness'] = sum(expressiveness_values) / len(expressiveness_values)
                insights['expressiveness_variance'] = np.var(expressiveness_values)
            
            # Physiological patterns
            hr_values = []
            for data in self.behavioral_data:
                phys_data = data.get('physiological_data', {})
                hr = phys_data.get('heart_rate', 0)
                if hr > 0:
                    hr_values.append(hr)
            
            if hr_values:
                insights['avg_heart_rate'] = sum(hr_values) / len(hr_values)
                insights['hr_variance'] = np.var(hr_values)
            
            # Stress patterns
            stress_levels = []
            for data in self.behavioral_data:
                stress_level = self._calculate_stress_level_from_data(data)
                stress_levels.append(stress_level)
            
            insights['stress_pattern'] = stress_levels
            
        except Exception as e:
            logger.error(f"Behavioral insights generation error: {e}")
        
        return insights
    
    def _calculate_stress_level_from_data(self, data: Dict) -> str:
        """Calculate stress level from behavioral data"""
        try:
            stress_score = 0
            
            # Heart rate analysis
            phys_data = data.get('physiological_data', {})
            hr = phys_data.get('heart_rate', 0)
            if hr > 100:
                stress_score += 3
            elif hr > 80:
                stress_score += 2
            elif hr > 60:
                stress_score += 1
            
            # Facial expression analysis
            facial_features = data.get('facial_features', {})
            expressiveness = facial_features.get('facial_expressiveness', 0.0)
            if expressiveness < 0.5:
                stress_score += 1
            
            # Response time analysis
            response_time = data.get('response_time', 0)
            if response_time > 15:  # Very slow responses
                stress_score += 2
            elif response_time < 1:  # Very fast responses
                stress_score += 1
            
            if stress_score >= 6:
                return "High"
            elif stress_score >= 3:
                return "Medium"
            else:
                return "Low"
                
        except Exception as e:
            logger.error(f"Stress level calculation error: {e}")
            return "Unknown"
    
    def _show_results(self):
        """Display assessment results"""
        # Clear main window
        for widget in self.root.winfo_children():
            widget.destroy()
        
        # Create results layout
        results_frame = tk.Frame(self.root, bg='#2C3E50')
        results_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(results_frame, text="Assessment Results", 
                              bg='#2C3E50', fg='white', font=('Arial', 18, 'bold'))
        title_label.pack(pady=20)
        
        # PHQ-9 Results
        phq9_frame = tk.Frame(results_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        phq9_frame.pack(fill=tk.X, pady=10)
        
        phq9_title = tk.Label(phq9_frame, text="PHQ-9 Assessment", 
                              bg='#34495E', fg='white', font=('Arial', 14, 'bold'))
        phq9_title.pack(pady=10)
        
        score_text = f"Total Score: {self.phq9_score}/27"
        score_label = tk.Label(phq9_frame, text=score_text, 
                              bg='#34495E', fg='#3498DB', font=('Arial', 12, 'bold'))
        score_label.pack()
        
        severity_text = f"Severity Level: {self.severity_level}"
        severity_label = tk.Label(phq9_frame, text=severity_text, 
                                bg='#34495E', fg='white', font=('Arial', 12))
        severity_label.pack(pady=5)
        
        # Truthfulness Analysis
        truthfulness_frame = tk.Frame(results_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        truthfulness_frame.pack(fill=tk.X, pady=10)
        
        truthfulness_title = tk.Label(truthfulness_frame, text="Enhanced Truthfulness Analysis", 
                                    bg='#34495E', fg='white', font=('Arial', 14, 'bold'))
        truthfulness_title.pack(pady=10)
        
        # Overall score
        overall_score = self.truthfulness_score.get('overall_score', 0.8)
        truthfulness_text = f"Overall Truthfulness Score: {overall_score:.1%}"
        truthfulness_label = tk.Label(truthfulness_frame, text=truthfulness_text, 
                                    bg='#34495E', fg='#3498DB', font=('Arial', 12, 'bold'))
        truthfulness_label.pack()
        
        # Detailed breakdown
        breakdown_frame = tk.Frame(truthfulness_frame, bg='#34495E')
        breakdown_frame.pack(fill=tk.X, padx=10, pady=5)
        
        components = [
            ('Response Time Consistency', self.truthfulness_score.get('response_time_consistency', 0.8)),
            ('Facial Expression Stability', self.truthfulness_score.get('facial_expression_stability', 0.8)),
            ('Physiological Consistency', self.truthfulness_score.get('physiological_consistency', 0.8)),
            ('Behavioral Patterns', self.truthfulness_score.get('behavioral_patterns', 0.8)),
            ('Stress Response Analysis', self.truthfulness_score.get('stress_response_analysis', 0.8)),
            ('Confidence Indicators', self.truthfulness_score.get('confidence_indicators', 0.8))
        ]
        
        for component_name, score in components:
            component_frame = tk.Frame(breakdown_frame, bg='#34495E')
            component_frame.pack(fill=tk.X, pady=2)
            
            label = tk.Label(component_frame, text=f"{component_name}:", 
                           bg='#34495E', fg='white', font=('Arial', 10))
            label.pack(side=tk.LEFT)
            
            score_label = tk.Label(component_frame, text=f"{score:.1%}", 
                                 bg='#34495E', fg='#3498DB', font=('Arial', 10, 'bold'))
            score_label.pack(side=tk.RIGHT)
        
        # Red flags
        red_flags = self.truthfulness_score.get('red_flags', [])
        if red_flags:
            red_flags_frame = tk.Frame(truthfulness_frame, bg='#34495E')
            red_flags_frame.pack(fill=tk.X, padx=10, pady=5)
            
            red_flags_title = tk.Label(red_flags_frame, text="Behavioral Red Flags:", 
                                     bg='#34495E', fg='#E74C3C', font=('Arial', 10, 'bold'))
            red_flags_title.pack(anchor=tk.W)
            
            for flag in red_flags:
                flag_label = tk.Label(red_flags_frame, text=f"• {flag}", 
                                    bg='#34495E', fg='#E74C3C', font=('Arial', 9))
                flag_label.pack(anchor=tk.W, padx=10)
        
        # Behavioral Insights
        insights_frame = tk.Frame(results_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        insights_frame.pack(fill=tk.X, pady=10)
        
        insights_title = tk.Label(insights_frame, text="Behavioral Insights", 
                                bg='#34495E', fg='white', font=('Arial', 14, 'bold'))
        insights_title.pack(pady=10)
        
        # Display insights
        insights_text = tk.Text(insights_frame, height=8, bg='#2C3E50', fg='white', 
                              font=('Arial', 10), wrap=tk.WORD)
        insights_text.pack(padx=10, pady=10, fill=tk.X)
        
        insights_content = self._format_insights()
        insights_text.insert(tk.END, insights_content)
        insights_text.config(state=tk.DISABLED)
        
        # Recommendations
        recommendations_frame = tk.Frame(results_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        recommendations_frame.pack(fill=tk.X, pady=10)
        
        recommendations_title = tk.Label(recommendations_frame, text="Recommendations", 
                                      bg='#34495E', fg='white', font=('Arial', 14, 'bold'))
        recommendations_title.pack(pady=10)
        
        recommendations_text = self._generate_recommendations()
        recommendations_label = tk.Label(recommendations_frame, text=recommendations_text, 
                                      bg='#34495E', fg='white', font=('Arial', 11),
                                      wraplength=600, justify=tk.LEFT)
        recommendations_label.pack(padx=10, pady=10)
        
        # Action buttons
        button_frame = tk.Frame(results_frame, bg='#2C3E50')
        button_frame.pack(pady=20)
        
        save_button = tk.Button(button_frame, text="Save Results", 
                              command=self._save_results, bg='#27AE60', fg='white')
        save_button.pack(side=tk.LEFT, padx=5)
        
        export_button = tk.Button(button_frame, text="Export Data", 
                                command=self._export_data, bg='#F39C12', fg='white')
        export_button.pack(side=tk.LEFT, padx=5)
        
        new_assessment_button = tk.Button(button_frame, text="New Assessment", 
                                        command=self._new_assessment, bg='#3498DB', fg='white')
        new_assessment_button.pack(side=tk.LEFT, padx=5)
        
        exit_button = tk.Button(button_frame, text="Exit", 
                              command=self.root.quit, bg='#E74C3C', fg='white')
        exit_button.pack(side=tk.LEFT, padx=5)
    
    def _format_insights(self) -> str:
        """Format behavioral insights for display"""
        insights = self.behavioral_insights
        
        formatted = "Assessment Duration: {:.1f} minutes\n\n".format(
            (time.time() - self.start_time) / 60
        )
        
        if 'avg_response_time' in insights:
            formatted += f"Average Response Time: {insights['avg_response_time']:.1f} seconds\n"
        
        if 'avg_expressiveness' in insights:
            formatted += f"Average Facial Expressiveness: {insights['avg_expressiveness']:.3f}\n"
        
        if 'avg_heart_rate' in insights:
            formatted += f"Average Heart Rate: {insights['avg_heart_rate']:.0f} BPM\n"
        
        if 'stress_pattern' in insights:
            stress_levels = insights['stress_pattern']
            high_stress = sum(1 for level in stress_levels if level == "High")
            stress_percentage = (high_stress / len(stress_levels)) * 100 if stress_levels else 0
            formatted += f"High Stress Periods: {stress_percentage:.1f}%\n"
        
        return formatted
    
    def _generate_recommendations(self) -> str:
        """Generate recommendations based on results"""
        recommendations = []
        
        # PHQ-9 based recommendations
        if self.phq9_score >= 15:
            recommendations.append("• Consider seeking professional mental health support")
            recommendations.append("• This score indicates significant depressive symptoms")
        elif self.phq9_score >= 10:
            recommendations.append("• Monitor your mood and symptoms")
            recommendations.append("• Consider talking to a healthcare provider")
        elif self.phq9_score >= 5:
            recommendations.append("• Practice self-care and stress management")
            recommendations.append("• Consider lifestyle changes to improve mood")
        else:
            recommendations.append("• Continue with current healthy habits")
            recommendations.append("• Regular mood monitoring is recommended")
        
        # Truthfulness based recommendations
        overall_score = self.truthfulness_score.get('overall_score', 0.8)
        if overall_score < 0.7:
            recommendations.append("• Consider retaking the assessment when feeling more comfortable")
            recommendations.append("• Honest responses provide the most accurate results")
        
        # Add specific recommendations based on truthfulness analysis
        red_flags = self.truthfulness_score.get('red_flags', [])
        if red_flags:
            recommendations.append("• Multiple behavioral inconsistencies detected")
            recommendations.append("• Consider professional evaluation for accurate assessment")
        
        # Add component-specific recommendations
        if self.truthfulness_score.get('response_time_consistency', 0.8) < 0.6:
            recommendations.append("• Take more time to consider responses")
        
        if self.truthfulness_score.get('physiological_consistency', 0.8) < 0.6:
            recommendations.append("• Ensure comfortable environment for assessment")
        
        # Behavioral based recommendations
        insights = self.behavioral_insights
        if 'avg_response_time' in insights and insights['avg_response_time'] > 10:
            recommendations.append("• Take your time with responses for more accurate results")
        
        if 'stress_pattern' in insights:
            stress_levels = insights['stress_pattern']
            high_stress = sum(1 for level in stress_levels if level == "High")
            if high_stress > len(stress_levels) * 0.5:
                recommendations.append("• Consider stress management techniques")
                recommendations.append("• Practice relaxation exercises")
        
        return "\n".join(recommendations)
    
    def _save_results(self):
        """Save assessment results to file"""
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"phq9_assessment_{timestamp}.json"
            
            results = {
                'timestamp': timestamp,
                'phq9_score': self.phq9_score,
                'severity_level': self.severity_level,
                'responses': self.responses,
                'truthfulness_score': self.truthfulness_score,
                'behavioral_insights': self.behavioral_insights,
                'assessment_duration': time.time() - self.start_time
            }
            
            with open(filename, 'w') as f:
                json.dump(results, f, indent=2)
            
            messagebox.showinfo("Success", f"Results saved to {filename}")
            
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
            messagebox.showerror("Error", f"Failed to save results: {e}")
    
    def _export_data(self):
        """Export comprehensive data in multiple formats"""
        try:
            # Create export directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            export_dir = f"exports/phq9_assessment_{timestamp}"
            os.makedirs(export_dir, exist_ok=True)
            
            # Export JSON (comprehensive data)
            self._export_json(export_dir, timestamp)
            
            # Export CSV (structured data)
            self._export_csv(export_dir, timestamp)
            
            # Export behavioral data
            self._export_behavioral_data(export_dir, timestamp)
            
            # Export summary report
            self._export_summary_report(export_dir, timestamp)
            
            messagebox.showinfo("Export Complete", 
                              f"Data exported to:\n{export_dir}\n\n"
                              f"Files created:\n"
                              f"• assessment_data.json\n"
                              f"• behavioral_data.csv\n"
                              f"• summary_report.txt\n"
                              f"• detailed_analysis.csv")
            
        except Exception as e:
            logger.error(f"Failed to export data: {e}")
            messagebox.showerror("Error", f"Failed to export data: {e}")
    
    def _export_json(self, export_dir: str, timestamp: str):
        """Export comprehensive JSON data"""
        comprehensive_data = {
            'metadata': {
                'timestamp': timestamp,
                'assessment_duration': time.time() - self.start_time,
                'version': '1.0'
            },
            'phq9_results': {
                'total_score': self.phq9_score,
                'severity_level': self.severity_level,
                'responses': self.responses,
                'questions': self.phq9_questions
            },
            'truthfulness_analysis': self.truthfulness_score,
            'behavioral_insights': self.behavioral_insights,
            'raw_behavioral_data': self.behavioral_data
        }
        
        json_file = os.path.join(export_dir, "assessment_data.json")
        with open(json_file, 'w') as f:
            json.dump(comprehensive_data, f, indent=2)
    
    def _export_csv(self, export_dir: str, timestamp: str):
        """Export structured CSV data"""
        csv_file = os.path.join(export_dir, "detailed_analysis.csv")
        
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'Question_Number', 'Question_Text', 'Response', 'Response_Score',
                'Response_Time', 'Face_Detected', 'Eye_Aspect_Ratio', 'Mouth_Aspect_Ratio',
                'Expressiveness', 'Heart_Rate', 'HRV', 'Signal_Quality', 'Stress_Level',
                'Gender', 'Gender_Confidence'
            ])
            
            # Data rows
            for i, data in enumerate(self.behavioral_data):
                question_num = data.get('question', 0) + 1
                question_text = self.phq9_questions[data.get('question', 0)]
                response = self.responses[data.get('question', 0)] if data.get('question', 0) < len(self.responses) else -1
                
                facial_features = data.get('facial_features', {})
                phys_data = data.get('physiological_data', {})
                gender_data = data.get('gender_data', {})
                
                writer.writerow([
                    question_num,
                    question_text,
                    response,
                    response,
                    f"{data.get('response_time', 0):.2f}",
                    data.get('face_detected', False),
                    f"{facial_features.get('average_eye_aspect_ratio', 0):.3f}",
                    f"{facial_features.get('mouth_aspect_ratio', 0):.3f}",
                    f"{facial_features.get('facial_expressiveness', 0):.3f}",
                    f"{phys_data.get('heart_rate', 0):.0f}",
                    f"{phys_data.get('hrv', 0):.1f}",
                    f"{phys_data.get('signal_quality', 0):.2f}",
                    self._calculate_stress_level_from_data(data),
                    gender_data.get('gender', 'Unknown'),
                    f"{gender_data.get('confidence', 0):.1%}"
                ])
    
    def _export_behavioral_data(self, export_dir: str, timestamp: str):
        """Export behavioral data separately"""
        csv_file = os.path.join(export_dir, "behavioral_data.csv")
        
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'Timestamp', 'Question_Number', 'Response_Time', 'Face_Detected',
                'Eye_Aspect_Ratio', 'Mouth_Aspect_Ratio', 'Expressiveness',
                'Heart_Rate', 'HRV', 'Signal_Quality', 'Stress_Level'
            ])
            
            # Data rows
            for data in self.behavioral_data:
                facial_features = data.get('facial_features', {})
                phys_data = data.get('physiological_data', {})
                
                writer.writerow([
                    datetime.fromtimestamp(data.get('timestamp', 0)).strftime('%Y-%m-%d %H:%M:%S'),
                    data.get('question', 0) + 1,
                    f"{data.get('response_time', 0):.2f}",
                    data.get('face_detected', False),
                    f"{facial_features.get('average_eye_aspect_ratio', 0):.3f}",
                    f"{facial_features.get('mouth_aspect_ratio', 0):.3f}",
                    f"{facial_features.get('facial_expressiveness', 0):.3f}",
                    f"{phys_data.get('heart_rate', 0):.0f}",
                    f"{phys_data.get('hrv', 0):.1f}",
                    f"{phys_data.get('signal_quality', 0):.2f}",
                    self._calculate_stress_level_from_data(data)
                ])
    
    def _export_summary_report(self, export_dir: str, timestamp: str):
        """Export human-readable summary report"""
        report_file = os.path.join(export_dir, "summary_report.txt")
        
        with open(report_file, 'w') as f:
            f.write("PHQ-9 Depression Assessment Summary Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Assessment Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Duration: {(time.time() - self.start_time) / 60:.1f} minutes\n\n")
            
            f.write("PHQ-9 RESULTS:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total Score: {self.phq9_score}/27\n")
            f.write(f"Severity Level: {self.severity_level}\n\n")
            
            f.write("TRUTHFULNESS ANALYSIS:\n")
            f.write("-" * 25 + "\n")
            overall_score = self.truthfulness_score.get('overall_score', 0.8)
            f.write(f"Overall Score: {overall_score:.1%}\n")
            
            components = [
                ('Response Time Consistency', self.truthfulness_score.get('response_time_consistency', 0.8)),
                ('Facial Expression Stability', self.truthfulness_score.get('facial_expression_stability', 0.8)),
                ('Physiological Consistency', self.truthfulness_score.get('physiological_consistency', 0.8)),
                ('Behavioral Patterns', self.truthfulness_score.get('behavioral_patterns', 0.8)),
                ('Stress Response Analysis', self.truthfulness_score.get('stress_response_analysis', 0.8)),
                ('Confidence Indicators', self.truthfulness_score.get('confidence_indicators', 0.8))
            ]
            
            for component_name, score in components:
                f.write(f"{component_name}: {score:.1%}\n")
            
            red_flags = self.truthfulness_score.get('red_flags', [])
            if red_flags:
                f.write("\nBEHAVIORAL RED FLAGS:\n")
                f.write("-" * 25 + "\n")
                for flag in red_flags:
                    f.write(f"• {flag}\n")
            
            f.write("\nBEHAVIORAL INSIGHTS:\n")
            f.write("-" * 20 + "\n")
            insights = self.behavioral_insights
            if 'avg_response_time' in insights:
                f.write(f"Average Response Time: {insights['avg_response_time']:.1f} seconds\n")
            if 'avg_expressiveness' in insights:
                f.write(f"Average Facial Expressiveness: {insights['avg_expressiveness']:.3f}\n")
            if 'avg_heart_rate' in insights:
                f.write(f"Average Heart Rate: {insights['avg_heart_rate']:.0f} BPM\n")
            
            f.write("\nRECOMMENDATIONS:\n")
            f.write("-" * 15 + "\n")
            recommendations = self._generate_recommendations()
            f.write(recommendations)
    
    def _new_assessment(self):
        """Start a new assessment"""
        # Reset state
        self.current_question = 0
        self.responses = []
        self.behavioral_data = []
        self.start_time = None
        
        # Restart assessment
        self.root.destroy()
        self.start_assessment()

def main():
    """Main function to start PHQ-9 assessment"""
    assessment = PHQ9Assessment()
    assessment.start_assessment()

if __name__ == "__main__":
    main() 