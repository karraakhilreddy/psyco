"""
Welcome Page for PHQ-9 Assessment
Provides instructions and system check before assessment
"""

import tkinter as tk
from tkinter import messagebox, ttk
import cv2
import threading
import time
from typing import Dict, List
import logging

from phq9_assessment import PHQ9Assessment

logger = logging.getLogger(__name__)

class WelcomePage:
    """Welcome page with instructions and system check"""
    
    def __init__(self):
        self.root = None
        self.camera_working = False
        self.system_ready = False
        
    def show_welcome(self):
        """Show the welcome page"""
        self.root = tk.Tk()
        self.root.title("PHQ-9 Depression Assessment - Welcome")
        self.root.geometry("1000x700")
        self.root.configure(bg='#2C3E50')
        
        # Create welcome layout
        self._create_welcome_layout()
        
        # Start system check
        self._start_system_check()
        
        self.root.mainloop()
    
    def _create_welcome_layout(self):
        """Create the welcome page layout"""
        # Create scrollable canvas
        canvas = tk.Canvas(self.root, bg='#2C3E50', highlightthickness=0)
        scrollbar = tk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#2C3E50')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Main container
        main_frame = tk.Frame(scrollable_frame, bg='#2C3E50')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = tk.Label(main_frame, text="PHQ-9 Depression Assessment", 
                              bg='#2C3E50', fg='white', font=('Arial', 24, 'bold'))
        title_label.pack(pady=20)
        
        subtitle_label = tk.Label(main_frame, text="Combined Behavioral & Questionnaire Analysis", 
                                bg='#2C3E50', fg='#3498DB', font=('Arial', 14))
        subtitle_label.pack(pady=10)
        
        # Information frame
        info_frame = tk.Frame(main_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        info_frame.pack(fill=tk.X, pady=20)
        
        info_title = tk.Label(info_frame, text="About This Assessment", 
                             bg='#34495E', fg='white', font=('Arial', 16, 'bold'))
        info_title.pack(pady=15)
        
        info_text = """
This assessment combines the validated PHQ-9 depression screening questionnaire with real-time behavioral analysis.

What to expect:
• 9 questions about your mood and symptoms
• Real-time video analysis of facial expressions
• Physiological monitoring (heart rate, stress levels)
• Truthfulness analysis based on behavioral patterns
• Comprehensive results with recommendations

Duration: Approximately 5-10 minutes
Privacy: All data is processed locally and can be saved to your device
        """
        
        info_label = tk.Label(info_frame, text=info_text, 
                            bg='#34495E', fg='white', font=('Arial', 11),
                            justify=tk.LEFT, wraplength=800)
        info_label.pack(padx=20, pady=15)
        
        # System requirements frame
        requirements_frame = tk.Frame(main_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        requirements_frame.pack(fill=tk.X, pady=20)
        
        requirements_title = tk.Label(requirements_frame, text="System Requirements", 
                                   bg='#34495E', fg='white', font=('Arial', 16, 'bold'))
        requirements_title.pack(pady=15)
        
        requirements_text = """
✓ Working webcam for facial analysis
✓ Good lighting for accurate video processing
✓ Quiet environment for focused assessment
✓ Stable internet connection (for initial setup)
✓ 5-10 minutes of uninterrupted time
        """
        
        requirements_label = tk.Label(requirements_frame, text=requirements_text, 
                                   bg='#34495E', fg='white', font=('Arial', 11),
                                   justify=tk.LEFT, wraplength=800)
        requirements_label.pack(padx=20, pady=15)
        
        # System check frame
        self.check_frame = tk.Frame(main_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        self.check_frame.pack(fill=tk.X, pady=20)
        
        check_title = tk.Label(self.check_frame, text="System Check", 
                             bg='#34495E', fg='white', font=('Arial', 16, 'bold'))
        check_title.pack(pady=15)
        
        # Progress bar for system check
        self.progress_bar = ttk.Progressbar(self.check_frame, length=400, mode='indeterminate')
        self.progress_bar.pack(pady=10)
        
        self.status_label = tk.Label(self.check_frame, text="Checking system requirements...", 
                                   bg='#34495E', fg='#F39C12', font=('Arial', 11))
        self.status_label.pack(pady=5)
        
        # Camera test frame
        self.camera_frame = tk.Frame(main_frame, bg='#34495E', relief=tk.RAISED, bd=2)
        self.camera_frame.pack(fill=tk.X, pady=20)
        
        camera_title = tk.Label(self.camera_frame, text="Camera Test", 
                              bg='#34495E', fg='white', font=('Arial', 16, 'bold'))
        camera_title.pack(pady=15)
        
        self.camera_label = tk.Label(self.camera_frame, bg='black', width=320, height=240)
        self.camera_label.pack(pady=10)
        
        self.camera_status = tk.Label(self.camera_frame, text="Testing camera...", 
                                    bg='#34495E', fg='#F39C12', font=('Arial', 11))
        self.camera_status.pack(pady=5)
        
        # Action buttons
        button_frame = tk.Frame(main_frame, bg='#2C3E50')
        button_frame.pack(pady=20)
        
        # Button status label
        self.button_status = tk.Label(button_frame, text="⏳ System check in progress...", 
                                    bg='#2C3E50', fg='#F39C12', font=('Arial', 10))
        self.button_status.pack(pady=(0, 10))
        
        self.start_button = tk.Button(button_frame, text="Start Assessment", 
                                     command=self._start_assessment, 
                                     bg='#95A5A6', fg='white', font=('Arial', 12, 'bold'),
                                     state='disabled', width=15, height=2)
        self.start_button.pack(side=tk.LEFT, padx=10)
        
        retry_button = tk.Button(button_frame, text="Retry System Check", 
                                command=self._retry_system_check, 
                                bg='#3498DB', fg='white', font=('Arial', 12))
        retry_button.pack(side=tk.LEFT, padx=10)
        
        exit_button = tk.Button(button_frame, text="Exit", 
                              command=self.root.quit, 
                              bg='#E74C3C', fg='white', font=('Arial', 12))
        exit_button.pack(side=tk.LEFT, padx=10)
        
        # Pack canvas and scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
    
    def _start_system_check(self):
        """Start system check in background"""
        self.progress_bar.start()
        
        # Start system check thread
        check_thread = threading.Thread(target=self._perform_system_check, daemon=True)
        check_thread.start()
    
    def _perform_system_check(self):
        """Perform comprehensive system check"""
        try:
            # Check 1: OpenCV availability
            self._update_status("Checking OpenCV...")
            time.sleep(1)
            
            try:
                import cv2
                self._update_status("✓ OpenCV available")
            except ImportError:
                self._update_status("✗ OpenCV not available", error=True)
                return
            
            # Check 2: Camera availability
            self._update_status("Checking camera...")
            time.sleep(1)
            
            try:
                cap = cv2.VideoCapture(0)
                if cap.isOpened():
                    self._update_status("✓ Camera available")
                    cap.release()
                else:
                    self._update_status("✗ Camera not available", error=True)
                    return
            except Exception as e:
                self._update_status(f"✗ Camera error: {e}", error=True)
                return
            
            # Check 3: Test camera feed
            self._update_status("Testing camera feed...")
            time.sleep(1)
            
            self.camera_working = self._test_camera_feed()
            
            if self.camera_working:
                self._update_status("✓ Camera feed working")
            else:
                self._update_status("✗ Camera feed not working", error=True)
                return
            
            # Check 4: Model files
            self._update_status("Checking model files...")
            time.sleep(1)
            
            try:
                import os
                model_path = "models/shape_predictor_68_face_landmarks.dat"
                if os.path.exists(model_path):
                    self._update_status("✓ Model files available")
                else:
                    self._update_status("⚠ Model files missing (will download)")
            except Exception as e:
                self._update_status(f"⚠ Model check error: {e}")
            
            # System is ready
            self._update_status("✓ System ready for assessment")
            self.system_ready = True
            
            # Enable start button
            self.root.after(0, self._enable_start_button)
            
        except Exception as e:
            self._update_status(f"✗ System check failed: {e}", error=True)
    
    def _update_status(self, message: str, error: bool = False):
        """Update status label"""
        def update():
            self.status_label.config(text=message)
            if error:
                self.status_label.config(fg='#E74C3C')
            else:
                self.status_label.config(fg='#27AE60')
        
        self.root.after(0, update)
    
    def _test_camera_feed(self) -> bool:
        """Test camera feed and display preview"""
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                return False
            
            # Get a few frames to test
            for _ in range(30):  # Test for 1 second at 30fps
                ret, frame = cap.read()
                if ret:
                    # Resize for display
                    frame = cv2.resize(frame, (320, 240))
                    
                    # Convert to PIL format for tkinter
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Update camera preview
                    def update_preview():
                        try:
                            frame_pil = tk.PhotoImage(data=cv2.imencode('.ppm', frame_rgb)[1].tobytes())
                            self.camera_label.configure(image=frame_pil)
                            self.camera_label.image = frame_pil
                        except:
                            pass
                    
                    self.root.after(0, update_preview)
                    
                    time.sleep(0.033)  # ~30 FPS
                else:
                    break
            
            cap.release()
            return True
            
        except Exception as e:
            logger.error(f"Camera test error: {e}")
            return False
    
    def _enable_start_button(self):
        """Enable the start assessment button"""
        self.start_button.config(state='normal', bg='#27AE60')
        self.button_status.config(text="✅ System ready! Click 'Start Assessment' to begin", fg='#27AE60')
        self.progress_bar.stop()
    
    def _retry_system_check(self):
        """Retry system check"""
        self.system_ready = False
        self.camera_working = False
        self.start_button.config(state='disabled', bg='#95A5A6')
        self.button_status.config(text="⏳ Retrying system check...", fg='#F39C12')
        self.progress_bar.start()
        self._update_status("Retrying system check...")
        
        # Restart system check
        check_thread = threading.Thread(target=self._perform_system_check, daemon=True)
        check_thread.start()
    
    def _start_assessment(self):
        """Start the PHQ-9 assessment"""
        if not self.system_ready:
            messagebox.showwarning("System Not Ready", 
                                 "Please wait for system check to complete.")
            return
        
        # Confirm start
        response = messagebox.askyesno("Start Assessment", 
                                     "Are you ready to begin the PHQ-9 assessment?\n\n"
                                     "This will take approximately 5-10 minutes.\n"
                                     "Please ensure you have a quiet, well-lit environment.")
        
        if response:
            # Close welcome page
            self.root.destroy()
            
            # Start assessment
            assessment = PHQ9Assessment()
            assessment.start_assessment()

def main():
    """Main function to start welcome page"""
    welcome = WelcomePage()
    welcome.show_welcome()

if __name__ == "__main__":
    main() 