"""
Real-time Physiological Data Plotter
Displays live graphs of heart rate, HRV, and other physiological signals
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
import threading
import time
from collections import deque
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class RealTimePlotter:
    """Real-time plotting system for physiological data"""
    
    def __init__(self, window_size: int = 100):
        """
        Initialize real-time plotter
        
        Args:
            window_size: Number of data points to display
        """
        self.window_size = window_size
        
        # Data storage
        self.hr_data = deque(maxlen=window_size)
        self.hrv_data = deque(maxlen=window_size)
        self.signal_quality_data = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        
        # GUI components
        self.root = None
        self.fig = None
        self.ax1 = None  # Heart rate
        self.ax2 = None  # HRV
        self.ax3 = None  # Signal quality
        self.canvas = None
        
        # Threading
        self.is_running = False
        self.plot_thread = None
        
        # Colors
        self.colors = {
            'hr': '#FF6B6B',      # Red for heart rate
            'hrv': '#4ECDC4',     # Teal for HRV
            'quality': '#45B7D1',  # Blue for signal quality
            'background': '#2C3E50',  # Dark background
            'grid': '#34495E'      # Grid color
        }
        
    def start_gui(self):
        """Start the real-time plotting GUI"""
        self.root = tk.Tk()
        self.root.title("Real-time Physiological Monitoring")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2C3E50')
        
        # Create matplotlib figure
        self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(3, 1, figsize=(12, 8))
        self.fig.patch.set_facecolor('#2C3E50')
        
        # Configure subplots
        self._setup_subplots()
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, self.root)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Add control panel
        self._create_control_panel()
        
        # Start plotting thread
        self.is_running = True
        self.plot_thread = threading.Thread(target=self._plot_loop)
        self.plot_thread.daemon = True
        self.plot_thread.start()
        
        # Wait a moment for GUI to initialize
        time.sleep(0.5)
        
        # Start GUI
        self.root.protocol("WM_DELETE_WINDOW", self.stop_gui)
        self.root.mainloop()
    
    def _setup_subplots(self):
        """Setup subplot configurations"""
        # Heart Rate Plot
        self.ax1.set_title('Heart Rate (BPM)', color='white', fontsize=12, fontweight='bold')
        self.ax1.set_ylabel('BPM', color='white')
        self.ax1.set_facecolor('#2C3E50')
        self.ax1.grid(True, color=self.colors['grid'], alpha=0.3)
        self.ax1.tick_params(colors='white')
        
        # HRV Plot
        self.ax2.set_title('Heart Rate Variability (ms)', color='white', fontsize=12, fontweight='bold')
        self.ax2.set_ylabel('ms', color='white')
        self.ax2.set_facecolor('#2C3E50')
        self.ax2.grid(True, color=self.colors['grid'], alpha=0.3)
        self.ax2.tick_params(colors='white')
        
        # Signal Quality Plot
        self.ax3.set_title('Signal Quality', color='white', fontsize=12, fontweight='bold')
        self.ax3.set_ylabel('Quality', color='white')
        self.ax3.set_xlabel('Time (s)', color='white')
        self.ax3.set_facecolor('#2C3E50')
        self.ax3.grid(True, color=self.colors['grid'], alpha=0.3)
        self.ax3.tick_params(colors='white')
        
        # Set y-axis limits
        self.ax1.set_ylim(40, 120)  # Normal HR range
        self.ax2.set_ylim(0, 100)   # HRV range
        self.ax3.set_ylim(0, 1)     # Quality range 0-1
        
        plt.tight_layout()
    
    def _create_control_panel(self):
        """Create control panel with statistics"""
        control_frame = tk.Frame(self.root, bg='#2C3E50')
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Current values
        self.hr_label = tk.Label(control_frame, text="HR: -- BPM", 
                                bg='#2C3E50', fg='white', font=('Arial', 12, 'bold'))
        self.hr_label.pack(side=tk.LEFT, padx=10)
        
        self.hrv_label = tk.Label(control_frame, text="HRV: -- ms", 
                                 bg='#2C3E50', fg='white', font=('Arial', 12, 'bold'))
        self.hrv_label.pack(side=tk.LEFT, padx=10)
        
        self.quality_label = tk.Label(control_frame, text="Quality: --", 
                                     bg='#2C3E50', fg='white', font=('Arial', 12, 'bold'))
        self.quality_label.pack(side=tk.LEFT, padx=10)
        
        # Status indicator
        self.status_label = tk.Label(control_frame, text="●", 
                                    bg='#2C3E50', fg='#27AE60', font=('Arial', 16))
        self.status_label.pack(side=tk.RIGHT, padx=10)
        
        # Clear button
        clear_button = tk.Button(control_frame, text="Clear Data", 
                                command=self.clear_data,
                                bg='#E74C3C', fg='white', font=('Arial', 10))
        clear_button.pack(side=tk.RIGHT, padx=10)
    
    def update_data(self, physiological_data: Dict):
        """Update physiological data for plotting"""
        try:
            # Extract data
            hr = physiological_data.get('heart_rate', 0)
            hrv = physiological_data.get('hrv', 0)
            quality = physiological_data.get('signal_quality', 0)
            timestamp = time.time()
            
            # Add data if valid
            if hr > 0:
                self.hr_data.append(hr)
                self.timestamps.append(timestamp)
            
            if hrv > 0:
                self.hrv_data.append(hrv)
            
            if quality > 0:
                self.signal_quality_data.append(quality)
            
            # Update labels
            self._update_labels(hr, hrv, quality)
            
        except Exception as e:
            logger.error(f"Error updating plot data: {e}")
    
    def _update_labels(self, hr: float, hrv: float, quality: float):
        """Update real-time labels"""
        try:
            if self.root and hasattr(self, 'hr_label') and self.hr_label:
                # Update HR label with color coding
                if hr > 0:
                    if hr > 100:
                        color = '#E74C3C'  # Red for elevated
                    elif hr > 80:
                        color = '#F39C12'  # Orange for slightly elevated
                    else:
                        color = '#27AE60'  # Green for normal
                    
                    self.hr_label.config(text=f"HR: {hr:.0f} BPM", fg=color)
                else:
                    self.hr_label.config(text="HR: -- BPM", fg='white')
                
                # Update HRV label
                if hasattr(self, 'hrv_label') and self.hrv_label:
                    if hrv > 0:
                        if hrv < 30:
                            color = '#E74C3C'  # Red for low HRV
                        elif hrv < 50:
                            color = '#F39C12'  # Orange for moderate HRV
                        else:
                            color = '#27AE60'  # Green for good HRV
                        
                        self.hrv_label.config(text=f"HRV: {hrv:.1f} ms", fg=color)
                    else:
                        self.hrv_label.config(text="HRV: -- ms", fg='white')
                
                # Update quality label
                if hasattr(self, 'quality_label') and self.quality_label:
                    if quality > 0:
                        if quality > 0.7:
                            color = '#27AE60'  # Green for good quality
                        elif quality > 0.4:
                            color = '#F39C12'  # Orange for moderate quality
                        else:
                            color = '#E74C3C'  # Red for poor quality
                        
                        self.quality_label.config(text=f"Quality: {quality:.2f}", fg=color)
                    else:
                        self.quality_label.config(text="Quality: --", fg='white')
                
                # Update status indicator
                if hasattr(self, 'status_label') and self.status_label:
                    if hr > 0 and quality > 0.3:
                        self.status_label.config(fg='#27AE60')  # Green for active
                    else:
                        self.status_label.config(fg='#E74C3C')  # Red for inactive
                    
        except Exception as e:
            logger.error(f"Error updating labels: {e}")
    
    def _plot_loop(self):
        """Main plotting loop"""
        while self.is_running:
            try:
                if len(self.timestamps) > 1:
                    self._update_plots()
                
                time.sleep(0.1)  # Update every 100ms
                
            except Exception as e:
                logger.error(f"Error in plot loop: {e}")
                time.sleep(1)
    
    def _update_plots(self):
        """Update all plots with current data"""
        try:
            if len(self.timestamps) < 2:
                return
            
            # Convert to lists for plotting
            times = list(self.timestamps)
            hr_values = list(self.hr_data)
            hrv_values = list(self.hrv_data)
            quality_values = list(self.signal_quality_data)
            
            # Normalize timestamps to start from 0
            start_time = times[0]
            plot_times = [t - start_time for t in times]
            
            # Clear previous plots
            self.ax1.clear()
            self.ax2.clear()
            self.ax3.clear()
            
            # Setup subplots again
            self._setup_subplots()
            
            # Plot heart rate
            if len(hr_values) > 0:
                times_hr = plot_times[-len(hr_values):]
                self.ax1.plot(times_hr, hr_values, color=self.colors['hr'], 
                             linewidth=2, label='Heart Rate')
                
                # Add threshold lines
                self.ax1.axhline(y=80, color='#F39C12', linestyle='--', alpha=0.7, label='Elevated HR')
                self.ax1.axhline(y=100, color='#E74C3C', linestyle='--', alpha=0.7, label='High HR')
                self.ax1.legend(loc='upper right', facecolor='#2C3E50', edgecolor='none')
            
            # Plot HRV
            if len(hrv_values) > 0:
                times_hrv = plot_times[-len(hrv_values):]
                self.ax2.plot(times_hrv, hrv_values, color=self.colors['hrv'], 
                             linewidth=2, label='HRV')
                
                # Add threshold lines
                self.ax2.axhline(y=30, color='#E74C3C', linestyle='--', alpha=0.7, label='Low HRV')
                self.ax2.axhline(y=50, color='#F39C12', linestyle='--', alpha=0.7, label='Moderate HRV')
                self.ax2.legend(loc='upper right', facecolor='#2C3E50', edgecolor='none')
            
            # Plot signal quality
            if len(quality_values) > 0:
                times_quality = plot_times[-len(quality_values):]
                self.ax3.plot(times_quality, quality_values, color=self.colors['quality'], 
                             linewidth=2, label='Signal Quality')
                
                # Add threshold lines
                self.ax3.axhline(y=0.7, color='#27AE60', linestyle='--', alpha=0.7, label='Good Quality')
                self.ax3.axhline(y=0.4, color='#F39C12', linestyle='--', alpha=0.7, label='Moderate Quality')
                self.ax3.legend(loc='upper right', facecolor='#2C3E50', edgecolor='none')
            
            # Update canvas
            if self.canvas:
                self.canvas.draw()
                
        except Exception as e:
            logger.error(f"Error updating plots: {e}")
    
    def clear_data(self):
        """Clear all data"""
        self.hr_data.clear()
        self.hrv_data.clear()
        self.signal_quality_data.clear()
        self.timestamps.clear()
        logger.info("Data cleared")
    
    def stop_gui(self):
        """Stop the GUI and cleanup"""
        self.is_running = False
        if self.root:
            try:
                # Schedule destruction after a short delay
                self.root.after(100, self.root.destroy)
                # Force quit if still running after delay
                self.root.after(1000, lambda: self.root.quit() if self.root else None)
            except Exception as e:
                logger.warning(f"Error stopping GUI: {e}")
                # Force destruction
                try:
                    self.root.destroy()
                except:
                    pass
        logger.info("Real-time plotter stopped")

def create_realtime_plotter() -> RealTimePlotter:
    """Create and return a real-time plotter instance"""
    return RealTimePlotter(window_size=200) 