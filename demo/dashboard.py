"""
Real-time Dashboard modulis

Šis modulis sukuria real-time dashboard valdymo sistemos stebėjimui.
"""

import sys
import os
import time
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import json

# Pridedame src path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from system_model import SystemModel
from neural_controller import ControllerNetwork
from real_time_controller import RealTimeController
from trainer import ModelTrainer
from evaluator import ModelEvaluator


class RealTimeDashboard:
    """
    Real-time Dashboard klasė
    
    Sukuria GUI su:
    - Real-time grafiku
    - Valdymo mygtukais
    - Performance metrics
    - Scenario valdymu
    """
    
    def __init__(self, root):
        """
        Inicializuoja dashboard
        
        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Neural Control System - Real-time Dashboard")
        self.root.geometry("1200x800")
        
        # System components
        self.controller = None
        self.rt_controller = None
        self.trainer = None
        
        # Dashboard state
        self.is_running = False
        self.data_queue = queue.Queue()
        self.update_thread = None
        
        # Data storage
        self.time_data = []
        self.setpoint_data = []
        self.output_data = []
        self.control_data = []
        self.error_data = []
        
        # Max data points to display
        self.max_points = 500
        
        # Current setpoint
        self.current_setpoint = 5.0
        
        self.setup_ui()
        self.setup_plots()
        
        # Start data update timer
        self.update_dashboard()
    
    def setup_ui(self):
        """Sukuria UI komponentus"""
        
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Top control panel
        self.setup_control_panel(main_frame)
        
        # Middle section - plots
        self.setup_plot_area(main_frame)
        
        # Bottom section - metrics and controls
        self.setup_metrics_panel(main_frame)
    
    def setup_control_panel(self, parent):
        """Sukuria viršutinį kontrolės panelį"""
        
        control_frame = ttk.LabelFrame(parent, text="System Control", padding="10")
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Model loading
        model_frame = ttk.Frame(control_frame)
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(model_frame, text="Model:").pack(side=tk.LEFT)
        self.model_path_var = tk.StringVar()
        ttk.Entry(model_frame, textvariable=self.model_path_var, width=50).pack(side=tk.LEFT, padx=(10, 5))
        ttk.Button(model_frame, text="Browse", command=self.browse_model).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(model_frame, text="Load Model", command=self.load_model).pack(side=tk.LEFT)
        
        # Control buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)
        
        self.start_button = ttk.Button(button_frame, text="Start Control", command=self.start_control)
        self.start_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_button = ttk.Button(button_frame, text="Stop Control", command=self.stop_control, state='disabled')
        self.stop_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.clear_button = ttk.Button(button_frame, text="Clear Data", command=self.clear_data)
        self.clear_button.pack(side=tk.LEFT, padx=(0, 20))
        
        # Status
        self.status_var = tk.StringVar(value="Ready - Load model to start")
        status_label = ttk.Label(button_frame, textvariable=self.status_var)
        status_label.pack(side=tk.LEFT)
    
    def setup_plot_area(self, parent):
        """Sukuria grafikų sritį"""
        
        plot_frame = ttk.LabelFrame(parent, text="Real-time Monitoring", padding="10")
        plot_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Create matplotlib figure
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8))
        self.fig.suptitle("Neural Control System Dashboard", fontsize=14)
        
        # Plot 1: Output tracking
        self.ax1.set_title("Output Tracking")
        self.ax1.set_ylabel("System Output")
        self.ax1.grid(True, alpha=0.3)
        
        self.line_setpoint, = self.ax1.plot([], [], 'b--', label='Setpoint', linewidth=2)
        self.line_output, = self.ax1.plot([], [], 'r-', label='Actual Output', linewidth=2)
        self.ax1.legend()
        
        # Plot 2: Control signal and error
        self.ax2.set_title("Control Signal & Tracking Error")
        self.ax2.set_xlabel("Time (s)")
        self.ax2.set_ylabel("Control Signal", color='g')
        self.ax2.grid(True, alpha=0.3)
        
        self.line_control, = self.ax2.plot([], [], 'g-', label='Control Signal', linewidth=2)
        
        # Second y-axis for error
        self.ax2_error = self.ax2.twinx()
        self.ax2_error.set_ylabel("Tracking Error", color='orange')
        self.line_error, = self.ax2_error.plot([], [], 'orange', label='Error', linewidth=1.5)
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        plt.tight_layout()
    
    def setup_metrics_panel(self, parent):
        """Sukuria metrics ir setpoint kontrolės panelį"""
        
        bottom_frame = ttk.Frame(parent)
        bottom_frame.pack(fill=tk.X)
        
        # Setpoint control
        setpoint_frame = ttk.LabelFrame(bottom_frame, text="Setpoint Control", padding="10")
        setpoint_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        ttk.Label(setpoint_frame, text="Target Value:").pack(anchor=tk.W)
        self.setpoint_var = tk.DoubleVar(value=5.0)
        setpoint_scale = ttk.Scale(setpoint_frame, from_=0, to=10, 
                                 variable=self.setpoint_var, orient=tk.HORIZONTAL, length=200)
        setpoint_scale.pack(pady=5)
        
        setpoint_entry = ttk.Entry(setpoint_frame, textvariable=self.setpoint_var, width=10)
        setpoint_entry.pack(pady=5)
        
        ttk.Button(setpoint_frame, text="Apply Setpoint", 
                  command=self.apply_setpoint).pack(pady=5)
        
        # Quick setpoints
        quick_frame = ttk.Frame(setpoint_frame)
        quick_frame.pack(pady=10)
        
        ttk.Label(quick_frame, text="Quick Setpoints:").pack()
        quick_buttons_frame = ttk.Frame(quick_frame)
        quick_buttons_frame.pack()
        
        for value in [3.0, 5.0, 7.0, 9.0]:
            ttk.Button(quick_buttons_frame, text=f"{value}", width=6,
                      command=lambda v=value: self.set_quick_setpoint(v)).pack(side=tk.LEFT, padx=2)
        
        # Performance metrics
        metrics_frame = ttk.LabelFrame(bottom_frame, text="Performance Metrics", padding="10")
        metrics_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Metrics display
        metrics_grid = ttk.Frame(metrics_frame)
        metrics_grid.pack(fill=tk.BOTH, expand=True)
        
        # Current values
        self.current_output_var = tk.StringVar(value="0.000")
        self.current_error_var = tk.StringVar(value="0.000")
        self.current_control_var = tk.StringVar(value="0.000")
        
        # Statistics
        self.mean_error_var = tk.StringVar(value="0.000")
        self.max_error_var = tk.StringVar(value="0.000")
        self.rmse_var = tk.StringVar(value="0.000")
        
        row = 0
        # Current values
        ttk.Label(metrics_grid, text="Current Output:", font=('TkDefaultFont', 9, 'bold')).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(metrics_grid, textvariable=self.current_output_var).grid(row=row, column=1, sticky=tk.W)
        row += 1
        
        ttk.Label(metrics_grid, text="Current Error:", font=('TkDefaultFont', 9, 'bold')).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(metrics_grid, textvariable=self.current_error_var).grid(row=row, column=1, sticky=tk.W)
        row += 1
        
        ttk.Label(metrics_grid, text="Control Signal:", font=('TkDefaultFont', 9, 'bold')).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(metrics_grid, textvariable=self.current_control_var).grid(row=row, column=1, sticky=tk.W)
        row += 1
        
        # Separator
        ttk.Separator(metrics_grid, orient=tk.HORIZONTAL).grid(row=row, column=0, columnspan=2, sticky='ew', pady=10)
        row += 1
        
        # Statistics
        ttk.Label(metrics_grid, text="Mean Error:", font=('TkDefaultFont', 9, 'bold')).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(metrics_grid, textvariable=self.mean_error_var).grid(row=row, column=1, sticky=tk.W)
        row += 1
        
        ttk.Label(metrics_grid, text="Max Error:", font=('TkDefaultFont', 9, 'bold')).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(metrics_grid, textvariable=self.max_error_var).grid(row=row, column=1, sticky=tk.W)
        row += 1
        
        ttk.Label(metrics_grid, text="RMSE:", font=('TkDefaultFont', 9, 'bold')).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
        ttk.Label(metrics_grid, textvariable=self.rmse_var).grid(row=row, column=1, sticky=tk.W)
    
    def browse_model(self):
        """Atidaroma model failo pasirinkimo dialogo"""
        filetypes = [
            ('H5 files', '*.h5'),
            ('All files', '*.*')
        ]
        
        filename = filedialog.askopenfilename(
            title="Select trained model file",
            filetypes=filetypes
        )
        
        if filename:
            self.model_path_var.set(filename)
    
    def load_model(self):
        """Įkelia modelį"""
        model_path = self.model_path_var.get().strip()
        
        if not model_path:
            messagebox.showerror("Error", "Please select a model file")
            return
        
        if not os.path.exists(model_path):
            messagebox.showerror("Error", f"Model file not found: {model_path}")
            return
        
        try:
            # Įkelia controllerį
            self.controller = ControllerNetwork()
            self.controller.load_model(model_path)
            
            # Bando įkelti preprocessing artifacts
            model_dir = os.path.dirname(model_path)
            scaler_X_path = os.path.join(model_dir, 'scaler_X.pkl')
            scaler_y_path = os.path.join(model_dir, 'scaler_y.pkl')
            
            if os.path.exists(scaler_X_path) and os.path.exists(scaler_y_path):
                self.trainer = ModelTrainer()
                self.trainer.load_preprocessing_artifacts(model_dir)
                self.status_var.set("Model loaded with preprocessing - Ready to start")
            else:
                self.status_var.set("Model loaded (no preprocessing) - Ready to start")
            
            messagebox.showinfo("Success", "Model loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            self.status_var.set("Error loading model")
    
    def start_control(self):
        """Pradeda real-time kontrolę"""
        if not self.controller:
            messagebox.showerror("Error", "Please load a model first")
            return
        
        if self.is_running:
            return
        
        try:
            # Sukuria RealTimeController
            self.rt_controller = RealTimeController(
                controller=self.controller,
                control_frequency=10.0  # 10 Hz
            )
            
            # Nustato preprocessing jei yra
            if self.trainer and self.trainer.is_data_scaled:
                self.rt_controller.set_preprocessing_scalers(
                    self.trainer.scaler_X,
                    self.trainer.scaler_y
                )
            
            # Pradeda kontrolę
            self.current_setpoint = self.setpoint_var.get()
            self.rt_controller.start_realtime_control(self.current_setpoint)
            
            self.is_running = True
            
            # UI updates
            self.start_button.config(state='disabled')
            self.stop_button.config(state='normal')
            self.status_var.set("Real-time control ACTIVE")
            
            # Pradeda data update thread
            self.start_data_updates()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start control: {str(e)}")
            self.status_var.set("Error starting control")
    
    def stop_control(self):
        """Sustabdo real-time kontrolę"""
        if not self.is_running:
            return
        
        try:
            if self.rt_controller:
                self.rt_controller.stop_realtime_control()
            
            self.is_running = False
            
            # UI updates
            self.start_button.config(state='normal')
            self.stop_button.config(state='disabled')
            self.status_var.set("Control stopped - Ready to restart")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to stop control: {str(e)}")
    
    def clear_data(self):
        """Išvalo duomenis"""
        self.time_data.clear()
        self.setpoint_data.clear()
        self.output_data.clear()
        self.control_data.clear()
        self.error_data.clear()
        
        # Clear plots
        self.line_setpoint.set_data([], [])
        self.line_output.set_data([], [])
        self.line_control.set_data([], [])
        self.line_error.set_data([], [])
        
        self.canvas.draw()
        
        # Reset metrics
        self.current_output_var.set("0.000")
        self.current_error_var.set("0.000")
        self.current_control_var.set("0.000")
        self.mean_error_var.set("0.000")
        self.max_error_var.set("0.000")
        self.rmse_var.set("0.000")
    
    def apply_setpoint(self):
        """Pritaiko naują setpoint"""
        if not self.is_running:
            messagebox.showwarning("Warning", "Control system is not running")
            return
        
        new_setpoint = self.setpoint_var.get()
        self.current_setpoint = new_setpoint
        
        if self.rt_controller:
            self.rt_controller.update_setpoint(new_setpoint)
        
        self.status_var.set(f"Setpoint updated to {new_setpoint:.2f}")
    
    def set_quick_setpoint(self, value):
        """Nustato quick setpoint"""
        self.setpoint_var.set(value)
        self.apply_setpoint()
    
    def start_data_updates(self):
        """Pradeda duomenų atnaujinimo thread"""
        if self.update_thread and self.update_thread.is_alive():
            return
        
        self.update_thread = threading.Thread(target=self.data_update_worker)
        self.update_thread.daemon = True
        self.update_thread.start()
    
    def data_update_worker(self):
        """Background thread darbas duomenų rinkimui"""
        while self.is_running:
            try:
                if self.rt_controller:
                    # Gauna dabartines reikšmes
                    current_data = self.rt_controller.get_current_status()
                    
                    if current_data:
                        self.data_queue.put(current_data)
                
                time.sleep(0.1)  # 10 Hz update rate
                
            except Exception as e:
                print(f"Data update error: {e}")
                break
    
    def update_dashboard(self):
        """Atnaujina dashboard duomenis ir grafikus"""
        # Process queued data
        while not self.data_queue.empty():
            try:
                data = self.data_queue.get_nowait()
                self.process_new_data(data)
            except queue.Empty:
                break
        
        # Update plots
        if self.time_data:
            self.update_plots()
            self.update_metrics()
        
        # Schedule next update
        self.root.after(100, self.update_dashboard)  # 10 Hz
    
    def process_new_data(self, data):
        """Apdoroja naują duomenų tašką"""
        current_time = time.time()
        
        # Extract data
        output = data.get('current_output', 0.0)
        control = data.get('current_control', 0.0)
        setpoint = data.get('current_setpoint', self.current_setpoint)
        
        error = abs(setpoint - output)
        
        # Add to data arrays
        self.time_data.append(current_time)
        self.setpoint_data.append(setpoint)
        self.output_data.append(output)
        self.control_data.append(control)
        self.error_data.append(error)
        
        # Limit data size
        if len(self.time_data) > self.max_points:
            self.time_data.pop(0)
            self.setpoint_data.pop(0)
            self.output_data.pop(0)
            self.control_data.pop(0)
            self.error_data.pop(0)
    
    def update_plots(self):
        """Atnaujina grafikus"""
        if not self.time_data:
            return
        
        # Normalize time to start from 0
        start_time = self.time_data[0]
        time_normalized = [t - start_time for t in self.time_data]
        
        # Update plot data
        self.line_setpoint.set_data(time_normalized, self.setpoint_data)
        self.line_output.set_data(time_normalized, self.output_data)
        self.line_control.set_data(time_normalized, self.control_data)
        self.line_error.set_data(time_normalized, self.error_data)
        
        # Update plot limits
        if time_normalized:
            # X axis
            self.ax1.set_xlim(max(0, time_normalized[-1] - 30), time_normalized[-1] + 1)
            self.ax2.set_xlim(max(0, time_normalized[-1] - 30), time_normalized[-1] + 1)
            
            # Y axis for tracking
            y_data = self.setpoint_data + self.output_data
            if y_data:
                y_min, y_max = min(y_data), max(y_data)
                y_margin = (y_max - y_min) * 0.1 + 0.5
                self.ax1.set_ylim(y_min - y_margin, y_max + y_margin)
            
            # Y axis for control
            if self.control_data:
                c_min, c_max = min(self.control_data), max(self.control_data)
                c_margin = (c_max - c_min) * 0.1 + 0.5
                self.ax2.set_ylim(c_min - c_margin, c_max + c_margin)
            
            # Y axis for error
            if self.error_data:
                e_max = max(self.error_data)
                self.ax2_error.set_ylim(0, e_max * 1.2 + 0.1)
        
        # Redraw
        self.canvas.draw()
    
    def update_metrics(self):
        """Atnaujina metrics displayų"""
        if not self.output_data:
            return
        
        # Current values
        self.current_output_var.set(f"{self.output_data[-1]:.3f}")
        self.current_error_var.set(f"{self.error_data[-1]:.3f}")
        self.current_control_var.set(f"{self.control_data[-1]:.3f}")
        
        # Statistics (last 50 points or all if less)
        recent_errors = self.error_data[-50:]
        
        mean_error = np.mean(recent_errors)
        max_error = np.max(recent_errors)
        rmse = np.sqrt(np.mean(np.array(recent_errors)**2))
        
        self.mean_error_var.set(f"{mean_error:.3f}")
        self.max_error_var.set(f"{max_error:.3f}")
        self.rmse_var.set(f"{rmse:.3f}")


def main():
    """Main funkcija dashboard paleidimui"""
    root = tk.Tk()
    
    try:
        app = RealTimeDashboard(root)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("Fatal Error", f"Application failed to start: {str(e)}")
        print(f"Fatal error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
