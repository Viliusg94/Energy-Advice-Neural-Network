"""
Interactive Neural Network Control System Demonstration

This module implements an interactive demonstration with GUI for the neural
network control system. It provides real-time visualization and control
capabilities for testing and demonstrating the neural controller performance.

Features:
- Real-time control system simulation
- Interactive parameter adjustment  
- Multiple predefined scenarios
- Data export and visualization
- Model training interface
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import threading
import time
import sys
import os

# Add src path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from system_model import SystemModel
from neural_controller import ControllerNetwork
from real_time_controller import RealTimeController
from trainer import ModelTrainer
from data_generator import DataGenerator
import logging

logger = logging.getLogger(__name__)


class ControlSystemGUI:
    """
    Main GUI class for control system demonstration
    """
    
    def __init__(self, root):
        """
        Initialize the GUI
        
        Args:
            root: Tkinter root window
        """
        self.root = root
        self.root.title("Neural Control System Demo")
        self.root.geometry("1200x800")
        
        # Data structures
        self.controller = None
        self.rt_controller = None
        self.trainer = None
        self.is_running = False
        self.data_history = {
            'time': [],
            'setpoint': [],
            'output': [],
            'control': [],
            'error': []
        }
        
        # GUI components
        self.setup_gui()
        self.setup_plotting()
        
        # Auto-update timer
        self.update_interval = 100  # ms
        self.schedule_update()
        
        logger.info("GUI initialized")
    
    def setup_gui(self):
        """Create GUI elements"""
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Left panel - controls
        control_frame = ttk.LabelFrame(main_frame, text="Control Panel", padding=10)
        control_frame.pack(side='left', fill='y', padx=(0, 10))
        
        # Model loading
        model_frame = ttk.LabelFrame(control_frame, text="Model", padding=5)
        model_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Button(model_frame, text="Load Model", command=self.load_model).pack(fill='x', pady=2)
        ttk.Button(model_frame, text="Train New Model", command=self.train_new_model).pack(fill='x', pady=2)
        
        self.model_status_label = ttk.Label(model_frame, text="No model loaded", foreground="red")
        self.model_status_label.pack(pady=2)
        
        # Setpoint controls
        setpoint_frame = ttk.LabelFrame(control_frame, text="Setpoint Control", padding=5)
        setpoint_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Label(setpoint_frame, text="Target Y:").pack()
        self.setpoint_var = tk.DoubleVar(value=5.0)
        self.setpoint_scale = ttk.Scale(setpoint_frame, from_=0, to=10, 
                                       variable=self.setpoint_var, orient='horizontal')
        self.setpoint_scale.pack(fill='x', pady=2)
        self.setpoint_label = ttk.Label(setpoint_frame, text="5.0")
        self.setpoint_label.pack()
        
        ttk.Button(setpoint_frame, text="Set Setpoint", command=self.set_setpoint).pack(fill='x', pady=5)
        
        # System controls
        system_frame = ttk.LabelFrame(control_frame, text="System Control", padding=5)
        system_frame.pack(fill='x', pady=(0, 10))
        
        self.start_button = ttk.Button(system_frame, text="Start", command=self.start_system)
        self.start_button.pack(fill='x', pady=2)
        
        self.pause_button = ttk.Button(system_frame, text="Pause", command=self.pause_system, state='disabled')
        self.pause_button.pack(fill='x', pady=2)
        
        self.stop_button = ttk.Button(system_frame, text="Stop", command=self.stop_system, state='disabled')
        self.stop_button.pack(fill='x', pady=2)
        
        self.reset_button = ttk.Button(system_frame, text="Reset Data", command=self.reset_data)
        self.reset_button.pack(fill='x', pady=2)
        
        # Scenario controls
        scenario_frame = ttk.LabelFrame(control_frame, text="Predefined Scenarios", padding=5)
        scenario_frame.pack(fill='x', pady=(0, 10))
        
        self.scenario_var = tk.StringVar(value="Step Change")
        scenario_combo = ttk.Combobox(scenario_frame, textvariable=self.scenario_var, 
                                     values=["Step Change", "Sine Wave", "Multi-Step", "Ramp"], 
                                     state="readonly")
        scenario_combo.pack(fill='x', pady=2)
        
        ttk.Button(scenario_frame, text="Run Scenario", command=self.run_scenario).pack(fill='x', pady=5)
        
        # Status
        status_frame = ttk.LabelFrame(control_frame, text="Status", padding=5)
        status_frame.pack(fill='x', pady=(0, 10))
        
        self.status_text = tk.Text(status_frame, height=8, width=30)
        self.status_text.pack(fill='both', expand=True)
        
        # Export controls
        export_frame = ttk.LabelFrame(control_frame, text="Export", padding=5)
        export_frame.pack(fill='x')
        
        ttk.Button(export_frame, text="Export Data", command=self.export_data).pack(fill='x', pady=2)
        ttk.Button(export_frame, text="Save Plot", command=self.save_plot).pack(fill='x', pady=2)
        
        # Right panel - plots
        self.plot_frame = ttk.Frame(main_frame)
        self.plot_frame.pack(side='right', fill='both', expand=True)
    
    def setup_plotting(self):
        """Create matplotlib plots"""
        # Create figure
        self.fig, self.axes = plt.subplots(2, 2, figsize=(10, 8))
        self.fig.suptitle('Neural Control System Real-time Monitoring')
        
        # Subplots
        self.ax_tracking = self.axes[0, 0]
        self.ax_control = self.axes[0, 1]
        self.ax_error = self.axes[1, 0]
        self.ax_trajectory = self.axes[1, 1]
        
        # Setup axes
        self.ax_tracking.set_title('Output Tracking')
        self.ax_tracking.set_xlabel('Time')
        self.ax_tracking.set_ylabel('y(t)')
        self.ax_tracking.grid(True, alpha=0.3)
        
        self.ax_control.set_title('Control Signal')
        self.ax_control.set_xlabel('Time')
        self.ax_control.set_ylabel('x(t)')
        self.ax_control.grid(True, alpha=0.3)
        
        self.ax_error.set_title('Tracking Error')
        self.ax_error.set_xlabel('Time')
        self.ax_error.set_ylabel('|Error|')
        self.ax_error.grid(True, alpha=0.3)
        
        self.ax_trajectory.set_title('Y vs Time (Full History)')
        self.ax_trajectory.set_xlabel('Time')
        self.ax_trajectory.set_ylabel('y(t)')
        self.ax_trajectory.grid(True, alpha=0.3)
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        plt.tight_layout()
    
    def load_model(self):
        """Load trained model"""
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("HDF5 files", "*.h5"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.controller = ControllerNetwork()
                self.controller.load_model(file_path)
                
                # Create real-time controller
                self.rt_controller = RealTimeController(
                    controller=self.controller,
                    control_frequency=10.0
                )
                
                # Register callback
                self.rt_controller.register_callback('control_step', self.update_data_callback)
                
                self.model_status_label.config(text="Model loaded", foreground="green")
                self.update_status("Model loaded successfully")
                
                logger.info(f"Model loaded: {file_path}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
                logger.error(f"Model loading error: {e}")
    
    def train_new_model(self):
        """Train new model"""
        self.open_training_dialog()
    
    def open_training_dialog(self):
        """Open training configuration dialog"""
        dialog = TrainingDialog(self.root, self.on_training_complete)
    
    def on_training_complete(self, controller, trainer):
        """Callback when training completed"""
        self.controller = controller
        self.trainer = trainer
        
        # Create real-time controller
        self.rt_controller = RealTimeController(
            controller=self.controller,
            control_frequency=10.0
        )
        
        # Set scalers if available
        if trainer and trainer.is_data_scaled:
            self.rt_controller.set_preprocessing_scalers(trainer.scaler_X, trainer.scaler_y)
        
        self.rt_controller.register_callback('control_step', self.update_data_callback)
        
        self.model_status_label.config(text="Model trained", foreground="green")
        self.update_status("Model training completed successfully")
    
    def set_setpoint(self):
        """Set new setpoint"""
        if self.rt_controller:
            new_setpoint = self.setpoint_var.get()
            self.rt_controller.set_setpoint(new_setpoint)
            self.setpoint_label.config(text=f"{new_setpoint:.1f}")
            self.update_status(f"Setpoint set to {new_setpoint:.1f}")
        else:
            messagebox.showwarning("Warning", "No model loaded")
    
    def start_system(self):
        """Start system"""
        if not self.rt_controller:
            messagebox.showwarning("Warning", "No model loaded")
            return
        
        try:
            self.rt_controller.start()
            self.is_running = True
            
            # Update button states
            self.start_button.config(state='disabled')
            self.pause_button.config(state='normal')
            self.stop_button.config(state='normal')
            
            self.update_status("System started")
            logger.info("System started")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start system: {str(e)}")
            logger.error(f"System start error: {e}")
    
    def pause_system(self):
        """Pause system"""
        if self.rt_controller and self.rt_controller.is_running:
            if self.rt_controller.is_paused:
                self.rt_controller.resume()
                self.pause_button.config(text="Pause")
                self.update_status("System resumed")
            else:
                self.rt_controller.pause()
                self.pause_button.config(text="Resume")
                self.update_status("System paused")
    
    def stop_system(self):
        """Stop system"""
        if self.rt_controller:
            self.rt_controller.stop()
            self.is_running = False
            
            # Update button states
            self.start_button.config(state='normal')
            self.pause_button.config(state='disabled', text="Pause")
            self.stop_button.config(state='disabled')
            
            self.update_status("System stopped")
            logger.info("System stopped")
    
    def run_scenario(self):
        """Run selected scenario"""
        if not self.rt_controller:
            messagebox.showwarning("Warning", "No model loaded")
            return
        
        scenario_name = self.scenario_var.get()
        
        # Define scenarios
        scenarios = {
            "Step Change": [5.0] * 50 + [7.0] * 50 + [6.0] * 50,
            "Sine Wave": [5.0 + 2.0 * np.sin(0.1 * i) for i in range(150)],
            "Multi-Step": [4.0] * 30 + [6.0] * 30 + [8.0] * 30 + [5.0] * 30,
            "Ramp": list(np.linspace(3.0, 8.0, 120))
        }
        
        setpoints = scenarios.get(scenario_name, [5.0] * 100)
        
        # Start scenario thread
        scenario_thread = threading.Thread(target=self.run_scenario_thread, args=(setpoints,))
        scenario_thread.daemon = True
        scenario_thread.start()
        
        self.update_status(f"Running scenario: {scenario_name}")
    
    def run_scenario_thread(self, setpoints):
        """Scenario thread function"""
        try:
            if not self.rt_controller.is_running:
                self.rt_controller.start()
                self.is_running = True
                
                # Update UI thread-safe
                self.root.after(0, lambda: self.start_button.config(state='disabled'))
                self.root.after(0, lambda: self.pause_button.config(state='normal'))
                self.root.after(0, lambda: self.stop_button.config(state='normal'))
            
            for setpoint in setpoints:
                if not self.rt_controller.is_running:
                    break
                    
                self.rt_controller.set_setpoint(setpoint)
                time.sleep(0.2)  # 200ms per step
            
            self.root.after(0, lambda: self.update_status("Scenario completed"))
            
        except Exception as e:
            logger.error(f"Scenario error: {e}")
            self.root.after(0, lambda: self.update_status(f"Scenario error: {str(e)}"))
    
    def update_data_callback(self, data):
        """Callback for real-time data"""
        # Thread-safe data update
        self.data_history['time'].append(data['timestamp'])
        self.data_history['setpoint'].append(data['setpoint'])
        self.data_history['output'].append(data['output'])
        self.data_history['control'].append(data['control'])
        self.data_history['error'].append(abs(data['error']))
        
        # Limit history length
        max_history = 1000
        for key in self.data_history:
            if len(self.data_history[key]) > max_history:
                self.data_history[key] = self.data_history[key][-max_history:]
    
    def update_plots(self):
        """Update plots"""
        if len(self.data_history['time']) < 2:
            return
        
        # Get data
        time_data = np.array(self.data_history['time'])
        if len(time_data) > 0:
            time_data = time_data - time_data[0]  # Normalize to start from 0
        
        setpoint_data = self.data_history['setpoint']
        output_data = self.data_history['output']
        control_data = self.data_history['control']
        error_data = self.data_history['error']
        
        # Clear axes
        for ax in self.axes.flat:
            ax.clear()
        
        # Plot tracking
        if len(time_data) > 0:
            self.ax_tracking.plot(time_data, setpoint_data, 'r--', label='Setpoint', linewidth=2)
            self.ax_tracking.plot(time_data, output_data, 'b-', label='Output', linewidth=1.5)
            self.ax_tracking.set_title('Output Tracking')
            self.ax_tracking.set_xlabel('Time (s)')
            self.ax_tracking.set_ylabel('y(t)')
            self.ax_tracking.legend()
            self.ax_tracking.grid(True, alpha=0.3)
            
            # Plot control signal
            self.ax_control.plot(time_data, control_data, 'g-', linewidth=1.5)
            self.ax_control.set_title('Control Signal')
            self.ax_control.set_xlabel('Time (s)')
            self.ax_control.set_ylabel('x(t)')
            self.ax_control.grid(True, alpha=0.3)
            
            # Plot error
            self.ax_error.plot(time_data, error_data, 'r-', linewidth=1.5)
            self.ax_error.axhline(y=0.1, color='orange', linestyle='--', alpha=0.7, label='Target (±0.1)')
            self.ax_error.set_title('Tracking Error')
            self.ax_error.set_xlabel('Time (s)')
            self.ax_error.set_ylabel('|Error|')
            self.ax_error.legend()
            self.ax_error.grid(True, alpha=0.3)
            
            # Plot trajectory (last 200 points)
            recent_points = min(200, len(time_data))
            self.ax_trajectory.plot(time_data[-recent_points:], output_data[-recent_points:], 'b-', linewidth=1.5)
            self.ax_trajectory.plot(time_data[-recent_points:], setpoint_data[-recent_points:], 'r--', linewidth=2)
            self.ax_trajectory.set_title('Recent Trajectory')
            self.ax_trajectory.set_xlabel('Time (s)')
            self.ax_trajectory.set_ylabel('y(t)')
            self.ax_trajectory.grid(True, alpha=0.3)
        
        # Redraw
        self.canvas.draw()
    
    def schedule_update(self):
        """Schedule periodic updates"""
        try:
            if self.is_running:
                self.update_plots()
                
                # Update setpoint label
                current_setpoint = self.setpoint_var.get()
                self.setpoint_label.config(text=f"{current_setpoint:.1f}")
                
                # Update status info
                if self.rt_controller:
                    status = self.rt_controller.get_status()
                    status_text = f"Running: {status['is_running']}\n"
                    status_text += f"Paused: {status['is_paused']}\n"
                    status_text += f"Setpoint: {status['current_setpoint']:.2f}\n"
                    if status['last_output'] is not None:
                        status_text += f"Output: {status['last_output']:.3f}\n"
                    if status['last_control'] is not None:
                        status_text += f"Control: {status['last_control']:.3f}\n"
                    if status['last_error'] is not None:
                        status_text += f"Error: {status['last_error']:.3f}\n"
                    status_text += f"Data points: {status['data_points_logged']}"
                    
                    # Update status text widget
                    self.status_text.delete(1.0, tk.END)
                    self.status_text.insert(tk.END, status_text)
        
        except Exception as e:
            logger.error(f"Update error: {e}")
        
        finally:
            # Schedule next update
            self.root.after(self.update_interval, self.schedule_update)
    
    def reset_data(self):
        """Clear data history"""
        for key in self.data_history:
            self.data_history[key].clear()
        
        if self.rt_controller:
            self.rt_controller.clear_data_log()
        
        # Clear plots
        for ax in self.axes.flat:
            ax.clear()
        self.canvas.draw()
        
        self.update_status("Data cleared")
    
    def export_data(self):
        """Export data to file"""
        if len(self.data_history['time']) == 0:
            messagebox.showwarning("Warning", "No data to export")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Export Data",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                if self.rt_controller:
                    self.rt_controller.export_data_log(file_path)
                    self.update_status(f"Data exported to {file_path}")
                else:
                    # Manual export
                    import pandas as pd
                    df = pd.DataFrame(self.data_history)
                    df.to_csv(file_path, index=False)
                    self.update_status(f"Data exported to {file_path}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Export failed: {str(e)}")
                logger.error(f"Export error: {e}")
    
    def save_plot(self):
        """Save plot as image"""
        file_path = filedialog.asksaveasfilename(
            title="Save Plot",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.fig.savefig(file_path, dpi=300, bbox_inches='tight')
                self.update_status(f"Plot saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Save failed: {str(e)}")
                logger.error(f"Save plot error: {e}")
    
    def update_status(self, message):
        """Update status message"""
        timestamp = time.strftime("%H:%M:%S")
        status_line = f"[{timestamp}] {message}\n"
        
        self.status_text.insert(tk.END, status_line)
        self.status_text.see(tk.END)
        
        # Keep only last 50 lines
        lines = self.status_text.get(1.0, tk.END).split('\n')
        if len(lines) > 50:
            self.status_text.delete(1.0, tk.END)
            self.status_text.insert(1.0, '\n'.join(lines[-50:]))


class TrainingDialog:
    """Dialog for training new model"""
    
    def __init__(self, parent, callback):
        self.callback = callback
        
        # Create dialog window
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Train New Model")
        self.dialog.geometry("400x500")
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        self.setup_dialog()
    
    def setup_dialog(self):
        """Create dialog elements"""
        main_frame = ttk.Frame(self.dialog, padding=10)
        main_frame.pack(fill='both', expand=True)
        
        # Data generation parameters
        data_frame = ttk.LabelFrame(main_frame, text="Data Generation", padding=5)
        data_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Label(data_frame, text="Number of sequences:").pack(anchor='w')
        self.num_sequences_var = tk.IntVar(value=500)
        ttk.Entry(data_frame, textvariable=self.num_sequences_var).pack(fill='x', pady=2)
        
        ttk.Label(data_frame, text="Sequence length:").pack(anchor='w')
        self.seq_length_var = tk.IntVar(value=100)
        ttk.Entry(data_frame, textvariable=self.seq_length_var).pack(fill='x', pady=2)
        
        ttk.Label(data_frame, text="Noise level:").pack(anchor='w')
        self.noise_var = tk.DoubleVar(value=0.01)
        ttk.Entry(data_frame, textvariable=self.noise_var).pack(fill='x', pady=2)
        
        # Model parameters
        model_frame = ttk.LabelFrame(main_frame, text="Model Architecture", padding=5)
        model_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Label(model_frame, text="Hidden layers (comma separated):").pack(anchor='w')
        self.hidden_layers_var = tk.StringVar(value="64,32,16")
        ttk.Entry(model_frame, textvariable=self.hidden_layers_var).pack(fill='x', pady=2)
        
        ttk.Label(model_frame, text="Dropout rate:").pack(anchor='w')
        self.dropout_var = tk.DoubleVar(value=0.2)
        ttk.Entry(model_frame, textvariable=self.dropout_var).pack(fill='x', pady=2)
        
        # Training parameters
        training_frame = ttk.LabelFrame(main_frame, text="Training Parameters", padding=5)
        training_frame.pack(fill='x', pady=(0, 10))
        
        ttk.Label(training_frame, text="Epochs:").pack(anchor='w')
        self.epochs_var = tk.IntVar(value=50)
        ttk.Entry(training_frame, textvariable=self.epochs_var).pack(fill='x', pady=2)
        
        ttk.Label(training_frame, text="Batch size:").pack(anchor='w')
        self.batch_size_var = tk.IntVar(value=32)
        ttk.Entry(training_frame, textvariable=self.batch_size_var).pack(fill='x', pady=2)
        
        ttk.Label(training_frame, text="Learning rate:").pack(anchor='w')
        self.learning_rate_var = tk.DoubleVar(value=0.001)
        ttk.Entry(training_frame, textvariable=self.learning_rate_var).pack(fill='x', pady=2)
        
        # Progress
        progress_frame = ttk.Frame(main_frame)
        progress_frame.pack(fill='x', pady=(0, 10))
        
        self.progress_var = tk.StringVar(value="Ready to train")
        ttk.Label(progress_frame, textvariable=self.progress_var).pack(anchor='w')
        
        self.progress_bar = ttk.Progressbar(progress_frame, mode='indeterminate')
        self.progress_bar.pack(fill='x', pady=2)
        
        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill='x')
        
        ttk.Button(button_frame, text="Start Training", command=self.start_training).pack(side='left', padx=(0, 5))
        ttk.Button(button_frame, text="Cancel", command=self.dialog.destroy).pack(side='right')
    
    def start_training(self):
        """Start model training"""
        # Disable buttons
        for widget in self.dialog.winfo_children():
            if isinstance(widget, ttk.Button):
                widget.config(state='disabled')
        
        self.progress_bar.start()
        self.progress_var.set("Training in progress...")
        
        # Start training thread
        training_thread = threading.Thread(target=self.training_thread)
        training_thread.daemon = True
        training_thread.start()
    
    def training_thread(self):
        """Training thread function"""
        try:
            # Parse parameters
            hidden_layers = [int(x.strip()) for x in self.hidden_layers_var.get().split(',')]
            
            # Create trainer
            trainer = ModelTrainer(random_seed=42)
            
            # Update progress
            self.dialog.after(0, lambda: self.progress_var.set("Generating data..."))
            
            # Generate data
            pipeline_data = trainer.create_training_pipeline(
                num_sequences=self.num_sequences_var.get(),
                sequence_length=self.seq_length_var.get(),
                noise_level=self.noise_var.get()
            )
            
            X_train, X_val, X_test, y_train, y_val, y_test = pipeline_data['splits']
            
            # Model config
            model_config = {
                'input_dim': X_train.shape[1],
                'hidden_layers': hidden_layers,
                'dropout_rate': self.dropout_var.get()
            }
            
            # Training config
            training_config = {
                'epochs': self.epochs_var.get(),
                'batch_size': self.batch_size_var.get(),
                'learning_rate': self.learning_rate_var.get()
            }
            
            # Update progress
            self.dialog.after(0, lambda: self.progress_var.set("Training model..."))
            
            # Train model
            results = trainer.train_model(
                X_train, y_train, X_val, y_val,
                model_config=model_config,
                training_config=training_config
            )
            
            # Update progress
            self.dialog.after(0, lambda: self.progress_var.set("Training completed!"))
            
            # Call callback with results
            self.dialog.after(0, lambda: self.callback(trainer.controller, trainer))
            
            # Close dialog
            self.dialog.after(1000, self.dialog.destroy)
            
        except Exception as e:
            logger.error(f"Training error: {e}")
            error_msg = f"Training failed: {str(e)}"
            self.dialog.after(0, lambda: self.progress_var.set(error_msg))
            self.dialog.after(0, lambda: messagebox.showerror("Training Error", error_msg))
        
        finally:
            self.dialog.after(0, self.progress_bar.stop)


def main():
    """Main function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create and run GUI
    root = tk.Tk()
    app = ControlSystemGUI(root)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.error(f"Application error: {e}")
        messagebox.showerror("Application Error", str(e))


if __name__ == "__main__":
    main()
