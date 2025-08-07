#!/usr/bin/env python3
"""
Trained Neural Controller Demo

Demonstracija naudojant apmokytą neuroninio tinklo kontrolerį.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from system_model import SystemModel
from neural_controller import ControllerNetwork


class TrainedNeuralDemo:
    """Demo su apmokomo neuroniniu kontroleriu"""
    
    def __init__(self, model_timestamp="20250806_182404"):
        """Initialize with trained model"""
        import tensorflow as tf
        from tensorflow import keras
        
        self.timestamp = model_timestamp
        self.system = SystemModel()
        
        # Load trained neural controller with custom loss handling
        model_path = f"models/neural_controller_final_{model_timestamp}.h5"
        
        # Define custom loss function to match training
        def control_loss(y_true, y_pred):
            mse = tf.reduce_mean(tf.square(y_true - y_pred))
            stability_penalty = 0.01 * tf.reduce_mean(tf.square(y_pred))
            return mse + stability_penalty
        
        # Load with custom objects
        self.model = keras.models.load_model(model_path, custom_objects={'control_loss': control_loss})
        
        # Create controller wrapper
        self.controller = ControllerNetwork()
        self.controller.model = self.model
        self.controller.is_compiled = True
        
        # Load scalers
        self.scaler_X = joblib.load(f"models/scaler_X_{model_timestamp}.pkl")
        self.scaler_y = joblib.load(f"models/scaler_y_{model_timestamp}.pkl")
        
        print(f"✅ Loaded trained neural controller: {model_timestamp}")
        print("🧠 Neural network ready for control!")
    
    def run_neural_control(self, steps: int = 200) -> dict:
        """Run neural controller simulation"""
        print(f"🎮 Running neural control simulation for {steps} steps...")
        
        # Reset system
        self.system.reset([0.0, 0.0], [0.0])
        
        # Simulation data
        time_data = []
        output_data = []
        target_data = []
        control_data = []
        error_data = []
        
        # Control history
        x_prev = 0.0
        x_prev2 = 0.0
        
        # Multiple setpoint changes
        targets = []
        for step in range(steps):
            if step < 40:
                target = 1.0
            elif step < 80:
                target = -1.0
            elif step < 120:
                target = 1.5
            elif step < 160:
                target = -0.5
            else:
                target = 0.8
            targets.append(target)
        
        for step in range(steps):
            # Current target
            target = targets[step]
            
            # Get system state
            state = self.system.get_state()
            y_current = state["y"][0]
            y_prev = state["y"][1]
            z_current = state["z"][0]
            
            # Prepare input for neural controller
            input_vector = np.array([[
                y_current,     # y(i-1)
                y_prev,        # y(i-2)
                x_prev,        # x(i-1)
                x_prev2,       # x(i-2)
                z_current,     # z(i-1)
                target         # target value
            ]], dtype=np.float32)
            
            # Scale input using trained scaler
            input_scaled = self.scaler_X.transform(input_vector)
            
            # Neural controller prediction
            control_pred = self.controller.predict(input_scaled)
            
            # Unscale output using trained scaler
            control_pred = self.scaler_y.inverse_transform(control_pred)
            control = float(control_pred[0, 0])
            
            # Apply control constraints
            control = np.clip(control, -2.0, 2.0)
            
            # Apply control to system with disturbance
            disturbance = 0.05 * np.sin(2 * np.pi * step / 25) + 0.02 * np.random.randn()
            y_next, z_next = self.system.step(control, disturbance)
            
            # Update control history
            x_prev2 = x_prev
            x_prev = control
            
            # Calculate error
            error = target - y_next
            
            # Store data
            time_data.append(step)
            output_data.append(y_next)
            target_data.append(target)
            control_data.append(control)
            error_data.append(error)
        
        return {
            'time': time_data,
            'output': output_data,
            'target': target_data,
            'control': control_data,
            'error': error_data
        }
    
    def analyze_performance(self, results: dict) -> dict:
        """Analyze neural controller performance"""
        errors = np.array(results['error'])
        controls = np.array(results['control'])
        
        # Performance metrics
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        max_error = np.max(np.abs(errors))
        
        # Control metrics
        control_effort = np.sum(np.abs(controls))
        max_control = np.max(np.abs(controls))
        control_variance = np.var(controls)
        
        # Settling analysis
        targets = np.array(results['target'])
        outputs = np.array(results['output'])
        
        settling_times = []
        change_points = [0, 40, 80, 120, 160]
        
        for i, change_point in enumerate(change_points[:-1]):
            target_val = targets[change_point + 10]  # Target after change
            tolerance = 0.1 * abs(target_val) if target_val != 0 else 0.1
            
            # Find settling time
            for t in range(change_point + 5, min(change_point + 30, len(outputs))):
                recent_errors = np.abs(outputs[t-5:t] - target_val)
                if all(err <= tolerance for err in recent_errors):
                    settling_times.append(t - change_point)
                    break
        
        avg_settling_time = np.mean(settling_times) if settling_times else float('inf')
        
        return {
            'mae': mae,
            'rmse': rmse,
            'max_error': max_error,
            'control_effort': control_effort,
            'max_control': max_control,
            'control_variance': control_variance,
            'avg_settling_time': avg_settling_time,
            'settling_times': settling_times
        }
    
    def plot_results(self, results: dict, metrics: dict):
        """Plot neural controller results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Trained Neural Controller Performance - {self.timestamp}', 
                    fontsize=16, fontweight='bold')
        
        time = results['time']
        
        # System response
        axes[0, 0].plot(time, results['target'], 'r--', linewidth=2.5, label='Target')
        axes[0, 0].plot(time, results['output'], 'b-', linewidth=1.5, label='Neural Output')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('System Output')
        axes[0, 0].set_title('Neural Controller Response')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Control signal
        axes[0, 1].plot(time, results['control'], 'g-', linewidth=1.5, label='Neural Control')
        axes[0, 1].axhline(y=2.0, color='r', linestyle='--', alpha=0.7, label='Limits')
        axes[0, 1].axhline(y=-2.0, color='r', linestyle='--', alpha=0.7)
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Control Signal')
        axes[0, 1].set_title('Neural Control Commands')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Tracking error
        axes[1, 0].plot(time, results['error'], 'r-', linewidth=1.5)
        axes[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[1, 0].fill_between(time, results['error'], alpha=0.3, color='red')
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('Tracking Error')
        axes[1, 0].set_title('Neural Control Error')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Performance metrics
        axes[1, 1].axis('off')
        
        # Performance evaluation
        performance_color = 'lightgreen' if metrics['mae'] < 1.0 else 'lightyellow' if metrics['mae'] < 2.0 else 'lightcoral'
        performance_text = "🎯 EXCELLENT" if metrics['mae'] < 0.5 else "✅ GOOD" if metrics['mae'] < 1.0 else "⚠️ MODERATE"
        
        metrics_text = f"""Neural Controller Metrics:

Accuracy:
  • MAE: {metrics['mae']:.3f}
  • RMSE: {metrics['rmse']:.3f}
  • Max Error: {metrics['max_error']:.3f}

Control:
  • Effort: {metrics['control_effort']:.1f}
  • Max Control: {metrics['max_control']:.3f}
  • Variance: {metrics['control_variance']:.3f}

Response:
  • Avg Settling: {metrics['avg_settling_time']:.1f} steps
  
Performance: {performance_text}
Model: {self.timestamp}"""
        
        axes[1, 1].text(0.05, 0.95, metrics_text, transform=axes[1, 1].transAxes,
                       fontsize=11, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor=performance_color, alpha=0.8))
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs('demo/neural_results', exist_ok=True)
        plot_path = f'demo/neural_results/neural_demo_{self.timestamp}.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✅ Results saved to: {plot_path}")
        
        plt.show()
        
    def run_full_demo(self):
        """Run complete neural controller demo"""
        print("🧠 TRAINED NEURAL CONTROLLER DEMONSTRATION")
        print("=" * 60)
        
        try:
            # Run simulation
            results = self.run_neural_control(steps=200)
            
            # Analyze performance
            metrics = self.analyze_performance(results)
            
            # Plot results
            self.plot_results(results, metrics)
            
            # Print summary
            print("\n" + "=" * 60)
            print("📊 NEURAL CONTROL RESULTS")
            print("=" * 60)
            print(f"🎯 Tracking MAE: {metrics['mae']:.3f}")
            print(f"🎯 Tracking RMSE: {metrics['rmse']:.3f}")
            print(f"🎮 Control Effort: {metrics['control_effort']:.1f}")
            print(f"⚡ Avg Settling Time: {metrics['avg_settling_time']:.1f} steps")
            print(f"🔧 Model Timestamp: {self.timestamp}")
            
            # Performance evaluation
            if metrics['mae'] < 0.5:
                print("🎉 PERFORMANCE: EXCELLENT!")
            elif metrics['mae'] < 1.0:
                print("✅ PERFORMANCE: GOOD!")
            elif metrics['mae'] < 2.0:
                print("⚠️ PERFORMANCE: MODERATE")
            else:
                print("❌ PERFORMANCE: NEEDS IMPROVEMENT")
            
            print("=" * 60)
            print("🎉 Neural controller demo completed successfully!")
            
        except Exception as e:
            print(f"❌ Demo failed: {e}")
            raise


def main():
    """Main demo function"""
    print("🧠 Loading Trained Neural Controller...")
    
    # Create demo with trained model
    demo = TrainedNeuralDemo(model_timestamp="20250806_182404")
    
    # Run full demonstration
    demo.run_full_demo()


if __name__ == "__main__":
    main()
