#!/usr/bin/env python3
"""
Complete Neural Network Controller Training and Deployment

This script demonstrates:
1. Full neural network training from scratch
2. Real neural controller (not PD fallback)
3. Comprehensive training pipeline
4. Performance comparison: Neural vs PD vs Optimal
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from typing import Dict, List, Tuple, Optional
import pickle
import time
import tensorflow as tf

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from system_model import SystemModel
from controller_network import ControllerNetwork


class AdvancedNeuralController:
    """Advanced neural network controller with comprehensive training"""
    
    def __init__(self):
        """Initialize the advanced neural controller system"""
        print("🧠 Initializing Advanced Neural Controller...")
        
        # Initialize system model
        self.system = SystemModel()
        print("✅ System model initialized")
        
        # Initialize neural controller with more sophisticated architecture
        self.neural_controller = ControllerNetwork(
            input_dim=6,  # [setpoint, y_current, y_previous, z_current, error, error_derivative]
            output_dim=1,  # [control_output]
            hidden_layers=[128, 64, 32, 16],  # Deeper network
            activation='relu',
            dropout_rate=0.2,
            l1_reg=0.001,
            l2_reg=0.001
        )
        print("✅ Neural controller network created")
        
        # Initialize baseline PD controller for comparison
        self.pd_params = {'kp': 2.0, 'kd': 0.5}
        print("✅ PD controller parameters set")
        
        # Training history storage
        self.training_history = {}
        self.model_path = "models/trained_neural_controller.h5"
        
        print("✅ Advanced Neural Controller initialization complete")
        
    def generate_diverse_training_data(self, num_episodes: int = 500, 
                                     episode_length: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """Generate diverse training data with multiple scenarios"""
        print(f"📊 Generating diverse training data: {num_episodes} episodes x {episode_length} steps...")
        
        X_data = []
        y_data = []
        
        for episode in range(num_episodes):
            if episode % 100 == 0:
                print(f"   Episode {episode}/{num_episodes}")
                
            # Random initial conditions
            initial_y = [np.random.uniform(-3, 3), np.random.uniform(-3, 3)]
            initial_z = [np.random.uniform(-2, 2)]
            self.system.reset(initial_y, initial_z)
            
            # Random setpoint profile for this episode
            setpoints = self._generate_setpoint_profile(episode_length)
            
            # Episode tracking
            prev_error = 0.0
            
            for t in range(episode_length):
                # Current state
                state = self.system.get_state()
                current_setpoint = setpoints[t]
                current_output = state["y"][0]
                
                # Calculate error and derivative
                error = current_setpoint - current_output
                error_derivative = error - prev_error
                
                # Create input features
                input_features = [
                    current_setpoint,
                    state["y"][0],      # y_current
                    state["y"][1],      # y_previous
                    state["z"][0],      # z_current
                    error,              # tracking_error
                    error_derivative    # error_derivative
                ]
                
                # Generate optimal control using improved PD + feedforward
                optimal_control = self._compute_optimal_control(
                    setpoint=current_setpoint,
                    current_output=current_output,
                    error=error,
                    error_derivative=error_derivative,
                    z_state=state["z"][0]
                )
                
                # Add some noise for robustness
                noisy_control = optimal_control + np.random.normal(0, 0.05)
                
                # Store training pair
                X_data.append(input_features)
                y_data.append([noisy_control])
                
                # Apply control and get disturbance
                disturbance = self._generate_disturbance(t, episode)
                self.system.step(noisy_control, disturbance)
                
                prev_error = error
        
        X = np.array(X_data, dtype=np.float32)
        y = np.array(y_data, dtype=np.float32)
        
        print(f"✅ Training data generated: X{X.shape}, y{y.shape}")
        print(f"   Input range: [{X.min():.3f}, {X.max():.3f}]")
        print(f"   Output range: [{y.min():.3f}, {y.max():.3f}]")
        
        return X, y
        
    def _generate_setpoint_profile(self, length: int) -> np.ndarray:
        """Generate diverse setpoint profiles"""
        profile_type = np.random.choice(['step', 'ramp', 'sine', 'multi_step'])
        
        if profile_type == 'step':
            # Step changes
            setpoint = np.random.uniform(-2, 2)
            profile = np.full(length, setpoint)
            if length > 30:
                profile[30:] = np.random.uniform(-2, 2)
            if length > 60:
                profile[60:] = np.random.uniform(-2, 2)
                
        elif profile_type == 'ramp':
            # Ramp input
            start = np.random.uniform(-2, 2)
            end = np.random.uniform(-2, 2)
            profile = np.linspace(start, end, length)
            
        elif profile_type == 'sine':
            # Sinusoidal setpoint
            amplitude = np.random.uniform(0.5, 2.0)
            frequency = np.random.uniform(0.01, 0.1)
            offset = np.random.uniform(-1, 1)
            profile = amplitude * np.sin(2 * np.pi * frequency * np.arange(length)) + offset
            
        else:  # multi_step
            # Multiple step changes
            profile = np.full(length, np.random.uniform(-2, 2))
            for change_time in [length//4, length//2, 3*length//4]:
                if change_time < length:
                    profile[change_time:] = np.random.uniform(-2, 2)
                    
        return profile
        
    def _generate_disturbance(self, t: int, episode: int) -> float:
        """Generate realistic disturbances"""
        # Sinusoidal disturbance
        sine_dist = 0.1 * np.sin(2 * np.pi * t / 25)
        
        # Random noise
        noise = np.random.normal(0, 0.05)
        
        # Occasional large disturbances
        if np.random.random() < 0.01:  # 1% chance
            noise += np.random.uniform(-0.5, 0.5)
            
        return sine_dist + noise
        
    def _compute_optimal_control(self, setpoint: float, current_output: float, 
                               error: float, error_derivative: float, z_state: float) -> float:
        """Compute optimal control using advanced PD + feedforward"""
        
        # PD control
        kp, kd = 2.5, 0.8  # Optimized gains
        pd_control = kp * error + kd * error_derivative
        
        # Feedforward control (approximate inverse model)
        # Based on y(i) = y(i-1) + 0.01*y(i-2) + 8*x(i-1) - 0.3*x(i-2) + 0.1*z(i-1)
        # Solving for x to achieve desired y
        feedforward = (setpoint - current_output) / 8.0
        
        # State feedback (compensate for z influence)
        state_compensation = -0.1 * z_state / 8.0
        
        # Combine control components
        total_control = pd_control + feedforward + state_compensation
        
        # Apply reasonable limits
        return np.clip(total_control, -3.0, 3.0)
        
    def train_neural_controller(self, X: np.ndarray, y: np.ndarray, 
                              epochs: int = 100, validation_split: float = 0.2) -> Dict:
        """Train the neural controller with comprehensive training"""
        print(f"🧠 Training Neural Controller for {epochs} epochs...")
        
        # Prepare data
        split_idx = int((1 - validation_split) * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        print(f"   Training samples: {len(X_train)}")
        print(f"   Validation samples: {len(X_val)}")
        
        # Setup callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=15, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6
            ),
            tf.keras.callbacks.ModelCheckpoint(
                self.model_path, save_best_only=True, monitor='val_loss'
            )
        ]
        
        # Compile model with custom optimizer
        self.neural_controller.compile_model(
            optimizer='adam',
            learning_rate=0.001,
            loss='mse'
        )
        
        # Train model
        start_time = time.time()
        history = self.neural_controller.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=128,
            verbose=1,
            callbacks=callbacks
        )
        training_time = time.time() - start_time
        
        print(f"✅ Neural controller training completed in {training_time:.1f}s")
        
        # Evaluate final performance
        train_loss = self.neural_controller.evaluate(X_train, y_train)
        val_loss = self.neural_controller.evaluate(X_val, y_val)
        
        print(f"   Final training loss: {train_loss[0]:.6f}")
        print(f"   Final validation loss: {val_loss[0]:.6f}")
        
        # Store training history
        self.training_history = {
            'history': history.history,
            'training_time': training_time,
            'final_train_loss': train_loss[0],
            'final_val_loss': val_loss[0],
            'model_parameters': self.neural_controller.get_parameter_count()
        }
        
        return self.training_history
        
    def run_comparative_simulation(self, simulation_time: int = 200) -> Dict:
        """Run simulation comparing Neural vs PD vs Optimal controllers"""
        print(f"🎮 Running comparative simulation for {simulation_time} steps...")
        
        # Define test scenario
        setpoints = self._create_test_setpoint_sequence(simulation_time)
        
        results = {
            'time': list(range(simulation_time)),
            'setpoint': setpoints,
            'neural': self._run_controller_simulation('neural', setpoints),
            'pd': self._run_controller_simulation('pd', setpoints),
            'optimal': self._run_controller_simulation('optimal', setpoints)
        }
        
        print("✅ Comparative simulation completed")
        return results
        
    def _create_test_setpoint_sequence(self, length: int) -> List[float]:
        """Create challenging test setpoint sequence"""
        setpoints = []
        
        # Step responses
        setpoints.extend([1.0] * 40)   # Step to 1.0
        setpoints.extend([2.5] * 30)   # Step to 2.5
        setpoints.extend([-1.0] * 40)  # Step to -1.0
        
        # Sinusoidal tracking
        for t in range(40):
            setpoints.append(1.5 * np.sin(2 * np.pi * t / 20))
            
        # Ramp input
        for t in range(length - len(setpoints)):
            setpoints.append(-1.0 + 2.0 * t / (length - len(setpoints)))
            
        return setpoints[:length]
        
    def _run_controller_simulation(self, controller_type: str, setpoints: List[float]) -> Dict:
        """Run simulation with specified controller"""
        
        # Reset system
        self.system.reset([0.0, 0.0], [0.0])
        
        # Initialize tracking
        outputs = []
        controls = []
        errors = []
        
        prev_error = 0.0
        prev_control = 0.0
        
        for t, setpoint in enumerate(setpoints):
            # Get current state
            state = self.system.get_state()
            current_output = state["y"][0]
            error = setpoint - current_output
            error_derivative = error - prev_error
            
            # Compute control based on controller type
            if controller_type == 'neural':
                control = self._neural_control(setpoint, state, error, error_derivative)
            elif controller_type == 'pd':
                control = self._pd_control(error, error_derivative)
            else:  # optimal
                control = self._compute_optimal_control(
                    setpoint, current_output, error, error_derivative, state["z"][0]
                )
            
            # Apply control with saturation
            control = np.clip(control, -3.0, 3.0)
            
            # Generate disturbance
            disturbance = self._generate_disturbance(t, 0)
            
            # Step system
            y_next, z_next = self.system.step(control, disturbance)
            
            # Store results
            outputs.append(y_next)
            controls.append(control)
            errors.append(error)
            
            prev_error = error
            prev_control = control
            
        return {
            'output': outputs,
            'control': controls,
            'error': errors
        }
        
    def _neural_control(self, setpoint: float, state: Dict, error: float, error_derivative: float) -> float:
        """Neural network control computation"""
        input_features = np.array([[
            setpoint,
            state["y"][0],      # y_current
            state["y"][1],      # y_previous
            state["z"][0],      # z_current
            error,              # tracking_error
            error_derivative    # error_derivative
        ]], dtype=np.float32)
        
        control_output = self.neural_controller.predict(input_features)
        return float(control_output[0, 0])
        
    def _pd_control(self, error: float, error_derivative: float) -> float:
        """PD controller computation"""
        return self.pd_params['kp'] * error + self.pd_params['kd'] * error_derivative
        
    def analyze_performance(self, results: Dict) -> Dict:
        """Analyze and compare controller performance"""
        print("📈 Analyzing controller performance...")
        
        analysis = {}
        
        for controller in ['neural', 'pd', 'optimal']:
            errors = np.array(results[controller]['error'])
            controls = np.array(results[controller]['control'])
            
            # Performance metrics
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors**2))
            max_error = np.max(np.abs(errors))
            
            # Control metrics
            control_effort = np.sum(np.abs(controls))
            max_control = np.max(np.abs(controls))
            control_smoothness = np.mean(np.abs(np.diff(controls)))
            
            # Settling time analysis
            settling_times = self._calculate_settling_times(results['setpoint'], results[controller]['output'])
            avg_settling_time = np.mean(settling_times)
            
            analysis[controller] = {
                'mae': mae,
                'rmse': rmse,
                'max_error': max_error,
                'control_effort': control_effort,
                'max_control': max_control,
                'control_smoothness': control_smoothness,
                'avg_settling_time': avg_settling_time,
                'settling_times': settling_times
            }
            
        print("✅ Performance analysis completed")
        return analysis
        
    def _calculate_settling_times(self, setpoints: List[float], outputs: List[float]) -> List[float]:
        """Calculate settling times for step changes"""
        settling_times = []
        
        # Find step changes
        setpoint_changes = []
        for i in range(1, len(setpoints)):
            if abs(setpoints[i] - setpoints[i-1]) > 0.1:
                setpoint_changes.append(i)
                
        for change_idx in setpoint_changes:
            target = setpoints[change_idx]
            tolerance = 0.05 * abs(target) if target != 0 else 0.05
            
            # Find settling time
            for j in range(change_idx + 5, min(change_idx + 50, len(outputs))):
                if abs(outputs[j] - target) <= tolerance:
                    settling_times.append(j - change_idx)
                    break
            else:
                settling_times.append(50)  # Max settling time
                
        return settling_times
        
    def create_comprehensive_plots(self, results: Dict, analysis: Dict):
        """Create comprehensive visualization"""
        print("📊 Creating comprehensive visualization...")
        
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        fig.suptitle('Neural vs PD vs Optimal Controller Comparison', fontsize=16, fontweight='bold')
        
        time = results['time']
        colors = {'neural': 'blue', 'pd': 'red', 'optimal': 'green'}
        
        # Plot 1: System Response
        axes[0, 0].plot(time, results['setpoint'], 'k--', linewidth=2, label='Setpoint')
        for controller in ['neural', 'pd', 'optimal']:
            axes[0, 0].plot(time, results[controller]['output'], 
                          color=colors[controller], linewidth=1.5, label=f'{controller.title()} Controller')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('System Output')
        axes[0, 0].set_title('System Response Comparison')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Control Signals
        for controller in ['neural', 'pd', 'optimal']:
            axes[0, 1].plot(time, results[controller]['control'], 
                          color=colors[controller], linewidth=1.5, label=f'{controller.title()}')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Control Signal')
        axes[0, 1].set_title('Control Signals Comparison')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Tracking Errors
        for controller in ['neural', 'pd', 'optimal']:
            axes[1, 0].plot(time, results[controller]['error'], 
                          color=colors[controller], linewidth=1.5, label=f'{controller.title()}')
        axes[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Tracking Error')
        axes[1, 0].set_title('Tracking Error Comparison')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Performance Metrics Bar Chart
        controllers = ['Neural', 'PD', 'Optimal']
        mae_values = [analysis[c.lower()]['mae'] for c in controllers]
        rmse_values = [analysis[c.lower()]['rmse'] for c in controllers]
        
        x_pos = np.arange(len(controllers))
        width = 0.35
        
        axes[1, 1].bar(x_pos - width/2, mae_values, width, label='MAE', alpha=0.8)
        axes[1, 1].bar(x_pos + width/2, rmse_values, width, label='RMSE', alpha=0.8)
        axes[1, 1].set_xlabel('Controller')
        axes[1, 1].set_ylabel('Error')
        axes[1, 1].set_title('Error Metrics Comparison')
        axes[1, 1].set_xticks(x_pos)
        axes[1, 1].set_xticklabels(controllers)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Plot 5: Control Effort Comparison
        control_efforts = [analysis[c.lower()]['control_effort'] for c in controllers]
        axes[2, 0].bar(controllers, control_efforts, color=[colors[c.lower()] for c in controllers], alpha=0.7)
        axes[2, 0].set_xlabel('Controller')
        axes[2, 0].set_ylabel('Total Control Effort')
        axes[2, 0].set_title('Control Effort Comparison')
        axes[2, 0].grid(True, alpha=0.3)
        
        # Plot 6: Performance Summary Table
        axes[2, 1].axis('off')
        
        # Create performance table
        table_data = []
        for controller in controllers:
            c_lower = controller.lower()
            table_data.append([
                controller,
                f"{analysis[c_lower]['mae']:.3f}",
                f"{analysis[c_lower]['rmse']:.3f}",
                f"{analysis[c_lower]['control_effort']:.1f}",
                f"{analysis[c_lower]['avg_settling_time']:.1f}"
            ])
        
        table = axes[2, 1].table(cellText=table_data,
                               colLabels=['Controller', 'MAE', 'RMSE', 'Control Effort', 'Avg Settling'],
                               cellLoc='center',
                               loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        axes[2, 1].set_title('Performance Summary', fontweight='bold')
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs('models/results', exist_ok=True)
        plt.savefig('models/results/neural_controller_comparison.png', dpi=300, bbox_inches='tight')
        print("✅ Comprehensive visualization saved")
        
        plt.show()
        
    def save_training_results(self):
        """Save training results and model"""
        os.makedirs('models', exist_ok=True)
        
        # Save training history
        with open('models/training_history.pkl', 'wb') as f:
            pickle.dump(self.training_history, f)
            
        print("✅ Training results saved to models/")
        
    def run_complete_neural_training_demo(self):
        """Run the complete neural network training demonstration"""
        print("\n" + "="*80)
        print("🧠 COMPLETE NEURAL NETWORK CONTROLLER TRAINING DEMO")
        print("="*80)
        
        try:
            # 1. Generate comprehensive training data
            X, y = self.generate_diverse_training_data(num_episodes=800, episode_length=120)
            
            # 2. Train neural controller
            training_results = self.train_neural_controller(X, y, epochs=150)
            
            # 3. Run comparative simulation
            simulation_results = self.run_comparative_simulation(simulation_time=200)
            
            # 4. Analyze performance
            performance_analysis = self.analyze_performance(simulation_results)
            
            # 5. Create visualization
            self.create_comprehensive_plots(simulation_results, performance_analysis)
            
            # 6. Save results
            self.save_training_results()
            
            # 7. Print comprehensive summary
            self._print_final_summary(training_results, performance_analysis)
            
        except Exception as e:
            print(f"❌ Demo failed: {str(e)}")
            import traceback
            traceback.print_exc()
            
    def _print_final_summary(self, training_results: Dict, performance_analysis: Dict):
        """Print comprehensive final summary"""
        print("\n" + "="*80)
        print("📋 NEURAL CONTROLLER TRAINING SUMMARY")
        print("="*80)
        
        # Training summary
        print("🧠 TRAINING RESULTS:")
        print(f"   Model Parameters: {training_results['model_parameters']:,}")
        print(f"   Training Time: {training_results['training_time']:.1f} seconds")
        print(f"   Final Training Loss: {training_results['final_train_loss']:.6f}")
        print(f"   Final Validation Loss: {training_results['final_val_loss']:.6f}")
        
        # Performance comparison
        print("\n📈 PERFORMANCE COMPARISON:")
        print(f"{'Controller':<12} {'MAE':<8} {'RMSE':<8} {'Control Effort':<15} {'Settling Time':<12}")
        print("-" * 60)
        
        for controller in ['neural', 'pd', 'optimal']:
            stats = performance_analysis[controller]
            print(f"{controller.capitalize():<12} "
                  f"{stats['mae']:<8.3f} "
                  f"{stats['rmse']:<8.3f} "
                  f"{stats['control_effort']:<15.1f} "
                  f"{stats['avg_settling_time']:<12.1f}")
        
        # Neural vs others comparison
        neural_perf = performance_analysis['neural']
        pd_perf = performance_analysis['pd']
        optimal_perf = performance_analysis['optimal']
        
        print("\n🎯 NEURAL CONTROLLER PERFORMANCE:")
        mae_improvement_pd = (pd_perf['mae'] - neural_perf['mae']) / pd_perf['mae'] * 100
        mae_vs_optimal = (neural_perf['mae'] - optimal_perf['mae']) / optimal_perf['mae'] * 100
        
        print(f"   MAE vs PD: {mae_improvement_pd:+.1f}% {'✅' if mae_improvement_pd > 0 else '⚠️'}")
        print(f"   MAE vs Optimal: {mae_vs_optimal:+.1f}% {'✅' if abs(mae_vs_optimal) < 20 else '⚠️'}")
        
        control_efficiency = (pd_perf['control_effort'] - neural_perf['control_effort']) / pd_perf['control_effort'] * 100
        print(f"   Control Efficiency vs PD: {control_efficiency:+.1f}% {'✅' if control_efficiency > 0 else '⚠️'}")
        
        print("\n✅ SAVED FILES:")
        print("   📁 models/trained_neural_controller.h5 - Trained neural network")
        print("   📁 models/training_history.pkl - Training metrics")
        print("   📁 models/results/neural_controller_comparison.png - Performance plots")
        
        print("\n🎉 NEURAL CONTROLLER TRAINING COMPLETED SUCCESSFULLY!")
        print("="*80)


def main():
    """Main entry point"""
    controller = AdvancedNeuralController()
    controller.run_complete_neural_training_demo()


if __name__ == "__main__":
    main()
