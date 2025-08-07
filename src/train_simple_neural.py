#!/usr/bin/env python3
"""
Neural Controller Training Script

Tiesioginis neuroninio kontrolerio apmokymo skriptas be relative imports.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import logging
from datetime import datetime
from typing import Dict, Optional, Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from system_model import SystemModel
from neural_controller import ControllerNetwork, create_custom_loss_function

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SimpleNeuralTrainer:
    """Paprastas neuroninio kontrolerio apmokymo pipeline"""
    
    def __init__(self, random_seed: int = 42):
        """Initialize trainer"""
        self.random_seed = random_seed
        self.system = SystemModel()
        
        # Scalers
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_data_scaled = False
        
        # Set seeds
        np.random.seed(random_seed)
        
        logger.info("Simple Neural Trainer initialized")
    
    def generate_control_training_data(self, num_samples: int = 3000) -> dict:
        """Generate training data for neural controller"""
        logger.info(f"🔄 Generating {num_samples} control training samples...")
        
        X = []  # Input features
        y = []  # Target control signals
        
        for sample in range(num_samples):
            if sample % 500 == 0:
                logger.info(f"Progress: {sample}/{num_samples} samples generated")
            
            # Random initial conditions
            initial_y = [np.random.uniform(-2, 2), np.random.uniform(-2, 2)]
            initial_z = [np.random.uniform(-1, 1)]
            
            # Reset system
            self.system.reset(initial_y, initial_z)
            
            # Random sequence parameters
            sequence_length = np.random.randint(15, 50)
            
            # Control history
            x_prev = 0.0
            x_prev2 = 0.0
            
            for step in range(sequence_length):
                # Get current state
                state = self.system.get_state()
                y_current = state["y"][0]
                y_prev = state["y"][1]
                z_current = state["z"][0]
                
                # Generate random target
                y_target = np.random.uniform(-1.5, 1.5)
                
                # Calculate error
                error = y_target - y_current
                
                # Create input vector
                input_features = [
                    y_current,    # y(i-1)
                    y_prev,       # y(i-2)
                    x_prev,       # x(i-1)
                    x_prev2,      # x(i-2)
                    z_current,    # z(i-1)
                    y_target      # target value
                ]
                
                # Generate optimal control using enhanced PID approach
                kp, ki, kd = 1.8, 0.15, 0.4
                
                # Proportional term
                p_term = kp * error
                
                # Derivative term
                if step > 0:
                    prev_error = y_target - state["y"][0]  # Approximate
                    d_term = kd * (error - prev_error)
                else:
                    d_term = 0.0
                
                # Integral term (simplified)
                i_term = ki * error * 0.1
                
                # System dynamics compensation
                compensation = -0.1 * y_current - 0.05 * z_current
                
                # Calculate optimal control
                optimal_control = p_term + i_term + d_term + compensation
                
                # Add realistic noise
                noise = np.random.normal(0, 0.03)
                optimal_control += noise
                
                # Apply constraints
                optimal_control = np.clip(optimal_control, -2.0, 2.0)
                
                # Store training pair
                X.append(input_features)
                y.append(optimal_control)
                
                # Update control history
                x_prev2 = x_prev
                x_prev = optimal_control
                
                # Simulate system step
                disturbance = np.random.normal(0, 0.05)
                self.system.step(optimal_control, disturbance)
        
        # Convert to numpy arrays
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32).reshape(-1, 1)
        
        logger.info(f"✅ Generated training data: X{X.shape}, y{y.shape}")
        
        return {'X': X, 'y': y}
    
    def prepare_data(self, dataset: dict, test_size: float = 0.2, 
                    val_size: float = 0.2) -> tuple:
        """Prepare data for training"""
        logger.info("🔄 Preparing training data...")
        
        X = dataset['X']
        y = dataset['y']
        
        # Split into train+val and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed
        )
        
        # Split train+val into train and val
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=self.random_seed
        )
        
        logger.info(f"Data splits - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        # Scale features
        X_train = self.scaler_X.fit_transform(X_train)
        X_val = self.scaler_X.transform(X_val)
        X_test = self.scaler_X.transform(X_test)
        
        y_train = self.scaler_y.fit_transform(y_train)
        y_val = self.scaler_y.transform(y_val)
        y_test = self.scaler_y.transform(y_test)
        
        self.is_data_scaled = True
        logger.info("✅ Data normalized and prepared")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_controller(self) -> dict:
        """Train the neural controller"""
        logger.info("🧠 Starting neural controller training...")
        
        # Create timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. Generate training data
        dataset = self.generate_control_training_data(num_samples=3000)
        
        # 2. Prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_data(dataset)
        
        # 3. Create controller
        controller = ControllerNetwork(
            input_dim=6,
            hidden_layers=[128, 64, 32, 16],
            dropout_rate=0.25,
            activation='relu',
            output_activation='linear'
        )
        
        # 4. Compile model
        custom_loss = create_custom_loss_function(lambda_stability=0.01)
        controller.compile_model(
            learning_rate=0.0015,
            loss=custom_loss,
            metrics=['mae', 'mse']
        )
        
        logger.info("Model architecture:")
        print(controller.get_model_summary())
        
        # 5. Create directories
        os.makedirs("models", exist_ok=True)
        os.makedirs("results", exist_ok=True)
        
        # 6. Create callbacks
        model_path = f"models/neural_controller_{timestamp}.h5"
        callbacks_list = controller.create_callbacks(
            model_checkpoint_path=model_path,
            early_stopping_patience=20,
            reduce_lr_patience=12
        )
        
        # 7. Train model
        logger.info("🚀 Starting model training...")
        history = controller.train(
            X_train, y_train,
            X_val, y_val,
            epochs=100,
            batch_size=64,
            callbacks_list=callbacks_list
        )
        
        # 8. Evaluate on test set
        test_results = controller.evaluate(X_test, y_test)
        logger.info(f"Test results: {test_results}")
        
        # 9. Save final model
        final_model_path = f"models/neural_controller_final_{timestamp}.h5"
        controller.save_model(final_model_path)
        
        # 10. Save preprocessing
        joblib.dump(self.scaler_X, f"models/scaler_X_{timestamp}.pkl")
        joblib.dump(self.scaler_y, f"models/scaler_y_{timestamp}.pkl")
        
        # 11. Plot training history
        self.plot_training_history(history, timestamp)
        
        # 12. Validate controller
        validation_results = self.validate_controller(controller, timestamp)
        
        logger.info(f"✅ Model saved: {final_model_path}")
        
        return {
            'controller': controller,
            'history': history,
            'test_results': test_results,
            'validation_results': validation_results,
            'model_path': final_model_path,
            'timestamp': timestamp,
            'scaler_X_path': f"models/scaler_X_{timestamp}.pkl",
            'scaler_y_path': f"models/scaler_y_{timestamp}.pkl"
        }
    
    def plot_training_history(self, history: dict, timestamp: str):
        """Plot training history"""
        logger.info("📊 Creating training plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Neural Controller Training - {timestamp}', fontsize=16, fontweight='bold')
        
        # Loss plot
        axes[0, 0].plot(history['loss'], 'b-', linewidth=2, label='Training Loss')
        if 'val_loss' in history:
            axes[0, 0].plot(history['val_loss'], 'r-', linewidth=2, label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # MAE plot
        if 'mae' in history:
            axes[0, 1].plot(history['mae'], 'b-', linewidth=2, label='Training MAE')
            if 'val_mae' in history:
                axes[0, 1].plot(history['val_mae'], 'r-', linewidth=2, label='Validation MAE')
            axes[0, 1].set_title('Mean Absolute Error')
            axes[0, 1].set_ylabel('MAE')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # MSE plot
        if 'mse' in history:
            axes[1, 0].plot(history['mse'], 'b-', linewidth=2, label='Training MSE')
            if 'val_mse' in history:
                axes[1, 0].plot(history['val_mse'], 'r-', linewidth=2, label='Validation MSE')
            axes[1, 0].set_title('Mean Squared Error')
            axes[1, 0].set_ylabel('MSE')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate (if available)
        if 'lr' in history:
            axes[1, 1].plot(history['lr'], 'g-', linewidth=2)
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # Summary statistics
            final_loss = history['loss'][-1]
            final_val_loss = history['val_loss'][-1] if 'val_loss' in history else 'N/A'
            min_val_loss = min(history['val_loss']) if 'val_loss' in history else 'N/A'
            epochs_trained = len(history['loss'])
            
            axes[1, 1].axis('off')
            summary_text = f"""Training Summary:
            
Final Training Loss: {final_loss:.6f}
Final Validation Loss: {final_val_loss}
Best Validation Loss: {min_val_loss}
Epochs Trained: {epochs_trained}"""
            
            axes[1, 1].text(0.1, 0.9, summary_text, transform=axes[1, 1].transAxes,
                           fontsize=12, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        # Save plot
        plot_path = f"results/training_history_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Training plots saved: {plot_path}")
        
        # plt.show()  # Comment out for non-interactive
    
    def validate_controller(self, controller: ControllerNetwork, timestamp: str) -> dict:
        """Validate controller with simulation"""
        logger.info("🔍 Validating controller performance...")
        
        # Reset system
        self.system.reset([0.0, 0.0], [0.0])
        
        # Simulation parameters
        steps = 150
        time_data = []
        output_data = []
        target_data = []
        control_data = []
        error_data = []
        
        # Control history
        x_prev = 0.0
        x_prev2 = 0.0
        
        # Target sequence
        targets = [1.0] * 40 + [-1.0] * 35 + [1.5] * 40 + [-0.5] * 35
        
        for step in range(steps):
            # Current target
            target = targets[step] if step < len(targets) else 0.0
            
            # Get system state
            state = self.system.get_state()
            y_current = state["y"][0]
            y_prev = state["y"][1]
            z_current = state["z"][0]
            
            # Prepare input for controller
            input_vector = np.array([[
                y_current, y_prev, x_prev, x_prev2, z_current, target
            ]], dtype=np.float32)
            
            # Scale input
            input_scaled = self.scaler_X.transform(input_vector)
            
            # Neural controller prediction
            control_pred = controller.predict(input_scaled)
            
            # Unscale output
            control_pred = self.scaler_y.inverse_transform(control_pred)
            control = float(control_pred[0, 0])
            control = np.clip(control, -2.0, 2.0)
            
            # Apply control
            disturbance = 0.02 * np.sin(2 * np.pi * step / 25)
            y_next, z_next = self.system.step(control, disturbance)
            
            # Update history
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
        
        # Calculate metrics
        errors = np.array(error_data)
        controls = np.array(control_data)
        
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        control_effort = np.sum(np.abs(controls))
        max_control = np.max(np.abs(controls))
        
        # Plot validation results
        self.plot_validation(time_data, output_data, target_data, control_data, error_data, timestamp)
        
        validation_metrics = {
            'tracking_mae': mae,
            'tracking_rmse': rmse,
            'control_effort': control_effort,
            'max_control': max_control
        }
        
        logger.info(f"✅ Validation metrics: {validation_metrics}")
        return validation_metrics
    
    def plot_validation(self, time_data, output_data, target_data, control_data, error_data, timestamp):
        """Plot validation results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Neural Controller Validation - {timestamp}', fontsize=16, fontweight='bold')
        
        # System response
        axes[0, 0].plot(time_data, target_data, 'r--', linewidth=2, label='Target')
        axes[0, 0].plot(time_data, output_data, 'b-', linewidth=1.5, label='Output')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('System Output')
        axes[0, 0].set_title('Neural Controller Response')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Control signal
        axes[0, 1].plot(time_data, control_data, 'g-', linewidth=1.5)
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('Control Signal')
        axes[0, 1].set_title('Control Commands')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Tracking error
        axes[1, 0].plot(time_data, error_data, 'r-', linewidth=1.5)
        axes[1, 0].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('Tracking Error')
        axes[1, 0].set_title('Control Error')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Performance metrics
        mae = np.mean(np.abs(error_data))
        rmse = np.sqrt(np.mean(np.array(error_data)**2))
        control_effort = np.sum(np.abs(control_data))
        
        axes[1, 1].axis('off')
        metrics_text = f"""Validation Metrics:

Tracking MAE: {mae:.4f}
Tracking RMSE: {rmse:.4f}
Control Effort: {control_effort:.2f}
Max Control: {max(np.abs(control_data)):.4f}

Performance: {'✅ GOOD' if mae < 0.5 else '⚠️ NEEDS IMPROVEMENT'}"""
        
        axes[1, 1].text(0.1, 0.9, metrics_text, transform=axes[1, 1].transAxes,
                       fontsize=12, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        plt.tight_layout()
        
        # Save plot
        plot_path = f"results/validation_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Validation plots saved: {plot_path}")


def main():
    """Main training function"""
    print("🧠 Neural Controller Training Pipeline")
    print("=" * 50)
    
    try:
        # Create trainer
        trainer = SimpleNeuralTrainer(random_seed=42)
        
        # Train controller
        results = trainer.train_controller()
        
        # Print final summary
        print("\n" + "=" * 50)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print(f"✅ Model saved: {results['model_path']}")
        print(f"✅ Scaler X: {results['scaler_X_path']}")
        print(f"✅ Scaler y: {results['scaler_y_path']}")
        print(f"✅ Training epochs: {len(results['history']['loss'])}")
        
        if 'val_loss' in results['history']:
            print(f"✅ Final validation loss: {min(results['history']['val_loss']):.6f}")
        
        print(f"✅ Test MAE: {results['test_results']['mae']:.6f}")
        print(f"✅ Validation tracking MAE: {results['validation_results']['tracking_mae']:.4f}")
        print(f"✅ Timestamp: {results['timestamp']}")
        print("=" * 50)
        print("🎯 Neural controller successfully trained and validated!")
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
