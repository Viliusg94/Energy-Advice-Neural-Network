#!/usr/bin/env python3
"""
Neural Controller Training Script

Pilnas neuroninio kontrolerio apmokymo skriptas su duomenų generavimu,
apmokymu ir modelio išsaugojimu.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from system_model import SystemModel
from neural_controller import ControllerNetwork, create_custom_loss_function
from trainer import ModelTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NeuralControllerTrainer:
    """Pilnas neuroninio kontrolerio apmokymo pipeline"""
    
    def __init__(self, random_seed: int = 42):
        """Initialize trainer"""
        self.random_seed = random_seed
        self.system = SystemModel()
        self.trainer = ModelTrainer(random_seed=random_seed)
        
        # Training parameters
        self.training_config = {
            'epochs': 150,
            'batch_size': 64,
            'learning_rate': 0.001,
            'early_stopping_patience': 25,
            'reduce_lr_patience': 15
        }
        
        self.model_config = {
            'input_dim': 6,  # [y_prev, y_prev2, x_prev, x_prev2, z_prev, y_target]
            'hidden_layers': [128, 64, 32, 16],
            'dropout_rate': 0.3,
            'activation': 'relu',
            'output_activation': 'tanh'  # Control signal between -1 and 1
        }
        
        logger.info("Neural Controller Trainer initialized")
    
    def generate_control_training_data(self, num_samples: int = 5000) -> dict:
        """Generate training data for neural controller"""
        logger.info(f"Generating {num_samples} control training samples...")
        
        X = []  # Input features
        y = []  # Target control signals
        
        for sample in range(num_samples):
            # Random initial conditions
            initial_y = [np.random.uniform(-3, 3), np.random.uniform(-3, 3)]
            initial_z = [np.random.uniform(-2, 2)]
            
            # Reset system
            self.system.reset(initial_y, initial_z)
            
            # Random sequence parameters
            sequence_length = np.random.randint(20, 100)
            
            for step in range(sequence_length):
                # Get current state
                state = self.system.get_state()
                y_current = state["y"][0]
                y_prev = state["y"][1]
                z_current = state["z"][0]
                
                # Generate random target
                y_target = np.random.uniform(-2, 2)
                
                # Calculate error
                error = y_target - y_current
                
                # Previous control inputs (initialize or use history)
                if step == 0:
                    x_prev = 0.0
                    x_prev2 = 0.0
                else:
                    x_prev = X[-1][2] if len(X) > 0 else 0.0
                    x_prev2 = X[-2][2] if len(X) > 1 else 0.0
                
                # Create input vector
                input_features = [
                    y_current,    # y(i-1)
                    y_prev,       # y(i-2)
                    x_prev,       # x(i-1)
                    x_prev2,      # x(i-2)
                    z_current,    # z(i-1)
                    y_target      # target value
                ]
                
                # Generate optimal control using PID-like approach
                # This serves as "ground truth" for neural network training
                kp, ki, kd = 1.5, 0.1, 0.3
                
                # Proportional term
                p_term = kp * error
                
                # Derivative term (error change)
                if step > 0 and len(X) > 0:
                    prev_error = X[-1][5] - X[-1][0]  # prev_target - prev_y
                    d_term = kd * (error - prev_error)
                else:
                    d_term = 0.0
                
                # Integral term (simplified)
                i_term = ki * error * 0.1
                
                # Calculate optimal control
                optimal_control = p_term + i_term + d_term
                
                # Add some noise and constraints
                noise = np.random.normal(0, 0.05)
                optimal_control += noise
                optimal_control = np.clip(optimal_control, -2.0, 2.0)
                
                # Store training pair
                X.append(input_features)
                y.append([optimal_control])
                
                # Simulate system step with this control
                disturbance = np.random.normal(0, 0.1)
                self.system.step(optimal_control, disturbance)
        
        # Convert to numpy arrays
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        
        logger.info(f"Generated training data: X{X.shape}, y{y.shape}")
        
        return {
            'X': X,
            'y': y,
            'description': 'Neural controller training data with PID-like targets'
        }
    
    def train_controller(self, save_model: bool = True) -> dict:
        """Train the neural controller"""
        logger.info("🧠 Starting neural controller training...")
        
        # 1. Generate training data
        dataset = self.generate_control_training_data(num_samples=5000)
        
        # 2. Prepare data splits
        data_splits = self.trainer.prepare_data(
            dataset, 
            test_size=0.2,
            val_size=0.2,
            scale_features=True
        )
        
        X_train, X_val, X_test, y_train, y_val, y_test = data_splits
        
        # 3. Create and configure controller
        controller = ControllerNetwork(**self.model_config)
        self.trainer.controller = controller
        
        # Custom loss function with control effort penalty
        custom_loss = create_custom_loss_function(lambda_stability=0.05)
        
        # Compile with custom loss
        controller.compile_model(
            learning_rate=self.training_config['learning_rate'],
            loss=custom_loss,
            metrics=['mae', 'mse']
        )
        
        logger.info("Model architecture:")
        print(controller.get_model_summary())
        
        # 4. Train model
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_save_path = f"models/neural_controller_{timestamp}.h5"
        
        # Create models directory
        os.makedirs("models", exist_ok=True)
        
        # Create callbacks
        callbacks_list = controller.create_callbacks(
            model_checkpoint_path=model_save_path,
            early_stopping_patience=self.training_config['early_stopping_patience'],
            reduce_lr_patience=self.training_config['reduce_lr_patience']
        )
        
        # Train
        history = controller.train(
            X_train, y_train,
            X_val, y_val,
            epochs=self.training_config['epochs'],
            batch_size=self.training_config['batch_size'],
            callbacks_list=callbacks_list
        )
        
        # 5. Evaluate on test set
        test_results = controller.evaluate(X_test, y_test)
        logger.info(f"Test results: {test_results}")
        
        # 6. Save model and artifacts
        if save_model:
            # Save final model
            final_model_path = f"models/neural_controller_final_{timestamp}.h5"
            controller.save_model(final_model_path)
            
            # Save preprocessing artifacts
            self.trainer.save_preprocessing_artifacts("models/preprocessing")
            
            logger.info(f"Model saved to: {final_model_path}")
        
        # 7. Create training plots
        self.plot_training_history(history, timestamp)
        
        # 8. Validate controller performance
        validation_results = self.validate_controller_performance(
            controller, X_test, y_test, timestamp
        )
        
        return {
            'controller': controller,
            'history': history,
            'test_results': test_results,
            'validation_results': validation_results,
            'model_path': final_model_path if save_model else None,
            'data_splits': data_splits,
            'timestamp': timestamp
        }
    
    def plot_training_history(self, history: dict, timestamp: str):
        """Plot training history"""
        logger.info("Creating training plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Neural Controller Training History - {timestamp}', fontsize=16)
        
        # Loss plot
        axes[0, 0].plot(history['loss'], 'b-', label='Training Loss')
        if 'val_loss' in history:
            axes[0, 0].plot(history['val_loss'], 'r-', label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # MAE plot
        if 'mae' in history:
            axes[0, 1].plot(history['mae'], 'b-', label='Training MAE')
            if 'val_mae' in history:
                axes[0, 1].plot(history['val_mae'], 'r-', label='Validation MAE')
            axes[0, 1].set_title('Mean Absolute Error')
            axes[0, 1].set_ylabel('MAE')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # MSE plot
        if 'mse' in history:
            axes[1, 0].plot(history['mse'], 'b-', label='Training MSE')
            if 'val_mse' in history:
                axes[1, 0].plot(history['val_mse'], 'r-', label='Validation MSE')
            axes[1, 0].set_title('Mean Squared Error')
            axes[1, 0].set_ylabel('MSE')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate plot (if available)
        if 'lr' in history:
            axes[1, 1].plot(history['lr'], 'g-', label='Learning Rate')
            axes[1, 1].set_title('Learning Rate Schedule')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].axis('off')
            axes[1, 1].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs("results", exist_ok=True)
        plot_path = f"results/training_history_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training plots saved to: {plot_path}")
        
        plt.show()
    
    def validate_controller_performance(self, controller: ControllerNetwork, 
                                      X_test: np.ndarray, y_test: np.ndarray, 
                                      timestamp: str) -> dict:
        """Validate controller performance with control simulation"""
        logger.info("Validating controller performance...")
        
        # 1. Prediction accuracy
        y_pred = controller.predict(X_test)
        
        # Calculate metrics
        mae = np.mean(np.abs(y_test - y_pred))
        mse = np.mean((y_test - y_pred)**2)
        rmse = np.sqrt(mse)
        
        # 2. Control simulation test
        simulation_results = self.simulate_neural_control(controller, steps=200)
        
        # 3. Create validation plots
        self.plot_validation_results(y_test, y_pred, simulation_results, timestamp)
        
        validation_metrics = {
            'prediction_mae': mae,
            'prediction_mse': mse,
            'prediction_rmse': rmse,
            'simulation_mae': simulation_results['tracking_error_mae'],
            'simulation_rmse': simulation_results['tracking_error_rmse'],
            'control_effort': simulation_results['control_effort']
        }
        
        logger.info(f"Validation metrics: {validation_metrics}")
        return validation_metrics
    
    def simulate_neural_control(self, controller: ControllerNetwork, steps: int = 200) -> dict:
        """Simulate neural controller in closed-loop"""
        logger.info(f"Running neural control simulation for {steps} steps...")
        
        # Reset system
        self.system.reset([0.0, 0.0], [0.0])
        
        # Simulation data
        time_steps = []
        outputs = []
        targets = []
        controls = []
        errors = []
        
        # Control history
        x_prev = 0.0
        x_prev2 = 0.0
        
        # Target trajectory
        target_changes = [(0, 1.0), (50, -1.0), (100, 1.5), (150, -0.5)]
        current_target = 1.0
        target_idx = 0
        
        for step in range(steps):
            # Update target
            if target_idx < len(target_changes) and step >= target_changes[target_idx][0]:
                current_target = target_changes[target_idx][1]
                target_idx += 1
            
            # Get current state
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
                current_target # target
            ]], dtype=np.float32)
            
            # Scale input if trainer has scaling
            if self.trainer.is_data_scaled:
                input_scaled = self.trainer.scaler_X.transform(input_vector)
            else:
                input_scaled = input_vector
            
            # Neural controller prediction
            control_pred = controller.predict(input_scaled)
            
            # Unscale output if needed
            if self.trainer.is_data_scaled:
                control_pred = self.trainer.scaler_y.inverse_transform(control_pred)
            
            control = float(control_pred[0, 0])
            control = np.clip(control, -2.0, 2.0)  # Apply constraints
            
            # Apply control to system
            disturbance = 0.05 * np.sin(2 * np.pi * step / 30)  # Sinusoidal disturbance
            y_next, z_next = self.system.step(control, disturbance)
            
            # Update control history
            x_prev2 = x_prev
            x_prev = control
            
            # Calculate error
            error = current_target - y_next
            
            # Store data
            time_steps.append(step)
            outputs.append(y_next)
            targets.append(current_target)
            controls.append(control)
            errors.append(error)
        
        # Calculate performance metrics
        errors = np.array(errors)
        controls = np.array(controls)
        
        tracking_error_mae = np.mean(np.abs(errors))
        tracking_error_rmse = np.sqrt(np.mean(errors**2))
        control_effort = np.sum(np.abs(controls))
        
        return {
            'time': time_steps,
            'output': outputs,
            'target': targets,
            'control': controls,
            'error': errors,
            'tracking_error_mae': tracking_error_mae,
            'tracking_error_rmse': tracking_error_rmse,
            'control_effort': control_effort
        }
    
    def plot_validation_results(self, y_test: np.ndarray, y_pred: np.ndarray, 
                              simulation_results: dict, timestamp: str):
        """Plot validation results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Neural Controller Validation Results - {timestamp}', fontsize=16)
        
        # Prediction scatter plot
        axes[0, 0].scatter(y_test, y_pred, alpha=0.6, s=20)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        axes[0, 0].set_xlabel('True Control')
        axes[0, 0].set_ylabel('Predicted Control')
        axes[0, 0].set_title('Prediction Accuracy')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Control simulation
        time = simulation_results['time']
        axes[0, 1].plot(time, simulation_results['target'], 'r--', linewidth=2, label='Target')
        axes[0, 1].plot(time, simulation_results['output'], 'b-', linewidth=1.5, label='Output')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('System Output')
        axes[0, 1].set_title('Neural Control Simulation')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Control signals
        axes[1, 0].plot(time, simulation_results['control'], 'g-', linewidth=1.5)
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Control Signal')
        axes[1, 0].set_title('Neural Controller Output')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Tracking error
        axes[1, 1].plot(time, simulation_results['error'], 'r-', linewidth=1.5)
        axes[1, 1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Tracking Error')
        axes[1, 1].set_title('Control Error')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = f"results/validation_results_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Validation plots saved to: {plot_path}")
        
        plt.show()


def main():
    """Main training function"""
    print("🧠 Neural Controller Training Pipeline")
    print("=" * 50)
    
    # Create trainer
    trainer = NeuralControllerTrainer(random_seed=42)
    
    try:
        # Train controller
        results = trainer.train_controller(save_model=True)
        
        # Print summary
        print("\n" + "=" * 50)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print(f"✅ Model saved to: {results['model_path']}")
        print(f"✅ Training completed in {len(results['history']['loss'])} epochs")
        print(f"✅ Final validation loss: {min(results['history']['val_loss']):.6f}")
        print(f"✅ Test MAE: {results['test_results']['mae']:.6f}")
        print(f"✅ Simulation tracking MAE: {results['validation_results']['simulation_mae']:.6f}")
        print(f"✅ Timestamp: {results['timestamp']}")
        print("=" * 50)
        
        return results
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
