"""
DataGenerator class implementation

This module provides functionality for generating training and validation data
for the neural network controller using the SystemModel.
"""

import numpy as np
import pickle
import json
from typing import Dict, List, Tuple, Optional, Any
from system_model import SystemModel


class StandardScaler:
    """Simple StandardScaler implementation"""
    def __init__(self):
        self.mean_ = None
        self.scale_ = None
    
    def fit_transform(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        return (X - self.mean_) / (self.scale_ + 1e-8)
    
    def transform(self, X):
        return (X - self.mean_) / (self.scale_ + 1e-8)
    
    def inverse_transform(self, X):
        return X * self.scale_ + self.mean_


import numpy as np
import json
from typing import Dict, List, Tuple, Optional, Any
from system_model import SystemModel


class DataGenerator:
    """Data generator for creating training datasets"""
    
    def __init__(
        self,
        system_model: Optional[SystemModel] = None,
        num_samples: int = 1000,
        sequence_length: int = 50,
        control_range: Tuple[float, float] = (-1.0, 1.0),
        disturbance_range: Tuple[float, float] = (-0.5, 0.5),
        random_seed: Optional[int] = None
    ):
        """Initialize the DataGenerator"""
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if control_range[0] >= control_range[1]:
            raise ValueError("control_range must be (min, max)")
        if disturbance_range[0] >= disturbance_range[1]:
            raise ValueError("disturbance_range must be (min, max)")
            
        self.system_model = system_model if system_model is not None else SystemModel()
        self.num_samples = num_samples
        self.sequence_length = sequence_length
        self.control_range = control_range
        self.disturbance_range = disturbance_range
        
        if random_seed is not None:
            np.random.seed(random_seed)
            
    def get_config(self) -> Dict[str, Any]:
        """Get generator configuration"""
        return {
            "num_samples": self.num_samples,
            "sequence_length": self.sequence_length,
            "control_range": self.control_range,
            "disturbance_range": self.disturbance_range
        }
        
    def generate_random_sequence(self) -> Tuple[List[float], List[float]]:
        """Generate random control and disturbance sequences"""
        controls = np.random.uniform(
            self.control_range[0], self.control_range[1], self.sequence_length
        ).tolist()
        
        disturbances = np.random.uniform(
            self.disturbance_range[0], self.disturbance_range[1], self.sequence_length
        ).tolist()
        
        return controls, disturbances
    """
    Data generator for creating training and validation datasets
    
    This class generates control sequences and corresponding system responses
    for training neural network controllers.
    """
    
    def __init__(
        self,
        system_model: Optional[SystemModel] = None,
        num_samples: int = 1000,
        sequence_length: int = 50,
        control_range: Tuple[float, float] = (-1.0, 1.0),
        disturbance_range: Tuple[float, float] = (-0.5, 0.5),
        random_seed: Optional[int] = None
    ):
        """
        Initialize the DataGenerator
        
        Args:
            system_model (SystemModel, optional): System model to use. Creates default if None.
            num_samples (int): Number of training samples to generate
            sequence_length (int): Length of each sequence
            control_range (Tuple[float, float]): Range for control inputs
            disturbance_range (Tuple[float, float]): Range for disturbances
            random_seed (int, optional): Random seed for reproducibility
        """
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if control_range[0] >= control_range[1]:
            raise ValueError("control_range must be (min, max) with min < max")
        if disturbance_range[0] >= disturbance_range[1]:
            raise ValueError("disturbance_range must be (min, max) with min < max")
            
        self.system_model = system_model if system_model is not None else SystemModel()
        self.num_samples = num_samples
        self.sequence_length = sequence_length
        self.control_range = control_range
        self.disturbance_range = disturbance_range
        
        if random_seed is not None:
            np.random.seed(random_seed)
            
    def get_config(self) -> Dict[str, Any]:
        """
        Get generator configuration
        
        Returns:
            Dict[str, Any]: Configuration dictionary
        """
        return {
            "num_samples": self.num_samples,
            "sequence_length": self.sequence_length,
            "control_range": self.control_range,
            "disturbance_range": self.disturbance_range
        }
        
    def generate_random_sequence(self) -> Tuple[List[float], List[float]]:
        """
        Generate random control and disturbance sequences
        
        Returns:
            Tuple[List[float], List[float]]: Control and disturbance sequences
        """
        controls = np.random.uniform(
            self.control_range[0], self.control_range[1], self.sequence_length
        ).tolist()
        
        disturbances = np.random.uniform(
            self.disturbance_range[0], self.disturbance_range[1], self.sequence_length
        ).tolist()
        
        return controls, disturbances
        
    def generate_single_trajectory(self) -> Dict[str, List[float]]:
        """
        Generate a single system trajectory
        
        Returns:
            Dict[str, List[float]]: Trajectory data with time, inputs, outputs, and states
        """
        # Reset system to random initial conditions
        initial_y = [
            np.random.uniform(-1.0, 1.0),
            np.random.uniform(-1.0, 1.0)
        ]
        initial_z = [np.random.uniform(-1.0, 1.0)]
        
        self.system_model.reset(initial_y, initial_z)
        
        # Generate random input sequences
        controls, disturbances = self.generate_random_sequence()
        
        # Simulate system response
        results = self.system_model.simulate_sequence(controls, disturbances)
        
        # Collect state vectors at each time step
        state_vectors = []
        temp_model = SystemModel(initial_y, initial_z)
        
        for i, (u, d) in enumerate(zip(controls, disturbances)):
            # Get state before step
            state_vector = temp_model.get_state_vector()
            state_vectors.append(state_vector.tolist())
            # Take step
            temp_model.step(u, d)
            
        trajectory = {
            "time": results["time"],
            "control": results["control"],
            "disturbance": results["disturbance"],
            "y": results["y"],
            "z": results["z"],
            "state_vectors": state_vectors
        }
        
        return trajectory
        
    def generate_training_data(self, num_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate training dataset
        
        Args:
            num_samples (int, optional): Number of samples. Uses default if None.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Input features X and target outputs y
        """
        if num_samples is None:
            num_samples = self.num_samples
            
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
            
        X = []  # Input features: [control, disturbance, y_curr, y_prev, z_curr]
        y = []  # Target outputs: [y_next, z_next]
        
        for _ in range(num_samples):
            trajectory = self.generate_single_trajectory()
            
            # Create input-output pairs
            for i in range(self.sequence_length):
                # Input features: [control, disturbance, state_vector]
                input_features = [
                    trajectory["control"][i],
                    trajectory["disturbance"][i]
                ] + trajectory["state_vectors"][i]
                
                # Target outputs
                target_outputs = [
                    trajectory["y"][i],
                    trajectory["z"][i]
                ]
                
                X.append(input_features)
                y.append(target_outputs)
                
        # Convert to numpy arrays and reshape
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        
        # Reshape to (num_samples, sequence_length, features)
        X = X.reshape(num_samples, self.sequence_length, -1)
        y = y.reshape(num_samples, self.sequence_length, -1)
        
        return X, y
        
    def generate_validation_data(self, num_validation: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate validation dataset
        
        Args:
            num_validation (int): Number of validation samples
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Validation X and y
        """
        return self.generate_training_data(num_validation)
        
    def generate_step_response(
        self, 
        step_amplitude: float = 1.0, 
        step_time: int = None
    ) -> Dict[str, List[float]]:
        """
        Generate step response data
        
        Args:
            step_amplitude (float): Amplitude of step input
            step_time (int): Time when step occurs. Defaults to middle of sequence.
            
        Returns:
            Dict[str, List[float]]: Step response trajectory
        """
        if step_time is None:
            step_time = self.sequence_length // 2
            
        # Create step input
        controls = [0.0] * step_time + [step_amplitude] * (self.sequence_length - step_time)
        disturbances = [0.0] * self.sequence_length
        
        # Reset system
        self.system_model.reset()
        
        # Simulate
        results = self.system_model.simulate_sequence(controls, disturbances)
        
        return results
        
    def generate_sinusoidal_input(
        self, 
        amplitude: float = 1.0, 
        frequency: float = 0.1
    ) -> Dict[str, List[float]]:
        """
        Generate sinusoidal input response
        
        Args:
            amplitude (float): Amplitude of sinusoidal input
            frequency (float): Frequency of sinusoidal input
            
        Returns:
            Dict[str, List[float]]: Sinusoidal response trajectory
        """
        # Create sinusoidal input
        time_points = np.arange(self.sequence_length)
        controls = [amplitude * np.sin(2 * np.pi * frequency * t) for t in time_points]
        disturbances = [0.0] * self.sequence_length
        
        # Reset system
        self.system_model.reset()
        
        # Simulate
        results = self.system_model.simulate_sequence(controls, disturbances)
        
        return results
        
    def preprocess_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        normalize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Preprocess training data with scaling/normalization
        
        Args:
            X (np.ndarray): Input features
            y (np.ndarray): Target outputs
            normalize (bool): Whether to apply normalization
            
        Returns:
            Tuple: Preprocessed X, y, and scaler information
        """
        scaler_info = {}
        
        if normalize:
            # Flatten for scaling
            X_flat = X.reshape(-1, X.shape[-1])
            y_flat = y.reshape(-1, y.shape[-1])
            
            # Scale inputs
            control_scaler = StandardScaler()
            X_flat_scaled = X_flat.copy()
            X_flat_scaled[:, :2] = control_scaler.fit_transform(X_flat[:, :2])  # Control and disturbance
            
            # Scale outputs
            output_scaler = StandardScaler()
            y_flat_scaled = output_scaler.fit_transform(y_flat)
            
            # Reshape back
            X_processed = X_flat_scaled.reshape(X.shape)
            y_processed = y_flat_scaled.reshape(y.shape)
            
            scaler_info = {
                "control_scaler": control_scaler,
                "output_scaler": output_scaler
            }
        else:
            X_processed = X.copy()
            y_processed = y.copy()
            
        return X_processed, y_processed, scaler_info
        
    def generate_multiple_trajectories(self, num_trajectories: int) -> List[Dict[str, List[float]]]:
        """
        Generate multiple different trajectories
        
        Args:
            num_trajectories (int): Number of trajectories to generate
            
        Returns:
            List[Dict]: List of trajectory dictionaries
        """
        trajectories = []
        for _ in range(num_trajectories):
            trajectory = self.generate_single_trajectory()
            trajectories.append(trajectory)
        return trajectories
        
    def add_measurement_noise(
        self, 
        trajectory: Dict[str, List[float]], 
        noise_std: float = 0.1
    ) -> Dict[str, List[float]]:
        """
        Add measurement noise to trajectory outputs
        
        Args:
            trajectory (Dict): Clean trajectory
            noise_std (float): Standard deviation of noise
            
        Returns:
            Dict: Noisy trajectory
        """
        noisy_trajectory = trajectory.copy()
        
        # Add noise to outputs
        y_noise = np.random.normal(0, noise_std, len(trajectory["y"]))
        z_noise = np.random.normal(0, noise_std, len(trajectory["z"]))
        
        noisy_trajectory["y"] = [y + n for y, n in zip(trajectory["y"], y_noise)]
        noisy_trajectory["z"] = [z + n for z, n in zip(trajectory["z"], z_noise)]
        
        return noisy_trajectory
        
    def export_dataset(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        dataset_name: str,
        save_path: str = "./data/"
    ) -> Dict[str, Any]:
        """
        Export dataset with metadata
        
        Args:
            X (np.ndarray): Input features
            y (np.ndarray): Target outputs
            dataset_name (str): Name for the dataset
            save_path (str): Directory to save data
            
        Returns:
            Dict[str, Any]: Dataset metadata
        """
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # Save arrays
        np.save(os.path.join(save_path, f"{dataset_name}_X.npy"), X)
        np.save(os.path.join(save_path, f"{dataset_name}_y.npy"), y)
        
        # Create metadata
        metadata = {
            "dataset_info": {
                "name": dataset_name,
                "num_samples": X.shape[0],
                "sequence_length": X.shape[1],
                "input_features": X.shape[2],
                "output_features": y.shape[2]
            },
            "generation_params": self.get_config()
        }
        
        # Save metadata
        with open(os.path.join(save_path, f"{dataset_name}_metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
            
        return metadata
