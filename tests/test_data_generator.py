"""
Comprehensive test suite for DataGenerator class
Following TDD principles for training data generation
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_generator import DataGenerator
from system_model import SystemModel


class TestDataGenerator:
    """Test suite for DataGenerator class with comprehensive validation"""

    def test_initialization_default(self):
        """Test default initialization of DataGenerator"""
        generator = DataGenerator()
        assert generator.system_model is not None
        assert generator.get_config()["num_samples"] == 1000
        assert generator.get_config()["sequence_length"] == 50

    def test_initialization_custom(self):
        """Test custom initialization with specified parameters"""
        custom_model = SystemModel(initial_y=[1.0, 2.0], initial_z=[3.0])
        generator = DataGenerator(
            system_model=custom_model,
            num_samples=500,
            sequence_length=25,
            control_range=(-2.0, 2.0),
            disturbance_range=(-1.0, 1.0)
        )
        
        config = generator.get_config()
        assert config["num_samples"] == 500
        assert config["sequence_length"] == 25
        assert config["control_range"] == (-2.0, 2.0)
        assert config["disturbance_range"] == (-1.0, 1.0)

    def test_generate_random_sequence(self):
        """Test generation of random control sequences"""
        generator = DataGenerator(num_samples=100, sequence_length=10)
        
        controls, disturbances = generator.generate_random_sequence()
        
        assert len(controls) == 10
        assert len(disturbances) == 10
        assert all(isinstance(c, float) for c in controls)
        assert all(isinstance(d, float) for d in disturbances)
        
        # Check ranges
        config = generator.get_config()
        assert all(config["control_range"][0] <= c <= config["control_range"][1] for c in controls)
        assert all(config["disturbance_range"][0] <= d <= config["disturbance_range"][1] for d in disturbances)

    def test_generate_single_trajectory(self):
        """Test generation of single system trajectory"""
        generator = DataGenerator(num_samples=100, sequence_length=5)
        
        trajectory = generator.generate_single_trajectory()
        
        # Check trajectory structure
        required_keys = ["time", "control", "disturbance", "y", "z", "state_vectors"]
        assert all(key in trajectory for key in required_keys)
        
        # Check lengths
        assert len(trajectory["time"]) == 5
        assert len(trajectory["control"]) == 5
        assert len(trajectory["disturbance"]) == 5
        assert len(trajectory["y"]) == 5
        assert len(trajectory["z"]) == 5
        assert len(trajectory["state_vectors"]) == 5
        
        # Check state vector dimensions
        assert all(len(state) == 3 for state in trajectory["state_vectors"])

    def test_generate_training_data(self):
        """Test generation of training dataset"""
        generator = DataGenerator(num_samples=10, sequence_length=5)
        
        X, y = generator.generate_training_data()
        
        # Check shapes
        assert X.shape == (10, 5, 5)  # (samples, sequence_length, features)
        assert y.shape == (10, 5, 2)  # (samples, sequence_length, outputs)
        
        # Check data types
        assert X.dtype == np.float32
        assert y.dtype == np.float32
        
        # Check that all values are finite
        assert np.all(np.isfinite(X))
        assert np.all(np.isfinite(y))

    def test_generate_validation_data(self):
        """Test generation of validation dataset"""
        generator = DataGenerator(num_samples=100, sequence_length=10)
        
        X_val, y_val = generator.generate_validation_data(num_validation=20)
        
        # Check shapes
        assert X_val.shape == (20, 10, 5)
        assert y_val.shape == (20, 10, 2)
        
        # Check data types
        assert X_val.dtype == np.float32
        assert y_val.dtype == np.float32

    def test_step_response_generation(self):
        """Test generation of step response data"""
        generator = DataGenerator(num_samples=100, sequence_length=20)
        
        trajectory = generator.generate_step_response(step_amplitude=1.0, step_time=10)
        
        # Check structure
        assert "control" in trajectory
        assert "y" in trajectory
        assert len(trajectory["control"]) == 20
        assert len(trajectory["y"]) == 20
        
        # Check step characteristics
        controls = trajectory["control"]
        assert all(c == 0.0 for c in controls[:10])  # Before step
        assert all(c == 1.0 for c in controls[10:])  # After step

    def test_sinusoidal_input_generation(self):
        """Test generation of sinusoidal input data"""
        generator = DataGenerator(num_samples=100, sequence_length=20)
        
        trajectory = generator.generate_sinusoidal_input(amplitude=2.0, frequency=0.1)
        
        # Check structure
        assert "control" in trajectory
        assert "y" in trajectory
        assert len(trajectory["control"]) == 20
        
        # Check sinusoidal characteristics
        controls = trajectory["control"]
        assert abs(max(controls)) <= 2.0
        assert abs(min(controls)) <= 2.0

    def test_data_preprocessing(self):
        """Test data preprocessing functionality"""
        generator = DataGenerator(num_samples=50, sequence_length=10)
        
        # Generate raw data
        X, y = generator.generate_training_data()
        
        # Apply preprocessing
        X_processed, y_processed, scaler_info = generator.preprocess_data(X, y)
        
        # Check that scaling was applied
        assert "control_scaler" in scaler_info
        assert "output_scaler" in scaler_info
        
        # Check shapes preserved
        assert X_processed.shape == X.shape
        assert y_processed.shape == y.shape

    def test_data_normalization(self):
        """Test that normalized data has expected properties"""
        generator = DataGenerator(num_samples=100, sequence_length=20)
        
        X, y = generator.generate_training_data()
        X_norm, y_norm, _ = generator.preprocess_data(X, y, normalize=True)
        
        # Check normalization for control inputs (should be roughly [-1, 1])
        control_data = X_norm[:, :, 0]  # Control input column
        assert np.abs(np.mean(control_data)) < 0.1  # Mean near zero
        assert 0.8 < np.std(control_data) < 1.2    # Std near 1

    def test_multiple_sequence_generation(self):
        """Test generation of multiple different sequences"""
        generator = DataGenerator(num_samples=100, sequence_length=10)
        
        trajectories = generator.generate_multiple_trajectories(num_trajectories=5)
        
        assert len(trajectories) == 5
        
        # Check that trajectories are different
        controls = [traj["control"] for traj in trajectories]
        assert not all(np.array_equal(controls[0], c) for c in controls[1:])

    def test_noise_addition(self):
        """Test addition of measurement noise"""
        generator = DataGenerator(num_samples=100, sequence_length=10)
        
        # Generate clean trajectory
        clean_traj = generator.generate_single_trajectory()
        
        # Add noise
        noisy_traj = generator.add_measurement_noise(clean_traj, noise_std=0.1)
        
        # Check that noise was added
        assert not np.array_equal(clean_traj["y"], noisy_traj["y"])
        assert not np.array_equal(clean_traj["z"], noisy_traj["z"])
        
        # Check that noise is reasonable
        y_diff = np.array(noisy_traj["y"]) - np.array(clean_traj["y"])
        assert np.std(y_diff) > 0.05  # Some noise added
        assert np.std(y_diff) < 0.2   # Not too much noise

    def test_data_consistency(self):
        """Test that generated data is mathematically consistent"""
        generator = DataGenerator(num_samples=50, sequence_length=5)
        
        trajectory = generator.generate_single_trajectory()
        
        # Verify against system model
        model = SystemModel()
        controls = trajectory["control"]
        disturbances = trajectory["disturbance"]
        
        # Simulate with same inputs
        results = model.simulate_sequence(controls, disturbances)
        
        # Should match (within numerical precision)
        np.testing.assert_array_almost_equal(
            trajectory["y"], results["y"], decimal=10
        )
        np.testing.assert_array_almost_equal(
            trajectory["z"], results["z"], decimal=10
        )

    def test_edge_cases(self):
        """Test edge cases and error handling"""
        generator = DataGenerator(num_samples=10, sequence_length=5)
        
        # Test empty sequence
        with pytest.raises(ValueError):
            generator.generate_training_data(num_samples=0)
        
        # Test invalid sequence length
        with pytest.raises(ValueError):
            DataGenerator(sequence_length=0)
        
        # Test invalid ranges
        with pytest.raises(ValueError):
            DataGenerator(control_range=(2.0, 1.0))  # Invalid range

    def test_random_seed_reproducibility(self):
        """Test that random seed produces reproducible results"""
        # Generate data with same seed
        generator1 = DataGenerator(num_samples=10, sequence_length=5, random_seed=42)
        generator2 = DataGenerator(num_samples=10, sequence_length=5, random_seed=42)
        
        X1, y1 = generator1.generate_training_data()
        X2, y2 = generator2.generate_training_data()
        
        # Should be identical
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_data_export_import(self):
        """Test data export and import functionality"""
        generator = DataGenerator(num_samples=10, sequence_length=5)
        
        # Generate and export data
        X, y = generator.generate_training_data()
        metadata = generator.export_dataset(X, y, "test_dataset")
        
        # Check metadata
        assert "dataset_info" in metadata
        assert "generation_params" in metadata
        assert metadata["dataset_info"]["num_samples"] == 10
        assert metadata["dataset_info"]["sequence_length"] == 5
