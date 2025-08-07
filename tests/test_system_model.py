"""
Comprehensive test suite for SystemModel class
Following TDD principles with mathematical validation
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from system_model import SystemModel


class TestSystemModel:
    """Test suite for SystemModel class with comprehensive mathematical validation"""

    def test_initialization_default(self):
        """Test default initialization of SystemModel"""
        model = SystemModel()
        assert model.get_state() == {"y": [0.0, 0.0], "z": [0.0]}
        assert model.get_current_time() == 0

    def test_initialization_custom(self):
        """Test custom initialization with specified initial conditions"""
        initial_y = [1.0, 2.0]
        initial_z = [3.0]
        model = SystemModel(initial_y=initial_y, initial_z=initial_z)
        assert model.get_state() == {"y": [1.0, 2.0], "z": [3.0]}

    def test_initialization_validation(self):
        """Test validation of initial conditions"""
        with pytest.raises(ValueError):
            SystemModel(initial_y=[1.0])  # Wrong length
        
        with pytest.raises(ValueError):
            SystemModel(initial_y=[1.0, 2.0, 3.0])  # Wrong length
        
        with pytest.raises(ValueError):
            SystemModel(initial_z=[])  # Wrong length

    def test_step_function_first_step(self):
        """Test first step calculation with mathematical validation"""
        model = SystemModel()
        control_input = 1.0
        disturbance = 0.5
        
        y_new, z_new = model.step(control_input, disturbance)
        
        # Expected calculations for first step (t=0):
        # y(1) = y(0) + 0.01 * y(-1) + 8 * x(0) - 0.3 * x(-1) + 0.1 * z(0)
        # y(1) = 0 + 0.01 * 0 + 8 * 1.0 - 0.3 * 0 + 0.1 * 0 = 8.0
        # z(1) = z(0) + 2 * x(0) + 0.11 = 0 + 2 * 1.0 + 0.11 = 2.11
        
        assert abs(y_new - 8.0) < 1e-10
        assert abs(z_new - 2.11) < 1e-10

    def test_step_function_second_step(self):
        """Test second step calculation with state history"""
        model = SystemModel()
        
        # First step
        model.step(1.0, 0.5)
        
        # Second step
        y_new, z_new = model.step(2.0, 1.0)
        
        # Expected calculations for second step (t=1):
        # y(2) = y(1) + 0.01 * y(0) + 8 * x(1) - 0.3 * x(0) + 0.1 * z(1)
        # y(2) = 8.0 + 0.01 * 0 + 8 * 2.0 - 0.3 * 1.0 + 0.1 * 2.11
        # y(2) = 8.0 + 0 + 16.0 - 0.3 + 0.211 = 23.911
        
        # z(2) = z(1) + 2 * x(1) + 0.11 = 2.11 + 2 * 2.0 + 0.11 = 6.22
        
        assert abs(y_new - 23.911) < 1e-10
        assert abs(z_new - 6.22) < 1e-10

    def test_state_tracking(self):
        """Test that state is properly tracked through multiple steps"""
        model = SystemModel()
        
        # Perform multiple steps
        control_inputs = [1.0, 2.0, 1.5]
        disturbances = [0.5, 1.0, 0.8]
        
        for u, d in zip(control_inputs, disturbances):
            model.step(u, d)
        
        state = model.get_state()
        
        # Verify state structure
        assert len(state["y"]) == 2  # Current and previous y
        assert len(state["z"]) == 1  # Current z
        assert model.get_current_time() == 3

    def test_simulate_sequence(self):
        """Test simulation of control sequence"""
        model = SystemModel()
        
        control_inputs = [1.0, 2.0, 1.5, 3.0]
        disturbances = [0.5, 1.0, 0.8, 1.2]
        
        results = model.simulate_sequence(control_inputs, disturbances)
        
        # Verify results structure
        assert len(results["time"]) == len(control_inputs)
        assert len(results["y"]) == len(control_inputs)
        assert len(results["z"]) == len(control_inputs)
        assert len(results["control"]) == len(control_inputs)
        assert len(results["disturbance"]) == len(control_inputs)
        
        # Verify mathematical consistency with manual calculation
        # First step should match test_step_function_first_step
        assert abs(results["y"][0] - 8.0) < 1e-10
        assert abs(results["z"][0] - 2.11) < 1e-10

    def test_simulate_mismatched_lengths(self):
        """Test that simulation raises error for mismatched input lengths"""
        model = SystemModel()
        
        with pytest.raises(ValueError):
            model.simulate_sequence([1.0, 2.0], [0.5])

    def test_get_state_vector(self):
        """Test state vector generation"""
        model = SystemModel(initial_y=[1.0, 2.0], initial_z=[3.0])
        
        state_vector = model.get_state_vector()
        expected = np.array([1.0, 2.0, 3.0])  # [y_current, y_previous, z_current]
        
        np.testing.assert_array_almost_equal(state_vector, expected)

    def test_reset_functionality(self):
        """Test reset functionality"""
        model = SystemModel()
        
        # Perform some steps
        model.step(1.0, 0.5)
        model.step(2.0, 1.0)
        
        # Reset to new initial conditions
        new_y = [5.0, 6.0]
        new_z = [7.0]
        model.reset(initial_y=new_y, initial_z=new_z)
        
        assert model.get_state() == {"y": new_y, "z": new_z}
        assert model.get_current_time() == 0

    def test_mathematical_precision(self):
        """Test mathematical precision and numerical stability"""
        model = SystemModel()
        
        # Test with very small inputs
        y, z = model.step(1e-6, 1e-6)
        assert np.isfinite(y) and np.isfinite(z)
        
        # Test with large inputs
        model.reset()
        y, z = model.step(1e6, 1e6)
        assert np.isfinite(y) and np.isfinite(z)

    def test_negative_inputs(self):
        """Test behavior with negative control inputs and disturbances"""
        model = SystemModel()
        
        y, z = model.step(-1.0, -0.5)
        
        # Expected: y(1) = 0 + 0.01*0 + 8*(-1.0) - 0.3*0 + 0.1*0 = -8.0
        # Expected: z(1) = 0 + 2*(-1.0) + 0.11 = -1.89
        
        assert abs(y - (-8.0)) < 1e-10
        assert abs(z - (-1.89)) < 1e-10

    def test_zero_inputs(self):
        """Test behavior with zero inputs"""
        model = SystemModel()
        
        y, z = model.step(0.0, 0.0)
        
        # Expected: y(1) = 0 + 0.01*0 + 8*0 - 0.3*0 + 0.1*0 = 0.0
        # Expected: z(1) = 0 + 2*0 + 0.11 = 0.11
        
        assert abs(y - 0.0) < 1e-10
        assert abs(z - 0.11) < 1e-10

    def test_extended_simulation(self):
        """Test extended simulation for stability"""
        model = SystemModel()
        
        # Run 100 steps with constant inputs
        control_inputs = [1.0] * 100
        disturbances = [0.1] * 100
        
        results = model.simulate_sequence(control_inputs, disturbances)
        
        # Check that all values are finite
        assert all(np.isfinite(y) for y in results["y"])
        assert all(np.isfinite(z) for z in results["z"])
        
        # Verify final time
        assert model.get_current_time() == 100

    def test_complex_scenario(self):
        """Test a complex scenario with varying inputs"""
        model = SystemModel(initial_y=[1.5, -0.5], initial_z=[2.0])
        
        # Sinusoidal control input
        time_steps = 20
        control_inputs = [np.sin(2 * np.pi * t / 10) for t in range(time_steps)]
        disturbances = [0.1 * np.cos(2 * np.pi * t / 5) for t in range(time_steps)]
        
        results = model.simulate_sequence(control_inputs, disturbances)
        
        # Verify all outputs are finite and reasonable
        assert all(np.isfinite(y) for y in results["y"])
        assert all(np.isfinite(z) for z in results["z"])
        assert len(results["y"]) == time_steps
