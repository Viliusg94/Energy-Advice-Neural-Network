"""
SystemModel class implementation

Mathematical model:
y(i) = y(i-1) + 0.01 * y(i-2) + 8 * x(i-1) - 0.3 * x(i-2) + 0.1 * z(i-1)
z(i) = z(i-1) + 2 * x(i-1) + 0.11

This module implements the discrete-time system model for the neural control system.
"""

import numpy as np
from typing import List, Dict, Union, Tuple


class SystemModel:
    """
    Discrete-time system model implementation
    
    This class implements the mathematical model of the system that the neural 
    network controller will learn to control.
    
    Mathematical equations:
    y(i) = y(i-1) + 0.01 * y(i-2) + 8 * x(i-1) - 0.3 * x(i-2) + 0.1 * z(i-1)
    z(i) = z(i-1) + 2 * x(i-1) + 0.11
    """
    
    def __init__(self, initial_y: List[float] = None, initial_z: List[float] = None):
        """
        Initialize the system model
        
        Args:
            initial_y (List[float]): Initial values [y_current, y_previous]. Defaults to [0.0, 0.0].
            initial_z (List[float]): Initial values [z_current]. Defaults to [0.0].
        """
        if initial_y is None:
            initial_y = [0.0, 0.0]
        if initial_z is None:
            initial_z = [0.0]
            
        # Validate initial conditions
        if len(initial_y) != 2:
            raise ValueError("initial_y must have exactly 2 elements [y_current, y_previous]")
        if len(initial_z) != 1:
            raise ValueError("initial_z must have exactly 1 element [z_current]")
        
        # System coefficients (from mathematical model)
        self.y_coeff = 0.01
        self.x_coeff = 8.0
        self.x_coeff_prev = 0.3  # Positive value since we subtract it in formula
        self.z_coeff = 0.1
        self.z_drift = 0.11
        
        # Initialize system state
        self.reset(initial_y, initial_z)
        
    def reset(self, initial_y: List[float] = None, initial_z: List[float] = None) -> None:
        """
        Reset the system to initial conditions
        
        Args:
            initial_y (List[float]): Initial values [y_current, y_previous]. Defaults to [0.0, 0.0].
            initial_z (List[float]): Initial values [z_current]. Defaults to [0.0].
        """
        if initial_y is None:
            initial_y = [0.0, 0.0]
        if initial_z is None:
            initial_z = [0.0]
            
        self.y_current = float(initial_y[0])
        self.y_previous = float(initial_y[1])
        self.z_current = float(initial_z[0])
        self.x_current = 0.0
        self.x_previous = 0.0
        self.time_step = 0
        
    def step(self, control_input: float, disturbance: float = 0.0) -> Tuple[float, float]:
        """
        Execute one time step of the system
        
        Implements:
        y(i) = y(i-1) + 0.01 * y(i-2) + 8 * x(i-1) - 0.3 * x(i-2) + 0.1 * z(i-1)
        z(i) = z(i-1) + 2 * x(i-1) + 0.11
        
        Note: x(i-1) refers to the current control_input, x(i-2) to the previous one
        
        Args:
            control_input (float): Control input x(i-1) for this time step
            disturbance (float): Disturbance input (not used in equations but tracked)
            
        Returns:
            Tuple[float, float]: New system outputs (y(i), z(i))
        """
        # Calculate new y(i) using CURRENT control_input as x(i-1) and stored x_current as x(i-2)
        y_new = (self.y_current + 
                self.y_coeff * self.y_previous + 
                self.x_coeff * control_input - 
                self.x_coeff_prev * self.x_current + 
                self.z_coeff * self.z_current)
        
        # Calculate new z(i) using CURRENT control_input as x(i-1)
        z_new = self.z_current + 2.0 * control_input + self.z_drift
        
        # Update state history AFTER calculations
        self.y_previous = self.y_current
        self.y_current = y_new
        self.x_previous = self.x_current
        self.x_current = float(control_input)
        self.z_current = z_new
        self.time_step += 1
        
        return y_new, z_new
        
    def simulate_sequence(self, control_inputs: List[float], disturbances: List[float]) -> Dict[str, List[float]]:
        """
        Simulate the system for a sequence of control inputs and disturbances
        
        Args:
            control_inputs (List[float]): Sequence of control inputs
            disturbances (List[float]): Sequence of disturbances
            
        Returns:
            Dict[str, List[float]]: Results dictionary with time, y, z, control, disturbance sequences
        """
        if len(control_inputs) != len(disturbances):
            raise ValueError("control_inputs and disturbances must have the same length")
            
        results = {
            "time": [],
            "y": [],
            "z": [],
            "control": [],
            "disturbance": []
        }
        
        for i, (u, d) in enumerate(zip(control_inputs, disturbances)):
            y_output, z_output = self.step(u, d)
            results["time"].append(i)
            results["y"].append(y_output)
            results["z"].append(z_output)
            results["control"].append(u)
            results["disturbance"].append(d)
            
        return results
        
    def get_state(self) -> Dict[str, List[float]]:
        """
        Get current system state
        
        Returns:
            Dict[str, List[float]]: Dictionary containing current state
        """
        return {
            "y": [self.y_current, self.y_previous],
            "z": [self.z_current]
        }
        
    def get_current_time(self) -> int:
        """
        Get current time step
        
        Returns:
            int: Current time step
        """
        return self.time_step
        
    def get_state_vector(self) -> np.ndarray:
        """
        Get current system state as numpy array
        
        Returns:
            np.ndarray: State vector [y_current, y_previous, z_current]
        """
        return np.array([self.y_current, self.y_previous, self.z_current])
        
    def get_state_array(self) -> np.ndarray:
        """
        Get current system state as numpy array (legacy method)
        
        Returns:
            np.ndarray: State vector [y(i-1), y(i-2), x(i-1), x(i-2), z(i-1)]
        """
        return np.array([
            self.y_current,     # y(i-1)
            self.y_previous,    # y(i-2)
            self.x_current,     # x(i-1)
            self.x_previous,    # x(i-2)
            self.z_current      # z(i-1)
        ])
        
    def predict_next_output(self, x_next: float) -> float:
        """
        Predict next output without updating system state
        
        Args:
            x_next (float): Next control input
            
        Returns:
            float: Predicted next output y(i+1)
        """
        # Calculate what y(i+1) would be without changing state
        y_next = (self.y_current + 
                 self.y_coeff * self.y_previous + 
                 self.x_coeff * self.x_current - 
                 self.x_coeff_prev * self.x_previous + 
                 self.z_coeff * self.z_current)
        
        return y_next
        
    def get_system_info(self) -> Dict[str, Union[float, str]]:
        """
        Get information about the system model
        
        Returns:
            Dict: System information including coefficients and description
        """
        return {
            'model_type': 'discrete_time_system',
            'y_coefficient': self.y_coeff,
            'x_coefficient': self.x_coeff,
            'x_previous_coefficient': self.x_coeff_prev,
            'z_coefficient': self.z_coeff,
            'z_drift': self.z_drift,
            'equation_y': 'y(i) = y(i-1) + 0.01*y(i-2) + 8*x(i-1) - 0.3*x(i-2) + 0.1*z(i-1)',
            'equation_z': 'z(i) = z(i-1) + 2*x(i-1) + 0.11'
        }
