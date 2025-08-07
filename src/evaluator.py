"""
Modelio vertinimo modulis

Šis modulis implementuoja modelio performance vertinimo funkcionalumą.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from .system_model import SystemModel
from .neural_controller import ControllerNetwork
from .data_generator import DataGenerator

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Modelio vertinimo ir analizės klasė
    """
    
    def __init__(self, controller: ControllerNetwork):
        """
        Inicializuoja evaluatorių
        
        Args:
            controller: Išmokytas ControllerNetwork objektas
        """
        self.controller = controller
        self.evaluation_results = {}
        
        logger.info("ModelEvaluator inicializuotas")
    
    def evaluate_basic_metrics(self, 
                              X_test: np.ndarray, 
                              y_test: np.ndarray) -> Dict[str, float]:
        """
        Apskaičiuoja pagrindines metrikos
        
        Args:
            X_test: Test duomenų įėjimai
            y_test: Test duomenų tikri išėjimai
            
        Returns:
            Žodynas su metrikomis
        """
        # Prognozuojame
        y_pred = self.controller.predict(X_test)
        
        # Flatten arrays for metrics calculation
        y_test_flat = y_test.flatten()
        y_pred_flat = y_pred.flatten()
        
        # Apskaičiuojame metrikos
        metrics = {
            'mse': mean_squared_error(y_test_flat, y_pred_flat),
            'rmse': np.sqrt(mean_squared_error(y_test_flat, y_pred_flat)),
            'mae': mean_absolute_error(y_test_flat, y_pred_flat),
            'r2': r2_score(y_test_flat, y_pred_flat),
            'mape': self._calculate_mape(y_test_flat, y_pred_flat)
        }
        
        self.evaluation_results['basic_metrics'] = metrics
        logger.info(f"Pagrindinės metrikos: {metrics}")
        
        return metrics
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Apskaičiuoja Mean Absolute Percentage Error
        """
        mask = y_true != 0
        if not mask.any():
            return np.inf
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def evaluate_control_performance(self, 
                                   scenarios: Dict,
                                   scaler_X: Optional[object] = None,
                                   scaler_y: Optional[object] = None) -> Dict[str, Dict]:
        """
        Vertina kontrolės performance su scenarijais
        
        Args:
            scenarios: Validacijos scenarijai iš DataGenerator
            scaler_X: X duomenų scaler (jei naudotas)
            scaler_y: y duomenų scaler (jei naudotas)
            
        Returns:
            Kontrolės performance rezultatai
        """
        control_results = {}
        
        for scenario_name, scenario_data in scenarios.items():
            logger.info(f"Vertinamas scenarijus: {scenario_name}")
            
            y_setpoints = scenario_data['y_setpoints']
            results = self._evaluate_single_scenario(
                y_setpoints, scenario_name, scaler_X, scaler_y
            )
            
            control_results[scenario_name] = results
        
        self.evaluation_results['control_performance'] = control_results
        return control_results
    
    def _evaluate_single_scenario(self, 
                                 y_setpoints: List[float],
                                 scenario_name: str,
                                 scaler_X: Optional[object] = None,
                                 scaler_y: Optional[object] = None) -> Dict:
        """
        Vertina vieną kontrolės scenarijų
        """
        # Inicializuojame sistemą
        system = SystemModel()
        
        # Saugome rezultatus
        y_actual = []
        x_control = []
        z_values = []
        tracking_errors = []
        
        for i, y_target in enumerate(y_setpoints):
            # Gauname sistemos būseną
            state = system.get_state_vector()
            
            # Pridedame target į būseną
            state_with_target = np.append(state, y_target)
            
            # Normalizuojame jei reikia
            if scaler_X is not None:
                state_with_target = scaler_X.transform(state_with_target.reshape(1, -1))
                state_with_target = state_with_target.flatten()
            
            # Prognozuojame kontrolės signalą
            x_pred = self.controller.predict_single(state_with_target)
            
            # Denormalizuojame jei reikia
            if scaler_y is not None:
                x_pred = scaler_y.inverse_transform([[x_pred]])[0, 0]
            
            # Atliekame sistemos žingsnį
            y_current, z_current = system.step(x_pred)
            
            # Saugome rezultatus
            y_actual.append(y_current)
            x_control.append(x_pred)
            z_values.append(z_current)
            tracking_errors.append(abs(y_target - y_current))
        
        # Apskaičiuojame performance metrikos
        results = self._calculate_control_metrics(
            y_setpoints, y_actual, x_control, tracking_errors
        )
        
        results.update({
            'y_setpoints': y_setpoints,
            'y_actual': y_actual,
            'x_control': x_control,
            'z_values': z_values,
            'tracking_errors': tracking_errors
        })
        
        return results
    
    def _calculate_control_metrics(self, 
                                  y_setpoints: List[float], 
                                  y_actual: List[float],
                                  x_control: List[float],
                                  tracking_errors: List[float]) -> Dict[str, float]:
        """
        Apskaičiuoja kontrolės metrikos
        """
        # Konvertuojame į numpy arrays
        y_set = np.array(y_setpoints)
        y_act = np.array(y_actual)
        x_ctrl = np.array(x_control)
        errors = np.array(tracking_errors)
        
        # Pagrindinės metrikos
        mean_error = np.mean(errors)
        max_error = np.max(errors)
        steady_state_error = np.mean(errors[-50:]) if len(errors) >= 50 else mean_error
        
        # Overshoot analizė
        overshoot_info = self._analyze_overshoot(y_set, y_act)
        
        # Settling time analizė
        settling_time_info = self._analyze_settling_time(y_set, y_act, errors)
        
        # Control effort
        control_effort = np.sqrt(np.mean(x_ctrl**2))  # RMS
        control_variation = np.std(x_ctrl)
        
        # Stabilumo indikatoriai
        stability_info = self._analyze_stability(y_act, x_ctrl)
        
        metrics = {
            'mean_tracking_error': mean_error,
            'max_tracking_error': max_error,
            'steady_state_error': steady_state_error,
            'control_effort_rms': control_effort,
            'control_variation': control_variation,
            **overshoot_info,
            **settling_time_info,
            **stability_info
        }
        
        return metrics
    
    def _analyze_overshoot(self, y_setpoints: np.ndarray, y_actual: np.ndarray) -> Dict[str, float]:
        """
        Analizuoja overshoot po step changes
        """
        # Raskite step changes
        step_changes = np.where(np.diff(y_setpoints) != 0)[0] + 1
        
        if len(step_changes) == 0:
            return {'max_overshoot_percent': 0.0, 'avg_overshoot_percent': 0.0}
        
        overshoots = []
        
        for step_idx in step_changes:
            if step_idx + 50 < len(y_actual):  # Užtikrinti kad turime pakankamai duomenų
                old_setpoint = y_setpoints[step_idx - 1]
                new_setpoint = y_setpoints[step_idx]
                
                # Analizuojame atsaką po step
                response_window = y_actual[step_idx:step_idx + 50]
                
                if new_setpoint > old_setpoint:  # Teigiamas step
                    max_response = np.max(response_window)
                    overshoot = max(0, max_response - new_setpoint)
                else:  # Neigiamas step
                    min_response = np.min(response_window)
                    overshoot = max(0, new_setpoint - min_response)
                
                overshoot_percent = (overshoot / abs(new_setpoint - old_setpoint)) * 100
                overshoots.append(overshoot_percent)
        
        return {
            'max_overshoot_percent': np.max(overshoots) if overshoots else 0.0,
            'avg_overshoot_percent': np.mean(overshoots) if overshoots else 0.0
        }
    
    def _analyze_settling_time(self, 
                              y_setpoints: np.ndarray, 
                              y_actual: np.ndarray,
                              errors: np.ndarray,
                              tolerance: float = 0.1) -> Dict[str, float]:
        """
        Analizuoja settling time po step changes
        """
        step_changes = np.where(np.diff(y_setpoints) != 0)[0] + 1
        
        if len(step_changes) == 0:
            return {'avg_settling_time': 0.0, 'max_settling_time': 0.0}
        
        settling_times = []
        
        for step_idx in step_changes:
            if step_idx + 100 < len(errors):  # Užtikrinti kad turime pakankamai duomenų
                # Ieškome kada klaida tampa mažesnė už tolerance
                post_step_errors = errors[step_idx:]
                
                # Randame pirmą momentą kada klaida < tolerance ir lieka tokia
                for i in range(len(post_step_errors) - 10):
                    if all(post_step_errors[i:i+10] < tolerance):
                        settling_times.append(i)
                        break
                else:
                    settling_times.append(100)  # Max window
        
        return {
            'avg_settling_time': np.mean(settling_times) if settling_times else 0.0,
            'max_settling_time': np.max(settling_times) if settling_times else 0.0
        }
    
    def _analyze_stability(self, y_actual: np.ndarray, x_control: np.ndarray) -> Dict[str, float]:
        """
        Analizuoja sistemos stabilumą
        """
        # Signalų variacijos
        y_variation = np.std(y_actual[-100:]) if len(y_actual) >= 100 else np.std(y_actual)
        x_variation = np.std(x_control[-100:]) if len(x_control) >= 100 else np.std(x_control)
        
        # Osziliacijos detektavimas
        oscillation_metric = self._detect_oscillations(y_actual)
        
        return {
            'output_stability': 1.0 / (1.0 + y_variation),  # Higher is better
            'control_stability': 1.0 / (1.0 + x_variation),  # Higher is better  
            'oscillation_metric': oscillation_metric
        }
    
    def _detect_oscillations(self, signal: np.ndarray, window: int = 50) -> float:
        """
        Detektuoja osziliacijas signale
        """
        if len(signal) < window:
            return 0.0
        
        # Analizuojame paskutinį window
        recent_signal = signal[-window:]
        
        # Skaičiuojame zero crossings derivative
        diff_signal = np.diff(recent_signal)
        zero_crossings = np.sum(np.diff(np.sign(diff_signal)) != 0)
        
        # Normalizuojame pagal window size
        oscillation_metric = zero_crossings / window
        
        return oscillation_metric
    
    def generate_evaluation_report(self) -> str:
        """
        Generuoja evaluation ataskaitos tekstą
        
        Returns:
            Evaluation ataskaita
        """
        report = "=== MODEL EVALUATION REPORT ===\n\n"
        
        if 'basic_metrics' in self.evaluation_results:
            report += "BASIC METRICS:\n"
            metrics = self.evaluation_results['basic_metrics']
            for metric, value in metrics.items():
                report += f"  {metric.upper()}: {value:.6f}\n"
            report += "\n"
        
        if 'control_performance' in self.evaluation_results:
            report += "CONTROL PERFORMANCE:\n"
            for scenario, results in self.evaluation_results['control_performance'].items():
                report += f"\n  Scenario: {scenario}\n"
                report += f"    Mean tracking error: {results['mean_tracking_error']:.4f}\n"
                report += f"    Max tracking error: {results['max_tracking_error']:.4f}\n"
                report += f"    Steady state error: {results['steady_state_error']:.4f}\n"
                report += f"    Max overshoot: {results['max_overshoot_percent']:.2f}%\n"
                report += f"    Avg settling time: {results['avg_settling_time']:.1f} steps\n"
                report += f"    Control effort (RMS): {results['control_effort_rms']:.4f}\n"
                report += f"    Output stability: {results['output_stability']:.4f}\n"
        
        return report
    
    def save_evaluation_results(self, filepath: str) -> None:
        """
        Išsaugo evaluation rezultatus
        
        Args:
            filepath: Failo kelias
        """
        np.savez_compressed(filepath, **self.evaluation_results)
        logger.info(f"Evaluation rezultatai išsaugoti: {filepath}")


if __name__ == "__main__":
    # Testavimo kodas
    logging.basicConfig(level=logging.INFO)
    
    # Sukuriame test kontrolerį
    from .neural_controller import ControllerNetwork
    
    controller = ControllerNetwork(input_dim=6)
    controller.build_model()
    controller.compile_model()
    
    # Test duomenys
    X_test = np.random.randn(100, 6)
    y_test = np.random.randn(100, 1)
    
    # Sukuriame evaluatorių
    evaluator = ModelEvaluator(controller)
    
    # Test basic metrics
    metrics = evaluator.evaluate_basic_metrics(X_test, y_test)
    print("Basic metrics:", metrics)
