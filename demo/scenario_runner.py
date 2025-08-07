"""
Scenarijų paleidimo modulis

Šis modulis leidžia vykdyti iš anksto apibrėžtus valdymo scenarijus.
"""

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt
import argparse
import json
import logging

# Pridedame src path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from system_model import SystemModel
from neural_controller import ControllerNetwork
from real_time_controller import RealTimeController
from data_generator import DataGenerator
from trainer import ModelTrainer
from evaluator import ModelEvaluator
from visualizer import Visualizer

logger = logging.getLogger(__name__)


class ScenarioRunner:
    """
    Scenarijų paleidimo ir rezultatų valdymo klasė
    """
    
    def __init__(self, model_path=None, config_path=None):
        """
        Inicializuoja scenario runner
        
        Args:
            model_path: Kelias iki išmokyto modelio
            config_path: Kelias iki konfigūracijos failo
        """
        self.model_path = model_path
        self.config_path = config_path
        self.controller = None
        self.trainer = None
        self.evaluator = None
        self.visualizer = Visualizer()
        
        # Scenario rezultatai
        self.scenario_results = {}
        
        logger.info("ScenarioRunner inicializuotas")
    
    def load_model(self, model_path=None):
        """
        Įkelia išmokytą modelį
        
        Args:
            model_path: Kelias iki modelio (optional)
        """
        if model_path:
            self.model_path = model_path
        
        if not self.model_path:
            raise ValueError("Model path not specified")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Įkeliame modelį
        self.controller = ControllerNetwork()
        self.controller.load_model(self.model_path)
        
        # Įkeliame preprocessing artifacts jei yra
        model_dir = os.path.dirname(self.model_path)
        scaler_X_path = os.path.join(model_dir, 'scaler_X.pkl')
        scaler_y_path = os.path.join(model_dir, 'scaler_y.pkl')
        
        if os.path.exists(scaler_X_path) and os.path.exists(scaler_y_path):
            self.trainer = ModelTrainer()
            self.trainer.load_preprocessing_artifacts(model_dir)
            logger.info("Preprocessing artifacts loaded")
        
        # Sukuriame evaluatorių
        self.evaluator = ModelEvaluator(self.controller)
        
        logger.info(f"Model loaded successfully: {self.model_path}")
    
    def define_scenarios(self):
        """
        Apibrėžia standartinių scenarijų katalogą
        
        Returns:
            Dict su scenarijais
        """
        scenarios = {
            "demo_scenario": {
                "name": "Demo Scenario (y=5→7)",
                "description": "Pagrindinis demo scenarijus kaip užduotyje",
                "setpoints": [5.0] * 200 + [7.0] * 300,
                "step_duration": 0.1,
                "expected_performance": {
                    "max_error": 0.1,
                    "settling_time": 20,
                    "overshoot": 5.0
                }
            },
            
            "step_response": {
                "name": "Step Response Test",
                "description": "Testuoja atsaką į žingsninius pokyčius",
                "setpoints": [3.0] * 50 + [6.0] * 50 + [4.0] * 50 + [8.0] * 50,
                "step_duration": 0.2
            },
            
            "sine_tracking": {
                "name": "Sine Wave Tracking",
                "description": "Sinusoidės sekimas",
                "setpoints": [5.0 + 2.0 * np.sin(0.05 * i) for i in range(300)],
                "step_duration": 0.1
            },
            
            "ramp_response": {
                "name": "Ramp Response",
                "description": "Atsako į rampa signalą",
                "setpoints": list(np.linspace(3.0, 8.0, 200)) + [8.0] * 100,
                "step_duration": 0.1
            },
            
            "noise_robustness": {
                "name": "Noise Robustness Test",
                "description": "Testavimas su triukšmu",
                "setpoints": [5.0] * 100 + [7.0] * 100,
                "step_duration": 0.1,
                "add_noise": True,
                "noise_level": 0.05
            },
            
            "multi_step": {
                "name": "Multi-Step Response",
                "description": "Keleto žingsnių testas",
                "setpoints": [4.0] * 80 + [6.0] * 80 + [8.0] * 80 + [5.0] * 80 + [7.0] * 80,
                "step_duration": 0.1
            },
            
            "extreme_setpoints": {
                "name": "Extreme Setpoints",
                "description": "Ekstremalūs setpoint'ai",
                "setpoints": [1.0] * 50 + [9.0] * 50 + [0.5] * 50 + [9.5] * 50,
                "step_duration": 0.15
            },
            
            "stability_test": {
                "name": "Long-term Stability",
                "description": "Ilgalaikio stabilumo testas",
                "setpoints": [5.0] * 1000,
                "step_duration": 0.05
            }
        }
        
        return scenarios
    
    def run_scenario(self, scenario_name, scenario_config, verbose=True):
        """
        Vykdo vieną scenarijų
        
        Args:
            scenario_name: Scenarijaus pavadinimas
            scenario_config: Scenarijaus konfigūracija
            verbose: Ar rodyti progress
            
        Returns:
            Scenarijaus rezultatai
        """
        if not self.controller:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if verbose:
            print(f"\n=== Running Scenario: {scenario_config.get('name', scenario_name)} ===")
            print(f"Description: {scenario_config.get('description', 'N/A')}")
        
        setpoints = scenario_config['setpoints']
        step_duration = scenario_config.get('step_duration', 0.1)
        add_noise = scenario_config.get('add_noise', False)
        noise_level = scenario_config.get('noise_level', 0.0)
        
        # Sukuriame RealTimeController
        rt_controller = RealTimeController(
            controller=self.controller,
            control_frequency=1.0/step_duration
        )
        
        # Nustatome preprocessing jei yra
        if self.trainer and self.trainer.is_data_scaled:
            rt_controller.set_preprocessing_scalers(
                self.trainer.scaler_X, 
                self.trainer.scaler_y
            )
        
        if verbose:
            print(f"Running {len(setpoints)} steps with {step_duration}s duration each...")
        
        start_time = time.time()
        
        try:
            # Vykdome scenarijų
            results = rt_controller.run_scenario(setpoints, step_duration)
            
            # Pridedame triukšmą jei reikia
            if add_noise and noise_level > 0:
                noise = np.random.normal(0, noise_level, len(results['outputs']))
                results['outputs'] = [y + n for y, n in zip(results['outputs'], noise)]
            
            execution_time = time.time() - start_time
            
            # Apskaičiuojame performance metrics
            performance = self._calculate_scenario_performance(
                setpoints, results, scenario_config
            )
            
            # Suformuojame pilnus rezultatus
            full_results = {
                'scenario_name': scenario_name,
                'config': scenario_config,
                'execution_time': execution_time,
                'raw_results': results,
                'performance': performance,
                'success': self._evaluate_success(performance, scenario_config)
            }
            
            self.scenario_results[scenario_name] = full_results
            
            if verbose:
                print(f"✓ Scenario completed in {execution_time:.2f}s")
                self._print_performance_summary(performance)
            
            return full_results
        
        except Exception as e:
            logger.error(f"Scenario {scenario_name} failed: {e}")
            if verbose:
                print(f"✗ Scenario failed: {str(e)}")
            
            return {
                'scenario_name': scenario_name,
                'config': scenario_config,
                'success': False,
                'error': str(e)
            }
    
    def _calculate_scenario_performance(self, setpoints, results, config):
        """Apskaičiuoja scenarijaus performance metrikos"""
        if not results['outputs']:
            return {'error': 'No output data'}
        
        outputs = np.array(results['outputs'])
        setpoints_array = np.array(setpoints[:len(outputs)])
        errors = np.abs(setpoints_array - outputs)
        
        performance = {
            'mean_error': float(np.mean(errors)),
            'max_error': float(np.max(errors)),
            'std_error': float(np.std(errors)),
            'rmse': float(np.sqrt(np.mean(errors**2))),
            'final_error': float(errors[-1]) if len(errors) > 0 else 0.0,
            'steady_state_error': float(np.mean(errors[-20:])) if len(errors) >= 20 else float(np.mean(errors))
        }
        
        # Settling time analizė
        performance.update(self._analyze_settling_time(setpoints, outputs))
        
        # Overshoot analizė
        performance.update(self._analyze_overshoot(setpoints, outputs))
        
        # Control effort
        if results['controls']:
            controls = np.array(results['controls'])
            performance['control_effort_rms'] = float(np.sqrt(np.mean(controls**2)))
            performance['control_variation'] = float(np.std(controls))
        
        return performance
    
    def _analyze_settling_time(self, setpoints, outputs, tolerance=0.1):
        """Analizuoja settling time"""
        setpoints = np.array(setpoints[:len(outputs)])
        outputs = np.array(outputs)
        errors = np.abs(setpoints - outputs)
        
        # Randame step changes
        step_changes = np.where(np.abs(np.diff(setpoints)) > 0.1)[0] + 1
        
        if len(step_changes) == 0:
            return {'settling_time': 0.0}
        
        settling_times = []
        for step_idx in step_changes:
            if step_idx + 50 < len(errors):
                post_step_errors = errors[step_idx:]
                
                # Ieškome kada klaida stabilizuojasi
                for i in range(len(post_step_errors) - 10):
                    if all(post_step_errors[i:i+10] < tolerance):
                        settling_times.append(i)
                        break
                else:
                    settling_times.append(50)  # Max
        
        return {
            'settling_time': float(np.mean(settling_times)) if settling_times else 0.0,
            'max_settling_time': float(np.max(settling_times)) if settling_times else 0.0
        }
    
    def _analyze_overshoot(self, setpoints, outputs):
        """Analizuoja overshoot"""
        setpoints = np.array(setpoints[:len(outputs)])
        outputs = np.array(outputs)
        
        step_changes = np.where(np.abs(np.diff(setpoints)) > 0.1)[0] + 1
        
        if len(step_changes) == 0:
            return {'overshoot_percent': 0.0}
        
        overshoots = []
        for step_idx in step_changes:
            if step_idx + 30 < len(outputs):
                old_setpoint = setpoints[step_idx - 1]
                new_setpoint = setpoints[step_idx]
                response_window = outputs[step_idx:step_idx + 30]
                
                if new_setpoint > old_setpoint:
                    max_response = np.max(response_window)
                    overshoot = max(0, max_response - new_setpoint)
                else:
                    min_response = np.min(response_window)
                    overshoot = max(0, new_setpoint - min_response)
                
                if abs(new_setpoint - old_setpoint) > 0.1:
                    overshoot_percent = (overshoot / abs(new_setpoint - old_setpoint)) * 100
                    overshoots.append(overshoot_percent)
        
        return {
            'overshoot_percent': float(np.max(overshoots)) if overshoots else 0.0,
            'avg_overshoot_percent': float(np.mean(overshoots)) if overshoots else 0.0
        }
    
    def _evaluate_success(self, performance, config):
        """Vertina ar scenarijus sėkmingas"""
        expected = config.get('expected_performance', {})
        
        success_criteria = []
        
        # Tikrinti max error
        if 'max_error' in expected:
            success_criteria.append(performance['max_error'] <= expected['max_error'])
        
        # Tikrinti settling time
        if 'settling_time' in expected:
            success_criteria.append(performance.get('settling_time', 999) <= expected['settling_time'])
        
        # Tikrinti overshoot
        if 'overshoot' in expected:
            success_criteria.append(performance.get('overshoot_percent', 0) <= expected['overshoot'])
        
        # Jei nėra criteria, laikome sėkmingu jei nėra klaidos
        if not success_criteria:
            return 'error' not in performance
        
        return all(success_criteria)
    
    def _print_performance_summary(self, performance):
        """Spausdina performance santrauką"""
        print("Performance Summary:")
        print(f"  Mean Error: {performance['mean_error']:.4f}")
        print(f"  Max Error: {performance['max_error']:.4f}")
        print(f"  RMSE: {performance['rmse']:.4f}")
        print(f"  Steady State Error: {performance['steady_state_error']:.4f}")
        
        if 'settling_time' in performance:
            print(f"  Settling Time: {performance['settling_time']:.1f} steps")
        
        if 'overshoot_percent' in performance:
            print(f"  Max Overshoot: {performance['overshoot_percent']:.2f}%")
        
        if 'control_effort_rms' in performance:
            print(f"  Control Effort (RMS): {performance['control_effort_rms']:.4f}")
    
    def run_all_scenarios(self, scenario_names=None, save_results=True):
        """
        Vykdo visus arba pasirinktus scenarijus
        
        Args:
            scenario_names: Sąrašas scenarijų vardų (None = visi)
            save_results: Ar išsaugoti rezultatus
            
        Returns:
            Dict su visų scenarijų rezultatais
        """
        scenarios = self.define_scenarios()
        
        if scenario_names is None:
            scenario_names = list(scenarios.keys())
        
        print(f"\n=== Running {len(scenario_names)} scenarios ===")
        
        results_summary = {
            'total_scenarios': len(scenario_names),
            'successful': 0,
            'failed': 0,
            'results': {}
        }
        
        for i, scenario_name in enumerate(scenario_names, 1):
            if scenario_name not in scenarios:
                print(f"⚠ Scenario '{scenario_name}' not found. Skipping.")
                continue
            
            print(f"\n[{i}/{len(scenario_names)}] Running: {scenario_name}")
            
            scenario_config = scenarios[scenario_name]
            result = self.run_scenario(scenario_name, scenario_config, verbose=True)
            
            results_summary['results'][scenario_name] = result
            
            if result.get('success', False):
                results_summary['successful'] += 1
                print("✓ SUCCESS")
            else:
                results_summary['failed'] += 1
                print("✗ FAILED")
        
        # Spausdinti summary
        self._print_overall_summary(results_summary)
        
        # Išsaugoti rezultatus
        if save_results:
            self.save_results('scenario_results.json')
        
        return results_summary
    
    def _print_overall_summary(self, results_summary):
        """Spausdina bendrą rezultatų santrauką"""
        print(f"\n{'='*50}")
        print("OVERALL RESULTS SUMMARY")
        print(f"{'='*50}")
        print(f"Total scenarios run: {results_summary['total_scenarios']}")
        print(f"Successful: {results_summary['successful']}")
        print(f"Failed: {results_summary['failed']}")
        
        success_rate = (results_summary['successful'] / results_summary['total_scenarios']) * 100
        print(f"Success rate: {success_rate:.1f}%")
        
        print(f"\nDetailed Results:")
        for scenario_name, result in results_summary['results'].items():
            status = "✓" if result.get('success', False) else "✗"
            exec_time = result.get('execution_time', 0)
            print(f"  {status} {scenario_name}: {exec_time:.2f}s")
    
    def save_results(self, filepath):
        """
        Išsaugo rezultatus į failą
        
        Args:
            filepath: Failo kelias
        """
        try:
            # Konvertuojame numpy arrays į lists JSON serializacijai
            serializable_results = {}
            for scenario_name, result in self.scenario_results.items():
                serializable_result = result.copy()
                
                # Convert numpy arrays to lists
                if 'raw_results' in serializable_result:
                    raw = serializable_result['raw_results']
                    for key, value in raw.items():
                        if isinstance(value, np.ndarray):
                            raw[key] = value.tolist()
                        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.float64):
                            raw[key] = [float(x) for x in value]
                
                serializable_results[scenario_name] = serializable_result
            
            with open(filepath, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            
            print(f"Results saved to: {filepath}")
            logger.info(f"Results saved to: {filepath}")
            
        except Exception as e:
            print(f"Failed to save results: {e}")
            logger.error(f"Failed to save results: {e}")
    
    def generate_plots(self, scenario_names=None, save_plots=True):
        """
        Generuoja visų scenarijų grafikus
        
        Args:
            scenario_names: Scenarijų vardai (None = visi)
            save_plots: Ar išsaugoti grafikus
        """
        if not self.scenario_results:
            print("No scenario results available. Run scenarios first.")
            return
        
        if scenario_names is None:
            scenario_names = list(self.scenario_results.keys())
        
        print(f"Generating plots for {len(scenario_names)} scenarios...")
        
        for scenario_name in scenario_names:
            if scenario_name not in self.scenario_results:
                continue
            
            result = self.scenario_results[scenario_name]
            if not result.get('success', False):
                continue
            
            raw_results = result['raw_results']
            
            # Paruošiame duomenis visualizer
            scenario_data = {
                'y_setpoints': result['config']['setpoints'][:len(raw_results['outputs'])],
                'y_actual': raw_results['outputs'],
                'x_control': raw_results['controls'],
                'z_values': [0] * len(raw_results['outputs']),  # Placeholder
                'tracking_errors': [abs(s - o) for s, o in zip(
                    result['config']['setpoints'][:len(raw_results['outputs'])],
                    raw_results['outputs']
                )]
            }
            
            # Generuojame plot
            save_path = f"{scenario_name}_plot.png" if save_plots else None
            self.visualizer.plot_control_performance(
                scenario_data, 
                f"{scenario_name} - {result['config'].get('name', '')}", 
                save_path
            )
        
        if save_plots:
            print("Plots saved to current directory")


def main():
    """Pagrindinė CLI funkcija"""
    parser = argparse.ArgumentParser(description="Neural Control System Scenario Runner")
    parser.add_argument('--model', required=True, help='Path to trained model (.h5 file)')
    parser.add_argument('--scenarios', nargs='*', help='Specific scenarios to run (default: all)')
    parser.add_argument('--output', default='scenario_results.json', help='Output file for results')
    parser.add_argument('--plots', action='store_true', help='Generate plots')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    # Setup logging
    level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(level=level, format='%(asctime)s - %(levelname)s - %(message)s')
    
    try:
        # Sukuriame runner
        runner = ScenarioRunner()
        
        # Įkeliame modelį
        print(f"Loading model: {args.model}")
        runner.load_model(args.model)
        
        # Vykdome scenarijus
        results = runner.run_all_scenarios(
            scenario_names=args.scenarios,
            save_results=True
        )
        
        # Išsaugome rezultatus
        if args.output != 'scenario_results.json':
            runner.save_results(args.output)
        
        # Generuojame plots
        if args.plots:
            runner.generate_plots(scenario_names=args.scenarios)
        
        print(f"\n✓ All scenarios completed successfully!")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        logger.error(f"Main error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
