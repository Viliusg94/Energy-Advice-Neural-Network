"""
Realaus laiko valdymo sistemos modulis

Šis modulis implementuoja realaus laiko kontrolės sistemą naudojant išmokytą neurono tinklą.
"""

import numpy as np
import time
import threading
import logging
from typing import Dict, List, Optional, Callable, Any
from queue import Queue
import json

from .system_model import SystemModel
from .neural_controller import ControllerNetwork

logger = logging.getLogger(__name__)


class RealTimeController:
    """
    Realaus laiko valdymo sistemos klasė
    """
    
    def __init__(self, 
                 controller: ControllerNetwork,
                 system_model: Optional[SystemModel] = None,
                 control_frequency: float = 10.0,  # Hz
                 safety_limits: Optional[Dict[str, float]] = None):
        """
        Inicializuoja realaus laiko kontrolerį
        
        Args:
            controller: Išmokytas ControllerNetwork
            system_model: Sistemos modelis (simuliacijai)
            control_frequency: Kontrolės dažnis Hz
            safety_limits: Saugumo apribojimai
        """
        self.controller = controller
        self.system_model = system_model or SystemModel()
        self.control_frequency = control_frequency
        self.control_period = 1.0 / control_frequency
        
        # Saugumo apribojimai
        self.safety_limits = safety_limits or {
            'x_min': -5.0,
            'x_max': 5.0,
            'y_min': -10.0,
            'y_max': 20.0,
            'max_error': 10.0,
            'max_control_change': 2.0
        }
        
        # Būsenos valdymas
        self.is_running = False
        self.is_paused = False
        self.current_setpoint = 5.0
        self.previous_control = 0.0
        
        # Duomenų saugojimas
        self.data_log = {
            'timestamps': [],
            'setpoints': [],
            'outputs': [],
            'controls': [],
            'errors': [],
            'z_values': []
        }
        
        # Event handling
        self.data_queue = Queue()
        self.setpoint_queue = Queue()
        self.event_callbacks = {}
        
        # Preprocessing (jei naudojamas)
        self.scaler_X = None
        self.scaler_y = None
        
        logger.info(f"RealTimeController inicializuotas su {control_frequency} Hz")
    
    def set_preprocessing_scalers(self, scaler_X: Any, scaler_y: Any) -> None:
        """
        Nustato duomenų normalizacijos objektus
        
        Args:
            scaler_X: Įėjimo duomenų scaler
            scaler_y: Išėjimo duomenų scaler
        """
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        logger.info("Preprocessing scalers nustatyti")
    
    def set_setpoint(self, new_setpoint: float) -> None:
        """
        Nustato naują setpoint reikšmę
        
        Args:
            new_setpoint: Nauja y setpoint reikšmė
        """
        # Patikrinti saugumo ribas
        if not (self.safety_limits['y_min'] <= new_setpoint <= self.safety_limits['y_max']):
            logger.warning(f"Setpoint {new_setpoint} viršija saugumo ribas!")
            return
        
        self.setpoint_queue.put(new_setpoint)
        logger.info(f"Naujas setpoint: {new_setpoint}")
    
    def _apply_safety_constraints(self, control_signal: float) -> float:
        """
        Taiko saugumo apribojimus kontrolės signalui
        
        Args:
            control_signal: Pradinis kontrolės signalas
            
        Returns:
            Saugus kontrolės signalas
        """
        # Ribojame kontrolės signalo reikšmę
        control_signal = np.clip(
            control_signal,
            self.safety_limits['x_min'],
            self.safety_limits['x_max']
        )
        
        # Ribojame kontrolės signalo pokytį
        max_change = self.safety_limits['max_control_change']
        control_change = control_signal - self.previous_control
        
        if abs(control_change) > max_change:
            control_signal = self.previous_control + np.sign(control_change) * max_change
            logger.warning(f"Kontrolės pokytis apribotas iki {max_change}")
        
        return control_signal
    
    def _compute_control_signal(self) -> float:
        """
        Apskaičiuoja kontrolės signalą naudojant neurono tinklą
        
        Returns:
            Kontrolės signalas
        """
        # Gauname sistemos būseną
        state = self.system_model.get_state_vector()
        
        # Pridedame setpoint
        state_with_target = np.append(state, self.current_setpoint)
        
        # Normalizuojame jei reikia
        if self.scaler_X is not None:
            state_with_target = self.scaler_X.transform(state_with_target.reshape(1, -1))
            state_with_target = state_with_target.flatten()
        
        # Prognozuojame kontrolės signalą
        control_signal = self.controller.predict_single(state_with_target)
        
        # Denormalizuojame jei reikia
        if self.scaler_y is not None:
            control_signal = self.scaler_y.inverse_transform([[control_signal]])[0, 0]
        
        # Taikome saugumo apribojimus
        control_signal = self._apply_safety_constraints(control_signal)
        
        return control_signal
    
    def _control_loop(self) -> None:
        """
        Pagrindinis kontrolės ciklas
        """
        logger.info("Kontrolės ciklas pradėtas")
        
        while self.is_running:
            if self.is_paused:
                time.sleep(0.1)
                continue
            
            loop_start_time = time.time()
            
            try:
                # Tikrinamos setpoint pakeitimas
                if not self.setpoint_queue.empty():
                    self.current_setpoint = self.setpoint_queue.get()
                
                # Apskaičiuojame kontrolės signalą
                control_signal = self._compute_control_signal()
                
                # Atliekame sistemos žingsnį
                y_output, z_value = self.system_model.step(control_signal)
                
                # Apskaičiuojame klaidą
                error = self.current_setpoint - y_output
                
                # Saugome duomenis
                current_time = time.time()
                self._log_data(current_time, y_output, control_signal, error, z_value)
                
                # Atnaujinamos previous control
                self.previous_control = control_signal
                
                # Patikrinama emergency conditions
                if abs(error) > self.safety_limits['max_error']:
                    logger.error(f"Didelė klaida: {error:.3f}. Kontrolė sustabdyta!")
                    self.emergency_stop()
                    break
                
                # Įvykių callback'ai
                self._trigger_callbacks('control_step', {
                    'timestamp': current_time,
                    'setpoint': self.current_setpoint,
                    'output': y_output,
                    'control': control_signal,
                    'error': error
                })
                
            except Exception as e:
                logger.error(f"Klaida kontrolės cikle: {e}")
                self.emergency_stop()
                break
            
            # Laukimo ciklo baigimo
            elapsed_time = time.time() - loop_start_time
            sleep_time = max(0, self.control_period - elapsed_time)
            
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                logger.warning(f"Kontrolės ciklas vėluoja {elapsed_time - self.control_period:.3f}s")
        
        logger.info("Kontrolės ciklas baigtas")
    
    def _log_data(self, timestamp: float, output: float, control: float, error: float, z_value: float) -> None:
        """
        Įrašo duomenis į log
        """
        self.data_log['timestamps'].append(timestamp)
        self.data_log['setpoints'].append(self.current_setpoint)
        self.data_log['outputs'].append(output)
        self.data_log['controls'].append(control)
        self.data_log['errors'].append(error)
        self.data_log['z_values'].append(z_value)
        
        # Duomenų queue real-time vizualizacijai
        data_point = {
            'timestamp': timestamp,
            'setpoint': self.current_setpoint,
            'output': output,
            'control': control,
            'error': error,
            'z_value': z_value
        }
        
        if not self.data_queue.full():
            self.data_queue.put(data_point)
    
    def start(self) -> None:
        """
        Pradeda kontrolės sistemą
        """
        if self.is_running:
            logger.warning("Kontrolės sistema jau veikia")
            return
        
        self.is_running = True
        self.is_paused = False
        
        # Iš naujo nustatome sistema
        self.system_model.reset()
        self.clear_data_log()
        
        # Pradedame kontrolės thread
        self.control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self.control_thread.start()
        
        logger.info("Realaus laiko kontrolė pradėta")
    
    def stop(self) -> None:
        """
        Sustabdo kontrolės sistemą
        """
        self.is_running = False
        
        if hasattr(self, 'control_thread') and self.control_thread.is_alive():
            self.control_thread.join(timeout=1.0)
        
        logger.info("Realaus laiko kontrolė sustabdyta")
    
    def pause(self) -> None:
        """
        Pristabdo kontrolės sistemą
        """
        self.is_paused = True
        logger.info("Kontrolė pristabdyta")
    
    def resume(self) -> None:
        """
        Tęsia kontrolės sistemą
        """
        self.is_paused = False
        logger.info("Kontrolė tęsiama")
    
    def emergency_stop(self) -> None:
        """
        Ekstremalaus sustabdymo funkcija
        """
        self.is_running = False
        self.is_paused = True
        
        self._trigger_callbacks('emergency_stop', {
            'timestamp': time.time(),
            'reason': 'Emergency stop activated'
        })
        
        logger.critical("EMERGENCY STOP aktyvuotas!")
    
    def register_callback(self, event_type: str, callback: Callable) -> None:
        """
        Registruoja event callback funkciją
        
        Args:
            event_type: Įvykio tipas ('control_step', 'emergency_stop', etc.)
            callback: Callback funkcija
        """
        if event_type not in self.event_callbacks:
            self.event_callbacks[event_type] = []
        
        self.event_callbacks[event_type].append(callback)
        logger.info(f"Callback registruotas įvykio tipui: {event_type}")
    
    def _trigger_callbacks(self, event_type: str, data: Dict) -> None:
        """
        Paleidžia registruotus callback'us
        """
        if event_type in self.event_callbacks:
            for callback in self.event_callbacks[event_type]:
                try:
                    callback(data)
                except Exception as e:
                    logger.error(f"Callback klaida: {e}")
    
    def get_real_time_data(self) -> Optional[Dict]:
        """
        Grąžina naujausią duomenų tašką real-time vizualizacijai
        
        Returns:
            Naujausias duomenų taškas arba None
        """
        if not self.data_queue.empty():
            return self.data_queue.get()
        return None
    
    def get_status(self) -> Dict[str, Any]:
        """
        Grąžina kontrolės sistemos būseną
        
        Returns:
            Sistemos būsenos žodynas
        """
        return {
            'is_running': self.is_running,
            'is_paused': self.is_paused,
            'current_setpoint': self.current_setpoint,
            'control_frequency': self.control_frequency,
            'data_points_logged': len(self.data_log['timestamps']),
            'last_output': self.data_log['outputs'][-1] if self.data_log['outputs'] else None,
            'last_control': self.data_log['controls'][-1] if self.data_log['controls'] else None,
            'last_error': self.data_log['errors'][-1] if self.data_log['errors'] else None
        }
    
    def clear_data_log(self) -> None:
        """
        Išvalo duomenų log
        """
        for key in self.data_log:
            self.data_log[key].clear()
        
        # Išvalyti queue
        while not self.data_queue.empty():
            self.data_queue.get()
        
        logger.info("Duomenų log išvalytas")
    
    def export_data_log(self, filepath: str) -> None:
        """
        Eksportuoja duomenų log į failą
        
        Args:
            filepath: Failo kelias
        """
        import pandas as pd
        
        df = pd.DataFrame(self.data_log)
        
        if filepath.endswith('.csv'):
            df.to_csv(filepath, index=False)
        elif filepath.endswith('.json'):
            with open(filepath, 'w') as f:
                json.dump(self.data_log, f, indent=2)
        else:
            # Default to CSV
            df.to_csv(filepath + '.csv', index=False)
        
        logger.info(f"Duomenų log eksportuotas: {filepath}")
    
    def run_scenario(self, 
                    scenario_setpoints: List[float],
                    step_duration: float = 1.0) -> Dict[str, List[float]]:
        """
        Vykdo pilną scenarijų su nustatytomis setpoint reikšmėmis
        
        Args:
            scenario_setpoints: Setpoint reikšmių seka
            step_duration: Kiek laiko laukti kiekvienam setpoint (sekundės)
            
        Returns:
            Scenarijaus rezultatai
        """
        logger.info(f"Pradedamas scenarijus su {len(scenario_setpoints)} žingsniais")
        
        # Pradedame kontrolės sistemą
        self.start()
        
        scenario_results = {
            'setpoints': [],
            'outputs': [],
            'controls': [],
            'errors': [],
            'timestamps': []
        }
        
        start_time = time.time()
        
        try:
            for i, setpoint in enumerate(scenario_setpoints):
                # Nustatome naują setpoint
                self.set_setpoint(setpoint)
                
                # Laukiame step_duration
                step_start = time.time()
                while time.time() - step_start < step_duration:
                    if not self.is_running:
                        break
                    time.sleep(0.1)
                
                # Surenkame duomenis
                if self.data_log['timestamps']:
                    scenario_results['setpoints'].append(setpoint)
                    scenario_results['outputs'].append(self.data_log['outputs'][-1])
                    scenario_results['controls'].append(self.data_log['controls'][-1])
                    scenario_results['errors'].append(self.data_log['errors'][-1])
                    scenario_results['timestamps'].append(time.time() - start_time)
                
                logger.info(f"Scenarijaus žingsnis {i+1}/{len(scenario_setpoints)} baigtas")
            
        except KeyboardInterrupt:
            logger.info("Scenarijus nutrauktas vartotojo")
        
        finally:
            self.stop()
        
        logger.info("Scenarijus baigtas")
        return scenario_results


if __name__ == "__main__":
    # Testavimo kodas
    logging.basicConfig(level=logging.INFO)
    
    from .neural_controller import ControllerNetwork
    
    # Sukuriame test kontrolerį
    controller = ControllerNetwork(input_dim=6)
    controller.build_model()
    controller.compile_model()
    
    # Sukuriame realaus laiko kontrolerį
    rt_controller = RealTimeController(
        controller=controller,
        control_frequency=1.0  # 1 Hz testavimui
    )
    
    # Test callback
    def print_data(data):
        print(f"Step: output={data['output']:.3f}, control={data['control']:.3f}")
    
    rt_controller.register_callback('control_step', print_data)
    
    # Test scenarijus
    test_scenario = [5.0, 5.0, 7.0, 7.0, 6.0]
    results = rt_controller.run_scenario(test_scenario, step_duration=2.0)
    
    print(f"Scenarijus baigtas. Surinkti {len(results['outputs'])} duomenų taškai")
