# API Reference

Neural Control System - Pilna API dokumentacija

## Core Modules

### SystemModel

Diskretaus laiko sistemos matematinis modelis.

```python
from src.system_model import SystemModel

model = SystemModel()
```

#### Methods

##### `__init__(self, y_init=0.0, z_init=0.0)`

Inicializuoja sistemos modelį.

**Parameters:**
- `y_init` (float): Pradinė y reikšmė (default: 0.0)
- `z_init` (float): Pradinė z reikšmė (default: 0.0)

##### `step(self, x)`

Vykdo vieną sistemos žingsnį.

**Parameters:**
- `x` (float): Valdymo signalas

**Returns:**
- `float`: Nauja sistemos išėjimo reikšmė (y)

**Example:**
```python
model = SystemModel()
output = model.step(2.5)  # output = new y value
```

##### `simulate_sequence(self, x_sequence, reset=True)`

Simuliuoja sistemos elgesį su valdymo signalų seka.

**Parameters:**
- `x_sequence` (list): Valdymo signalų seka
- `reset` (bool): Ar iš naujo inicializuoti sistemą (default: True)

**Returns:**
- `list`: Sistemos išėjimų seka

**Example:**
```python
controls = [1.0, 1.5, 2.0, 1.8, 1.2]
outputs = model.simulate_sequence(controls)
```

##### `get_state_vector(self)`

Grąžina dabartinę sistemos būseną.

**Returns:**
- `dict`: Sistemos būsenos žodynas

```python
{
    'y_current': float,
    'y_previous': float, 
    'x_current': float,
    'x_previous': float,
    'z_current': float
}
```

##### `reset(self, y_init=0.0, z_init=0.0)`

Iš naujo inicializuoja sistemą.

**Parameters:**
- `y_init` (float): Nauja y pradžios reikšmė
- `z_init` (float): Nauja z pradžios reikšmė

---

### ControllerNetwork

TensorFlow-based neural network controller.

```python
from src.neural_controller import ControllerNetwork

controller = ControllerNetwork(input_dim=6)
```

#### Methods

##### `__init__(self, input_dim=6, hidden_layers=None, learning_rate=0.001)`

Inicializuoja neural controller.

**Parameters:**
- `input_dim` (int): Įėjimo dimensijų skaičius (default: 6)
- `hidden_layers` (list): Paslėptų sluoksnių neuronų skaičiai (default: [128, 64, 32])
- `learning_rate` (float): Mokymosi greitis (default: 0.001)

##### `build_model(self)`

Sukuria neural network architektūrą.

**Returns:**
- `tf.keras.Model`: Sukurtas modelis

##### `predict_control(self, state_input)`

Apskaičiuoja valdymo signalą pagal sistemos būseną.

**Parameters:**
- `state_input` (np.array): Sistemos būsenos vektorius [y(i-1), y(i-2), x(i-1), x(i-2), z(i-1), setpoint]

**Returns:**
- `float`: Valdymo signalas

**Example:**
```python
state = np.array([5.0, 4.8, 2.0, 1.8, 0.5, 5.0])
control = controller.predict_control(state)
```

##### `save_model(self, filepath)`

Išsaugo modelį į failą.

**Parameters:**
- `filepath` (str): Failo kelias (.h5 formatu)

##### `load_model(self, filepath)`

Įkelia modelį iš failo.

**Parameters:**
- `filepath` (str): Failo kelias

##### `compile_model(self, loss='mse', metrics=None)`

Kompiliuoja modelį mokymui.

**Parameters:**
- `loss` (str/function): Loss funkcija (default: 'mse')
- `metrics` (list): Papildomos metrikos

---

### DataGenerator

Duomenų generavimo ir preprocessing pipeline.

```python
from src.data_generator import DataGenerator

generator = DataGenerator()
```

#### Methods

##### `__init__(self, noise_level=0.01, window_size=5)`

Inicializuoja duomenų generatorių.

**Parameters:**
- `noise_level` (float): Triukšmo lygis (default: 0.01)
- `window_size` (int): Sliding window dydis (default: 5)

##### `generate_training_data(self, num_samples=1000, setpoint_range=(3.0, 8.0))`

Generuoja training duomenis.

**Parameters:**
- `num_samples` (int): Duomenų taškų skaičius
- `setpoint_range` (tuple): Setpoint'ų diapazonas

**Returns:**
- `tuple`: (X_train, y_train) numpy arrays

**Example:**
```python
X, y = generator.generate_training_data(num_samples=5000)
print(f"X shape: {X.shape}, y shape: {y.shape}")
```

##### `generate_scenario_data(self, scenario_type='step', duration=100)`

Generuoja specifinio scenarijaus duomenis.

**Parameters:**
- `scenario_type` (str): Scenarijaus tipas ('step', 'sine', 'ramp', etc.)
- `duration` (int): Scenarijaus trukmė žingsniuose

**Returns:**
- `dict`: Scenarijaus duomenys

##### `add_noise(self, data, noise_type='gaussian')`

Prideda triukšmą prie duomenų.

**Parameters:**
- `data` (np.array): Originalūs duomenys
- `noise_type` (str): Triukšmo tipas

**Returns:**
- `np.array`: Duomenys su triukšmu

##### `normalize_data(self, X, y=None, fit_scalers=True)`

Normalizuoja duomenis.

**Parameters:**
- `X` (np.array): Įėjimo duomenys
- `y` (np.array): Tiksliniai duomenys (optional)
- `fit_scalers` (bool): Ar mokyti scalers (default: True)

**Returns:**
- `tuple`: Normalizuoti duomenys

---

### ModelTrainer

Modelio mokymo ir optimizavimo sistema.

```python
from src.trainer import ModelTrainer

trainer = ModelTrainer()
```

#### Methods

##### `__init__(self, model=None)`

Inicializuoja trainer.

**Parameters:**
- `model` (ControllerNetwork): Neural controller (optional)

##### `train(self, X_train, y_train, validation_split=0.2, epochs=100, batch_size=32)`

Mokina modelį.

**Parameters:**
- `X_train` (np.array): Training įėjimo duomenys
- `y_train` (np.array): Training tiksliniai duomenys
- `validation_split` (float): Validation duomenų dalis
- `epochs` (int): Epochų skaičius
- `batch_size` (int): Batch dydis

**Returns:**
- `tf.keras.History`: Training history

##### `hyperparameter_search(self, X_train, y_train, param_grid)`

Vykdo hyperparameter optimization.

**Parameters:**
- `X_train`, `y_train`: Training duomenys
- `param_grid` (dict): Hyperparameter'ų grid

**Returns:**
- `dict`: Geriausi parametrai ir rezultatai

**Example:**
```python
param_grid = {
    'learning_rate': [0.001, 0.01, 0.1],
    'hidden_layers': [[64, 32], [128, 64, 32], [256, 128, 64]],
    'dropout_rate': [0.1, 0.2, 0.3]
}
best_params = trainer.hyperparameter_search(X_train, y_train, param_grid)
```

##### `create_training_pipeline(self, raw_data)`

Sukuria pilną training pipeline.

**Parameters:**
- `raw_data` (dict): Žalieji duomenys

**Returns:**
- `dict`: Pipeline rezultatai

##### `save_model(self, filepath, include_preprocessing=True)`

Išsaugo modelį ir preprocessing artifacts.

**Parameters:**
- `filepath` (str): Failo kelias
- `include_preprocessing` (bool): Ar saugoti preprocessing

##### `load_preprocessing_artifacts(self, model_dir)`

Įkelia preprocessing artifacts iš directory.

**Parameters:**
- `model_dir` (str): Modelio directory kelias

---

### ModelEvaluator

Performance evaluation ir control metrics.

```python
from src.evaluator import ModelEvaluator

evaluator = ModelEvaluator(controller)
```

#### Methods

##### `__init__(self, controller=None)`

Inicializuoja evaluator.

**Parameters:**
- `controller` (ControllerNetwork): Kontroleris vertinimui

##### `evaluate_control_performance(self, test_scenarios)`

Vertina valdymo performance.

**Parameters:**
- `test_scenarios` (list): Test scenarijų sąrašas

**Returns:**
- `dict`: Performance metrikos

**Example:**
```python
scenarios = [
    {'setpoints': [5.0]*100 + [7.0]*100, 'name': 'step_response'},
    {'setpoints': [5 + 2*np.sin(0.1*i) for i in range(200)], 'name': 'sine_tracking'}
]
results = evaluator.evaluate_control_performance(scenarios)
```

##### `calculate_metrics(self, setpoints, outputs, controls)`

Apskaičiuoja detalias performance metrikos.

**Parameters:**
- `setpoints` (list): Tikslinės reikšmės
- `outputs` (list): Sistemos išėjimai
- `controls` (list): Valdymo signalai

**Returns:**
- `dict`: Metrics žodynas

##### `analyze_stability(self, system_response)`

Analizuoja sistemos stabilumą.

**Parameters:**
- `system_response` (dict): Sistemos atsako duomenys

**Returns:**
- `dict`: Stability analysis

##### `generate_performance_report(self, evaluation_results)`

Generuoja performance report.

**Parameters:**
- `evaluation_results` (dict): Evaluation rezultatai

**Returns:**
- `str`: Formatted report

---

### Visualizer

Grafikų ir visualization tools.

```python
from src.visualizer import Visualizer

viz = Visualizer()
```

#### Methods

##### `__init__(self, style='seaborn', figsize=(12, 8))`

Inicializuoja visualizer.

**Parameters:**
- `style` (str): Matplotlib style
- `figsize` (tuple): Figure dydis

##### `plot_training_history(self, history, save_path=None)`

Piešia training history grafikus.

**Parameters:**
- `history` (tf.keras.History): Training history
- `save_path` (str): Failo kelias išsaugojimui (optional)

##### `plot_control_performance(self, scenario_data, title="", save_path=None)`

Piešia control performance grafikus.

**Parameters:**
- `scenario_data` (dict): Scenarijaus duomenys
- `title` (str): Grafiko pavadinimas
- `save_path` (str): Išsaugojimo kelias

**Example:**
```python
scenario_data = {
    'y_setpoints': setpoints,
    'y_actual': outputs, 
    'x_control': controls,
    'tracking_errors': errors
}
viz.plot_control_performance(scenario_data, "Step Response Test")
```

##### `create_interactive_plot(self, data, plot_type='line')`

Sukuria interaktyvų plotly grafiką.

**Parameters:**
- `data` (dict): Duomenys vaizdavimui
- `plot_type` (str): Grafiko tipas

**Returns:**
- `plotly.graph_objects.Figure`: Interaktyvus grafikas

##### `plot_system_analysis(self, system_model, control_range=(-5, 5))`

Analizuoja sistemos elgesį skirtingoms control reikšmėms.

**Parameters:**
- `system_model` (SystemModel): Sistemos modelis
- `control_range` (tuple): Control signalų diapazonas

---

### RealTimeController

Real-time control system su threading ir safety.

```python
from src.real_time_controller import RealTimeController

rt_controller = RealTimeController(controller, control_frequency=10.0)
```

#### Methods

##### `__init__(self, controller, control_frequency=10.0, safety_limits=(-10, 10))`

Inicializuoja real-time controller.

**Parameters:**
- `controller` (ControllerNetwork): Neural controller
- `control_frequency` (float): Control dažnis Hz
- `safety_limits` (tuple): Valdymo signalo ribos

##### `start_realtime_control(self, setpoint)`

Pradeda real-time valdymą.

**Parameters:**
- `setpoint` (float): Tikslinė reikšmė

**Example:**
```python
rt_controller.start_realtime_control(setpoint=5.0)
time.sleep(10)  # Run for 10 seconds
rt_controller.stop_realtime_control()
```

##### `stop_realtime_control(self)`

Sustabdo real-time valdymą.

##### `update_setpoint(self, new_setpoint)`

Atnaujina setpoint realiu laiku.

**Parameters:**
- `new_setpoint` (float): Nauja tikslinė reikšmė

##### `get_current_status(self)`

Grąžina dabartinį sistemos statusą.

**Returns:**
- `dict`: Status informacija

##### `run_scenario(self, setpoints, step_duration=0.1)`

Vykdo iš anksto apibrėžtą scenarijų.

**Parameters:**
- `setpoints` (list): Setpoint'ų seka
- `step_duration` (float): Žingsnio trukmė sekundėmis

**Returns:**
- `dict`: Scenarijaus rezultatai

##### `set_preprocessing_scalers(self, scaler_X, scaler_y)`

Nustato preprocessing scalers.

**Parameters:**
- `scaler_X`: Input duomenų scaler
- `scaler_y`: Output duomenų scaler

##### `emergency_stop(self)`

Vykdo emergency stop.

## Utility Functions

### Loss Functions

#### `create_custom_loss_function(stability_weight=0.1, control_effort_weight=0.05)`

Sukuria custom loss funkciją su stability ir control effort penalties.

**Parameters:**
- `stability_weight` (float): Stability penalty svoris
- `control_effort_weight` (float): Control effort penalty svoris

**Returns:**
- `function`: TensorFlow loss function

**Example:**
```python
from src.neural_controller import create_custom_loss_function

custom_loss = create_custom_loss_function(stability_weight=0.2)
controller.compile_model(loss=custom_loss)
```

### Data Processing

#### `sliding_window_transform(data, window_size=5)`

Transformuoja duomenis į sliding window format.

**Parameters:**
- `data` (np.array): Input duomenys
- `window_size` (int): Window dydis

**Returns:**
- `np.array`: Transformuoti duomenys

## Error Handling

Visos klasės naudoja Python standard exception handling:

- `ValueError`: Neteisingi parametrai
- `FileNotFoundError`: Failo rasti nepavyko
- `RuntimeError`: Runtime klaidos
- `TypeError`: Netinkami duomenų tipai

**Example:**
```python
try:
    controller.load_model('nonexistent_model.h5')
except FileNotFoundError as e:
    print(f"Model file not found: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

## Type Hints

Visi moduliai naudoja Python type hints:

```python
from typing import List, Dict, Tuple, Optional, Union
import numpy as np

def predict_control(self, state_input: np.ndarray) -> float:
    """Predict control signal with type hints"""
    pass
```

## Constants

```python
# Default hyperparameters
DEFAULT_HIDDEN_LAYERS = [128, 64, 32]
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_CONTROL_FREQUENCY = 10.0

# System parameters  
SYSTEM_Y_COEFF = 0.01
SYSTEM_X_COEFF = 8.0
SYSTEM_Z_COEFF = 0.1

# Safety limits
DEFAULT_CONTROL_LIMITS = (-10.0, 10.0)
EMERGENCY_STOP_THRESHOLD = 2.0
```
