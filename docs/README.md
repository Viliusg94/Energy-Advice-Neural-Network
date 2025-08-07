# Neural Control System Documentation

Kompleksinė dokumentacija Neural Network Controller sistemai.

## Turinys

1. [API Reference](api_reference.md)
2. [Training Guide](training_guide.md) 
3. [Deployment Guide](deployment_guide.md)
4. [User Manual](user_manual.md)
5. [Architecture Overview](architecture.md)
6. [Performance Analysis](performance.md)

## Greitas Startas

### 1. Priklausomybių Diegimas

```bash
pip install -r requirements.txt
```

### 2. Duomenų Generavimas ir Modelio Mokymas

```python
from src.data_generator import DataGenerator
from src.trainer import ModelTrainer

# Generuojame duomenis
generator = DataGenerator()
X_train, y_train = generator.generate_training_data(num_samples=5000)

# Mokome modelį
trainer = ModelTrainer()
history = trainer.train(X_train, y_train, epochs=100)

# Išsaugome modelį
trainer.save_model('models/neural_controller.h5')
```

### 3. Real-time Valdymas

```python
from src.real_time_controller import RealTimeController
from src.neural_controller import ControllerNetwork

# Įkeliame modelį
controller = ControllerNetwork()
controller.load_model('models/neural_controller.h5')

# Paleidžiame real-time valdymą
rt_controller = RealTimeController(controller)
rt_controller.start_realtime_control(setpoint=5.0)
```

### 4. Interaktyvi Demo

```bash
python demo/interactive_demo.py
```

### 5. Scenarijų Testavimas

```bash
python demo/scenario_runner.py --model models/neural_controller.h5 --plots
```

### 6. Real-time Dashboard

```bash
python demo/dashboard.py
```

## Sistemos Komponentai

### Core Modules

- **SystemModel** - Diskretaus laiko sistemos matematinis modelis
- **ControllerNetwork** - TensorFlow-based neural network controller
- **DataGenerator** - Duomenų generavimo ir preprocessing pipeline
- **ModelTrainer** - Modelio mokymo ir optimizavimo sistema
- **ModelEvaluator** - Performance evaluation ir metrics
- **Visualizer** - Grafikų ir visualization tools
- **RealTimeController** - Real-time control system su threading

### Demo Applications

- **InteractiveDemo** - GUI demonstracija su tkinter
- **ScenarioRunner** - CLI įrankis scenario testavimui
- **Dashboard** - Real-time monitoring dashboard

### Testing

- **Unit Tests** - Individualių komponentų testai
- **Integration Tests** - Sistema-to-sistema testai
- **Performance Tests** - Control performance įvertinimas

## Sistemos Matematinis Modelis

Diskretaus laiko sistema:

```
y(i) = y(i-1) + 0.01 * y(i-2) + 8 * x(i-1) - 0.3 * x(i-2) + 0.1 * z(i-1)
z(i) = z(i-1) + 2 * x(i-1) + 0.11
```

Kur:
- `y(i)` - sistemos išėjimas
- `x(i)` - valdymo signalas
- `z(i)` - vidinė būsena

## Neural Network Architektūra

```python
# Input: [y(i-1), y(i-2), x(i-1), x(i-2), z(i-1), setpoint]
# Hidden layers: 128, 64, 32 neurons (ReLU activation)
# Output: x(i) (control signal)
# Custom loss: MSE + stability_penalty + control_effort_penalty
```

## Konfigūracijos Failai

### requirements.txt
Visos būtinos Python bibliotekos

### config.json (optional)
Sistemos konfigūracija:

```json
{
    "model": {
        "hidden_layers": [128, 64, 32],
        "learning_rate": 0.001,
        "dropout_rate": 0.2
    },
    "control": {
        "frequency": 10.0,
        "safety_limits": [-10.0, 10.0],
        "emergency_stop_threshold": 2.0
    },
    "data": {
        "window_size": 5,
        "normalize": true,
        "add_noise": true,
        "noise_level": 0.01
    }
}
```

## Projekto Struktūra

```
Neural-Control-System/
├── src/                    # Core source code
│   ├── __init__.py
│   ├── system_model.py     # System mathematical model
│   ├── data_generator.py   # Data generation
│   ├── neural_controller.py # Neural network controller
│   ├── trainer.py         # Training pipeline
│   ├── evaluator.py       # Performance evaluation
│   ├── visualizer.py      # Visualization tools
│   └── real_time_controller.py # Real-time control
├── demo/                   # Demo applications
│   ├── interactive_demo.py # GUI demo
│   ├── scenario_runner.py  # Scenario testing
│   └── dashboard.py       # Real-time dashboard
├── tests/                  # Test suite
│   ├── test_system_model.py
│   ├── test_neural_controller.py
│   └── test_integration.py
├── models/                 # Saved models
├── data/                   # Generated data
├── notebooks/             # Jupyter notebooks
├── docs/                  # Documentation
├── requirements.txt       # Dependencies
├── main.py               # Main entry point
└── setup.py              # Package setup
```

## Dažnai Užduodami Klausimai

### Q: Kaip pakeisti neural network architektūrą?

A: Redaguokite `src/neural_controller.py` faile `build_model()` metodą:

```python
def build_model(self):
    model = Sequential([
        Dense(256, activation='relu', input_shape=(self.input_dim,)),  # Increased
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'), 
        Dense(32, activation='relu'),
        Dense(1, activation='linear')  # Control output
    ])
    return model
```

### Q: Kaip pridėti naują performance metriką?

A: Papildykite `src/evaluator.py` faile `evaluate_control_performance()` metodą.

### Q: Kaip sukurti custom scenario?

A: Pridėkite naują scenarijų `demo/scenario_runner.py` faile `define_scenarios()` metode.

## Troubleshooting

### Model Training Issues

1. **Convergence Problems**: Sumažinkite learning rate, pridėkite regularization
2. **Overfitting**: Pridėkite dropout, sumažinkite model complexity
3. **Unstable Control**: Padidinkite stability penalty loss funkcijoje

### Real-time Performance

1. **Latency Issues**: Optimizuokite model inference, sumažinkite control frequency
2. **Memory Leaks**: Patikrinkite TensorFlow session management
3. **Threading Problems**: Užtikrinkite proper cleanup realtime controller

### GUI Issues

1. **Tkinter Freezing**: Patikrinkite threading implementation
2. **Plot Update Lag**: Sumažinkite data points, optimizuokite matplotlib usage

## Plėtojimo Planai

1. **Model Architecture Improvements**
   - LSTM/GRU networks for temporal dependencies
   - Attention mechanisms
   - Multi-objective optimization

2. **Real-time Features**
   - Distributed control
   - Model predictive control (MPC)
   - Adaptive control algorithms

3. **Data Pipeline**
   - Online learning capabilities
   - Advanced data augmentation
   - Synthetic data generation

4. **Deployment**
   - Docker containerization
   - Cloud deployment options
   - Edge computing support

## Licencija

MIT License - žr. LICENSE failą išsamiai informacijai.

## Kontaktai

Dėl klausimų ir pagalbos kreipkitės į projektą GitHub repository.
