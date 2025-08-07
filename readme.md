# Neural Network Hyperparameter Optimization

This project implements automated hyperparameter optimization for neural networks using Optuna framework for energy system control.

## Project Results
- **Final Model Accuracy:** 79.72% (validation loss: 0.2028)
- **Optimal Architecture:** 3 layers, 490 neurons, tanh activation
- **Model Size:** 341,839 parameters (3.95 MB)
- **Optimization Method:** Optuna TPE with 5 successful trials

## Project Structure
```
Energy Advice NN/
├── CORE DOCUMENTS
│   ├── ataskaita.md                 # Comprehensive project report (Lithuanian)
│   ├── FINAL_PROJECT_SUMMARY.md     # Executive summary (English)
│   ├── parameters.md                # Parameter documentation
│   └── neural_optimization.ipynb   # Main optimization notebook
├── TRAINED MODELS
│   ├── best_neural_controller_optimized.h5      # Final optimized model
│   ├── scaler_X_optimized_*.pkl                 # Input preprocessing
│   ├── scaler_y_optimized_*.pkl                 # Output preprocessing
│   ├── best_parameters_*.json                   # Optimal hyperparameters
│   └── optuna_study_comprehensive.pkl           # Optimization study data
├── RESULTS & ANALYSIS
│   ├── final_model_training_*.png               # Training history plots
│   └── optuna_optimization_analysis_*.png       # Parameter analysis
├── INTERACTIVE DEMO
│   └── demo/interactive_demo.py                 # Real-time GUI demonstration
├── SOURCE CODE
│   ├── src/                                     # Core modules
│   └── tests/                                   # Unit tests
└── DOCUMENTATION
    └── docs/                                    # Additional documentation
```

## Quick Start
1. **Install dependencies:** `pip install -r requirements.txt`
2. **Run optimization:** Open and execute `neural_optimization.ipynb`
3. **Try interactive demo:** `python demo/interactive_demo.py`
4. **View comprehensive report:** Open `ataskaita.md` (Lithuanian) or `FINAL_PROJECT_SUMMARY.md` (English)

## System Requirements
- **Python:** 3.8+
- **TensorFlow:** 2.10+
- **Optuna:** 3.0+
- **Memory:** 8GB+ RAM recommended
- **Storage:** ~5MB for essential files

## Model Usage
```python
import tensorflow as tf
import joblib

# Load optimized model and scalers
model = tf.keras.models.load_model('models/best_neural_controller_optimized.h5')
scaler_X = joblib.load('models/scaler_X_optimized_20250807_063734.pkl')
scaler_y = joblib.load('models/scaler_y_optimized_20250807_063734.pkl')

# Make predictions
X_scaled = scaler_X.transform(X_new)
predictions = model.predict(X_scaled)
y_pred = scaler_y.inverse_transform(predictions)
```

## Repository Maintenance
- **`.gitignore`** configured to exclude cache files, intermediate models, and temporary results
- **Essential files preserved:** Final model, scalers, documentation, source code
- **Cleaned files:** Python cache, duplicate models, outdated results (~10MB saved)

## Key Technologies
- **Optimization:** Optuna TPE (Tree-structured Parzen Estimator)
- **Neural Networks:** TensorFlow/Keras with custom loss functions
- **Data Processing:** NumPy, Pandas, scikit-learn
- **Visualization:** Matplotlib for analysis plots
- **Testing:** pytest for comprehensive testing
