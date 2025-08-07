# Training Guide

Išsamus gidas Neural Network Controller mokymuisi.

## Turinys

1. [Duomenų Paruošimas](#duomenų-paruošimas)
2. [Model Architecture Design](#model-architecture-design)
3. [Training Process](#training-process)
4. [Hyperparameter Optimization](#hyperparameter-optimization)
5. [Performance Evaluation](#performance-evaluation)
6. [Best Practices](#best-practices)
7. [Troubleshooting](#troubleshooting)

## Duomenų Paruošimas

### 1. Duomenų Generavimas

```python
from src.data_generator import DataGenerator
import numpy as np

# Sukuriame data generator
generator = DataGenerator(
    noise_level=0.01,     # 1% triukšmas
    window_size=5         # 5 žingsnių istorija
)

# Generuojame diverse training scenarios
training_data = []

# 1. Step response scenarios
for _ in range(1000):
    setpoints = generator.generate_step_sequence(
        start_value=np.random.uniform(2.0, 8.0),
        end_value=np.random.uniform(2.0, 8.0),
        step_time=np.random.randint(50, 150)
    )
    X, y = generator.generate_training_data_from_setpoints(setpoints)
    training_data.append((X, y))

# 2. Sine wave tracking
for _ in range(500):
    amplitude = np.random.uniform(1.0, 3.0)
    frequency = np.random.uniform(0.01, 0.1)
    offset = np.random.uniform(3.0, 7.0)
    
    setpoints = [offset + amplitude * np.sin(frequency * i) 
                for i in range(300)]
    X, y = generator.generate_training_data_from_setpoints(setpoints)
    training_data.append((X, y))

# 3. Random walk setpoints
for _ in range(300):
    setpoints = generator.generate_random_walk_setpoints(
        start_value=5.0,
        length=200,
        step_size=0.5,
        bounds=(1.0, 9.0)
    )
    X, y = generator.generate_training_data_from_setpoints(setpoints)
    training_data.append((X, y))

# Combine all data
X_all = np.vstack([x for x, y in training_data])
y_all = np.hstack([y for x, y in training_data])

print(f"Total training samples: {len(X_all)}")
print(f"Input shape: {X_all.shape}")
print(f"Output shape: {y_all.shape}")
```

### 2. Data Preprocessing

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# Eksperimentuokite su skirtingais scaler'iais
scalers = {
    'standard': StandardScaler(),
    'minmax': MinMaxScaler(),
    'robust': RobustScaler()
}

for scaler_name, scaler in scalers.items():
    # Normalizuojame duomenis
    X_scaled = scaler.fit_transform(X_all)
    
    # Vertinimo metrikos:
    print(f"\n{scaler_name.upper()} SCALER:")
    print(f"X mean: {np.mean(X_scaled, axis=0)}")
    print(f"X std: {np.std(X_scaled, axis=0)}")
    print(f"X range: [{np.min(X_scaled):.3f}, {np.max(X_scaled):.3f}]")
```

### 3. Data Augmentation

```python
def augment_data(X, y, augmentation_factor=2):
    """
    Duomenų augmentacija kontrolės užduotims
    """
    X_aug, y_aug = [], []
    
    for i in range(len(X)):
        # Original data
        X_aug.append(X[i])
        y_aug.append(y[i])
        
        for _ in range(augmentation_factor - 1):
            # Noise injection
            noise_level = np.random.uniform(0.005, 0.02)
            X_noisy = X[i] + np.random.normal(0, noise_level, X[i].shape)
            
            # Slight control perturbation
            control_noise = np.random.normal(0, 0.1)
            y_noisy = y[i] + control_noise
            
            # Safety bounds
            y_noisy = np.clip(y_noisy, -5.0, 5.0)
            
            X_aug.append(X_noisy)
            y_aug.append(y_noisy)
    
    return np.array(X_aug), np.array(y_aug)

# Taikome augmentation
X_augmented, y_augmented = augment_data(X_all, y_all, augmentation_factor=3)
print(f"Data augmented from {len(X_all)} to {len(X_augmented)} samples")
```

## Model Architecture Design

### 1. Basic Architecture

```python
from src.neural_controller import ControllerNetwork
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization

def create_basic_controller():
    """Pagrindinis controller architecture"""
    controller = ControllerNetwork(
        input_dim=6,  # [y(i-1), y(i-2), x(i-1), x(i-2), z(i-1), setpoint]
        hidden_layers=[128, 64, 32],
        learning_rate=0.001
    )
    return controller
```

### 2. Advanced Architectures

```python
def create_advanced_controller():
    """Pažangus architecture su regularization"""
    
    model = tf.keras.Sequential([
        # Input layer
        Dense(256, activation='relu', input_shape=(6,)),
        BatchNormalization(),
        Dropout(0.3),
        
        # Hidden layers with skip connections concept
        Dense(128, activation='relu'),
        BatchNormalization(), 
        Dropout(0.2),
        
        Dense(64, activation='relu'),
        Dropout(0.2),
        
        Dense(32, activation='relu'),
        Dropout(0.1),
        
        # Output layer
        Dense(1, activation='linear')  # Control signal output
    ])
    
    return model

def create_lstm_controller():
    """LSTM-based controller temporal dependencies"""
    
    model = tf.keras.Sequential([
        # Reshape for LSTM (assumes sequence input)
        tf.keras.layers.Reshape((6, 1)),
        
        # LSTM layers
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        
        tf.keras.layers.LSTM(32, return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        
        # Dense output
        Dense(16, activation='relu'),
        Dense(1, activation='linear')
    ])
    
    return model
```

### 3. Custom Loss Functions

```python
def create_control_loss():
    """Custom loss kontrolės uždaviniui"""
    
    def control_loss(y_true, y_pred):
        # Basic MSE
        mse_loss = tf.keras.losses.mean_squared_error(y_true, y_pred)
        
        # Control effort penalty (prefer smooth control)
        control_variation = tf.reduce_mean(tf.square(y_pred[1:] - y_pred[:-1]))
        
        # Stability penalty (avoid extreme control)
        stability_penalty = tf.reduce_mean(tf.square(tf.maximum(tf.abs(y_pred) - 3.0, 0.0)))
        
        # Combined loss
        total_loss = mse_loss + 0.1 * control_variation + 0.05 * stability_penalty
        
        return total_loss
    
    return control_loss

def create_adaptive_loss():
    """Adaptive loss kuri keičiasi training metu"""
    
    def adaptive_loss(epoch):
        def loss_fn(y_true, y_pred):
            # Pradžioje emphasis on accuracy
            accuracy_weight = max(1.0 - epoch/100, 0.3)
            
            # Palaipsniui emphasis on stability
            stability_weight = min(epoch/100, 0.7)
            
            mse_loss = tf.keras.losses.mean_squared_error(y_true, y_pred)
            stability_loss = tf.reduce_mean(tf.square(y_pred))
            
            return accuracy_weight * mse_loss + stability_weight * stability_loss
        
        return loss_fn
    
    return adaptive_loss
```

## Training Process

### 1. Basic Training Pipeline

```python
from src.trainer import ModelTrainer

def train_basic_model():
    """Paprastas training process"""
    
    # Sukuriame trainer
    trainer = ModelTrainer()
    
    # Data splitting
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_augmented, y_augmented, 
        test_size=0.2, 
        random_state=42
    )
    
    # Training
    history = trainer.train(
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=64
    )
    
    return trainer, history, X_test, y_test

trainer, history, X_test, y_test = train_basic_model()
```

### 2. Advanced Training su Callbacks

```python
import tensorflow.keras.callbacks as callbacks

def train_with_callbacks():
    """Training su advanced callbacks"""
    
    # Callbacks setup
    callback_list = [
        # Early stopping
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        ),
        
        # Learning rate reduction
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=0.00001
        ),
        
        # Model checkpointing
        callbacks.ModelCheckpoint(
            'models/best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False
        ),
        
        # CSV logging
        callbacks.CSVLogger('training_log.csv'),
        
        # Custom callback for control validation
        ControlValidationCallback()
    ]
    
    # Training
    history = trainer.model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=200,
        batch_size=64,
        callbacks=callback_list,
        verbose=1
    )
    
    return history

class ControlValidationCallback(callbacks.Callback):
    """Custom callback kontrolės performance tikrinimui"""
    
    def on_epoch_end(self, epoch, logs=None):
        if epoch % 10 == 0:
            # Test control performance on validation scenario
            validation_score = self.test_control_scenario()
            logs['control_performance'] = validation_score
            print(f"Epoch {epoch} - Control Performance: {validation_score:.4f}")
    
    def test_control_scenario(self):
        """Quick control performance test"""
        from src.system_model import SystemModel
        from src.real_time_controller import RealTimeController
        
        # Simple step response test
        system = SystemModel()
        rt_controller = RealTimeController(self.model)
        
        setpoints = [5.0] * 50 + [7.0] * 50
        results = rt_controller.run_scenario(setpoints, step_duration=0.1)
        
        # Calculate tracking error
        errors = [abs(sp - out) for sp, out in 
                 zip(setpoints, results['outputs'])]
        
        return np.mean(errors)
```

### 3. Cross-Validation Training

```python
from sklearn.model_selection import KFold

def cross_validation_training(X, y, n_folds=5):
    """K-fold cross validation training"""
    
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    cv_scores = []
    cv_models = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"\nTraining Fold {fold + 1}/{n_folds}")
        
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Create fresh model for each fold
        trainer = ModelTrainer()
        
        # Train
        history = trainer.train(
            X_train_fold, y_train_fold,
            validation_data=(X_val_fold, y_val_fold),
            epochs=100,
            batch_size=64,
            verbose=0
        )
        
        # Evaluate
        val_loss = min(history.history['val_loss'])
        cv_scores.append(val_loss)
        cv_models.append(trainer)
        
        print(f"Fold {fold + 1} validation loss: {val_loss:.4f}")
    
    print(f"\nCross-validation results:")
    print(f"Mean CV score: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores) * 2:.4f})")
    
    # Return best model
    best_fold = np.argmin(cv_scores)
    return cv_models[best_fold], cv_scores
```

## Hyperparameter Optimization

### 1. Grid Search

```python
def grid_search_optimization():
    """Systematic grid search"""
    
    param_grid = {
        'learning_rate': [0.0001, 0.001, 0.01],
        'hidden_layers': [
            [64, 32],
            [128, 64, 32], 
            [256, 128, 64, 32],
            [512, 256, 128, 64]
        ],
        'dropout_rate': [0.1, 0.2, 0.3],
        'batch_size': [32, 64, 128],
        'activation': ['relu', 'elu', 'swish']
    }
    
    best_score = float('inf')
    best_params = None
    
    from itertools import product
    
    # Generate all combinations
    keys = param_grid.keys()
    for values in product(*param_grid.values()):
        params = dict(zip(keys, values))
        
        print(f"Testing parameters: {params}")
        
        # Create and train model
        score = evaluate_hyperparameters(params, X_train, y_train)
        
        if score < best_score:
            best_score = score
            best_params = params
            print(f"New best score: {best_score:.4f}")
    
    return best_params, best_score

def evaluate_hyperparameters(params, X_train, y_train):
    """Evaluate specific hyperparameter set"""
    
    # Create model with params
    model = tf.keras.Sequential()
    model.add(Dense(params['hidden_layers'][0], 
                   activation=params['activation'], 
                   input_shape=(X_train.shape[1],)))
    
    for units in params['hidden_layers'][1:]:
        model.add(Dropout(params['dropout_rate']))
        model.add(Dense(units, activation=params['activation']))
    
    model.add(Dense(1, activation='linear'))
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=params['learning_rate']),
        loss='mse'
    )
    
    # Cross-validation
    kfold = KFold(n_splits=3, shuffle=True, random_state=42)
    scores = []
    
    for train_idx, val_idx in kfold.split(X_train):
        X_train_fold, X_val_fold = X_train[train_idx], X_train[val_idx]
        y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]
        
        # Reset model weights
        for layer in model.layers:
            if hasattr(layer, 'kernel_initializer'):
                layer.kernel.assign(layer.kernel_initializer(tf.shape(layer.kernel)))
            if hasattr(layer, 'bias_initializer'):
                layer.bias.assign(layer.bias_initializer(tf.shape(layer.bias)))
        
        # Train
        history = model.fit(
            X_train_fold, y_train_fold,
            validation_data=(X_val_fold, y_val_fold),
            epochs=50,
            batch_size=params['batch_size'],
            verbose=0
        )
        
        scores.append(min(history.history['val_loss']))
    
    return np.mean(scores)
```

### 2. Bayesian Optimization

```python
# pip install scikit-optimize
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical

def bayesian_optimization():
    """Bayesian optimization su scikit-optimize"""
    
    # Define search space
    space = [
        Real(1e-5, 1e-1, "log-uniform", name='learning_rate'),
        Integer(32, 512, name='layer1_size'),
        Integer(16, 256, name='layer2_size'), 
        Integer(8, 128, name='layer3_size'),
        Real(0.0, 0.5, name='dropout_rate'),
        Integer(16, 128, name='batch_size'),
        Categorical(['relu', 'elu', 'swish'], name='activation')
    ]
    
    def objective(params):
        """Objective function for optimization"""
        lr, l1, l2, l3, dropout, batch_size, activation = params
        
        # Create model
        model = tf.keras.Sequential([
            Dense(l1, activation=activation, input_shape=(6,)),
            Dropout(dropout),
            Dense(l2, activation=activation),
            Dropout(dropout),
            Dense(l3, activation=activation),
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss='mse'
        )
        
        # Quick evaluation
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=30,
            batch_size=int(batch_size),
            verbose=0
        )
        
        return min(history.history['val_loss'])
    
    # Run optimization
    result = gp_minimize(
        func=objective,
        dimensions=space,
        n_calls=50,
        random_state=42
    )
    
    print(f"Best score: {result.fun:.4f}")
    print(f"Best parameters: {result.x}")
    
    return result
```

## Performance Evaluation

### 1. Training Metrics Analysis

```python
def analyze_training_performance(history):
    """Detailed training performance analysis"""
    
    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    axes[0,0].plot(history.history['loss'], label='Training Loss')
    axes[0,0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0,0].set_title('Model Loss')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Loss')
    axes[0,0].legend()
    
    # Learning rate (if available)
    if 'lr' in history.history:
        axes[0,1].plot(history.history['lr'])
        axes[0,1].set_title('Learning Rate')
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].set_ylabel('Learning Rate')
        axes[0,1].set_yscale('log')
    
    # Metrics analysis
    train_loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    # Overfitting detection
    overfitting_epoch = None
    for i in range(10, len(val_loss)):
        if val_loss[i] > val_loss[i-5]:
            overfitting_epoch = i
            break
    
    axes[1,0].axvline(x=overfitting_epoch, color='red', linestyle='--', 
                     label=f'Overfitting starts at epoch {overfitting_epoch}')
    axes[1,0].plot(train_loss, label='Train')
    axes[1,0].plot(val_loss, label='Validation')
    axes[1,0].set_title('Overfitting Analysis')
    axes[1,0].legend()
    
    # Performance statistics
    final_train_loss = train_loss[-1]
    final_val_loss = val_loss[-1]
    best_val_loss = min(val_loss)
    best_epoch = val_loss.index(best_val_loss)
    
    stats_text = f"""Training Statistics:
    Final Train Loss: {final_train_loss:.4f}
    Final Val Loss: {final_val_loss:.4f}
    Best Val Loss: {best_val_loss:.4f}
    Best Epoch: {best_epoch}
    Overfitting: {'Yes' if overfitting_epoch else 'No'}
    """
    
    axes[1,1].text(0.1, 0.5, stats_text, transform=axes[1,1].transAxes,
                  fontsize=12, verticalalignment='center')
    axes[1,1].set_title('Training Statistics')
    axes[1,1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return {
        'final_train_loss': final_train_loss,
        'final_val_loss': final_val_loss,
        'best_val_loss': best_val_loss,
        'best_epoch': best_epoch,
        'overfitting_epoch': overfitting_epoch
    }
```

### 2. Control Performance Testing

```python
def comprehensive_control_evaluation(trained_model):
    """Comprehensive control performance testing"""
    
    from src.evaluator import ModelEvaluator
    from src.system_model import SystemModel
    
    evaluator = ModelEvaluator(trained_model)
    
    # Define test scenarios
    test_scenarios = [
        {
            'name': 'Step Response',
            'setpoints': [5.0] * 100 + [7.0] * 100 + [4.0] * 100,
            'metrics': ['settling_time', 'overshoot', 'steady_state_error']
        },
        {
            'name': 'Sine Tracking',
            'setpoints': [5.0 + 2.0 * np.sin(0.05 * i) for i in range(300)],
            'metrics': ['tracking_error', 'phase_lag']
        },
        {
            'name': 'Random Steps',
            'setpoints': np.random.choice([3.0, 5.0, 7.0, 9.0], size=400),
            'metrics': ['robustness', 'adaptation_speed']
        },
        {
            'name': 'Disturbance Rejection',
            'setpoints': [6.0] * 300,
            'add_disturbance': True,
            'metrics': ['disturbance_rejection', 'recovery_time']
        }
    ]
    
    results = {}
    
    for scenario in test_scenarios:
        print(f"\nTesting {scenario['name']}...")
        
        # Run scenario
        scenario_results = evaluator.evaluate_control_performance([scenario])
        results[scenario['name']] = scenario_results
        
        # Print key metrics
        for metric in scenario['metrics']:
            if metric in scenario_results:
                print(f"  {metric}: {scenario_results[metric]:.4f}")
    
    return results
```

## Best Practices

### 1. Data Preparation Best Practices

```python
# ✅ DO: Diverse training scenarios
scenarios = [
    'step_response', 'sine_tracking', 'ramp_following',
    'random_walk', 'disturbance_rejection', 'noise_robustness'
]

# ✅ DO: Proper data normalization
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

# ✅ DO: Validation set from different scenarios
# Train on steps, validate on sine waves

# ❌ DON'T: Only use step responses for training
# ❌ DON'T: Ignore control signal limits in training data
# ❌ DON'T: Use future information (data leakage)
```

### 2. Model Architecture Best Practices

```python
# ✅ DO: Start simple and add complexity gradually
def progressive_architecture_search():
    architectures = [
        [32, 16],           # Simple
        [64, 32],           # Medium
        [128, 64, 32],      # Complex
        [256, 128, 64, 32]  # Very complex
    ]
    
    for arch in architectures:
        model = create_model(arch)
        score = evaluate_model(model)
        if score < threshold:
            return arch

# ✅ DO: Use appropriate activation functions
# ReLU for hidden layers, linear for output

# ✅ DO: Add regularization to prevent overfitting
model.add(Dropout(0.2))
model.add(tf.keras.regularizers.l2(0.001))

# ❌ DON'T: Make the model unnecessarily complex
# ❌ DON'T: Use sigmoid/tanh for control outputs (can saturate)
```

### 3. Training Best Practices

```python
# ✅ DO: Use appropriate callbacks
callbacks = [
    EarlyStopping(patience=20, restore_best_weights=True),
    ReduceLROnPlateau(patience=10, factor=0.5),
    ModelCheckpoint(save_best_only=True)
]

# ✅ DO: Monitor multiple metrics
metrics = ['mse', 'mae', 'control_stability', 'tracking_error']

# ✅ DO: Use proper learning rate scheduling
initial_lr = 0.001
decay_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_lr, decay_steps=1000, decay_rate=0.9
)

# ❌ DON'T: Train for too many epochs without validation
# ❌ DON'T: Ignore early stopping signals
# ❌ DON'T: Use learning rates that are too high/low
```

### 4. Evaluation Best Practices

```python
# ✅ DO: Test on unseen scenarios
test_scenarios = generate_new_scenarios(different_from_training=True)

# ✅ DO: Use control-specific metrics
metrics = [
    'tracking_error',      # How well it follows setpoints
    'settling_time',       # Response speed
    'overshoot',          # Stability
    'control_effort',     # Energy efficiency
    'robustness'          # Disturbance rejection
]

# ✅ DO: Long-term stability testing
run_scenario(duration=10000_steps)

# ❌ DON'T: Only test on training-like scenarios
# ❌ DON'T: Ignore real-world constraints (actuator limits, noise)
```

## Troubleshooting

### Common Training Problems

#### 1. Model Not Converging

```python
# Symptoms: Loss plateaus, no improvement
# Solutions:
def fix_convergence_issues():
    # 1. Check learning rate
    if learning_rate > 0.01:
        learning_rate = 0.001  # Reduce
    
    # 2. Verify data preprocessing
    assert np.all(np.isfinite(X_train)), "Training data contains NaN/inf"
    
    # 3. Check model complexity
    if model_too_simple:
        add_more_layers()
    elif model_too_complex:
        reduce_complexity()
    
    # 4. Data quality
    ensure_diverse_training_scenarios()
    
    # 5. Loss function
    try_different_loss_functions()
```

#### 2. Overfitting

```python
# Symptoms: Train loss << validation loss
# Solutions:
def fix_overfitting():
    # 1. Add regularization
    model.add(Dropout(0.3))
    model.add(tf.keras.regularizers.l2(0.01))
    
    # 2. More training data
    generate_more_diverse_scenarios()
    
    # 3. Early stopping
    callbacks.append(EarlyStopping(patience=15))
    
    # 4. Reduce model complexity
    reduce_hidden_layers()
    
    # 5. Data augmentation
    apply_data_augmentation()
```

#### 3. Unstable Control

```python
# Symptoms: Control oscillates, system unstable
# Solutions:
def fix_control_instability():
    # 1. Add stability penalty to loss
    def stable_loss(y_true, y_pred):
        mse = tf.keras.losses.mse(y_true, y_pred)
        stability_penalty = tf.reduce_mean(tf.square(y_pred))
        return mse + 0.1 * stability_penalty
    
    # 2. Limit control output range
    def clip_control_output(y_pred):
        return tf.clip_by_value(y_pred, -5.0, 5.0)
    
    # 3. Smooth control transitions
    def smooth_control_loss(y_true, y_pred):
        mse = tf.keras.losses.mse(y_true, y_pred)
        smoothness = tf.reduce_mean(tf.square(y_pred[1:] - y_pred[:-1]))
        return mse + 0.05 * smoothness
    
    # 4. More conservative training
    use_lower_learning_rate()
    train_longer_with_early_stopping()
```

#### 4. Poor Real-world Performance

```python
# Symptoms: Good in simulation, poor in practice
# Solutions:
def improve_real_world_performance():
    # 1. Add realistic noise to training
    add_sensor_noise(level=real_world_noise_level)
    add_actuator_limitations()
    
    # 2. Include model uncertainties
    add_model_parameter_variations()
    
    # 3. Domain adaptation
    fine_tune_on_real_data()
    
    # 4. Robust training
    use_adversarial_training()
    add_worst_case_scenarios()
```

### Performance Optimization

```python
def optimize_training_performance():
    """Training performance optimization tips"""
    
    # 1. Use mixed precision training
    policy = tf.keras.mixed_precision.Policy('mixed_float16')
    tf.keras.mixed_precision.set_global_policy(policy)
    
    # 2. Optimize data pipeline
    dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    # 3. Use GPU efficiently
    with tf.device('/GPU:0'):
        model.fit(dataset, epochs=100)
    
    # 4. Reduce memory usage
    tf.config.experimental.set_memory_growth(gpu, True)
    
    # 5. Parallel processing
    strategy = tf.distribute.MirroredStrategy()
    with strategy.scope():
        model = create_model()

def optimize_inference_performance():
    """Inference performance optimization"""
    
    # 1. Model quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    # 2. Model pruning
    import tensorflow_model_optimization as tfmot
    pruned_model = tfmot.sparsity.keras.prune_low_magnitude(model)
    
    # 3. Batch predictions
    def batch_predict(inputs, batch_size=32):
        predictions = []
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i+batch_size]
            batch_pred = model.predict(batch)
            predictions.extend(batch_pred)
        return predictions
```

### Debugging Tools

```python
def debug_training():
    """Training debugging utilities"""
    
    # 1. Gradient monitoring
    @tf.function
    def train_step_with_gradient_monitoring(x, y):
        with tf.GradientTape() as tape:
            predictions = model(x)
            loss = loss_fn(y, predictions)
        
        gradients = tape.gradient(loss, model.trainable_variables)
        
        # Check for gradient problems
        for i, grad in enumerate(gradients):
            if grad is not None:
                grad_norm = tf.norm(grad)
                if tf.math.is_nan(grad_norm):
                    print(f"NaN gradient in layer {i}")
                elif grad_norm > 10.0:
                    print(f"Large gradient in layer {i}: {grad_norm}")
        
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss
    
    # 2. Data validation
    def validate_training_data(X, y):
        assert not np.any(np.isnan(X)), "X contains NaN values"
        assert not np.any(np.isnan(y)), "y contains NaN values"
        assert np.all(np.isfinite(X)), "X contains infinite values"
        assert np.all(np.isfinite(y)), "y contains infinite values"
        
        print(f"X shape: {X.shape}, y shape: {y.shape}")
        print(f"X range: [{X.min():.3f}, {X.max():.3f}]")
        print(f"y range: [{y.min():.3f}, {y.max():.3f}]")
    
    # 3. Model inspection
    def inspect_model(model):
        model.summary()
        
        for i, layer in enumerate(model.layers):
            print(f"Layer {i}: {layer.name}")
            if hasattr(layer, 'kernel'):
                weights = layer.get_weights()[0]
                print(f"  Weight range: [{weights.min():.3f}, {weights.max():.3f}]")
                print(f"  Weight std: {weights.std():.3f}")
```

Sekantys žingsniai: sukuriame notebook'us ir baigiame dokumentaciją!
