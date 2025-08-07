"""
Neurono tinklo kontrolerio implementacija

Šis modulis implementuoja neurono tinklo architektūrą valdymo signalų generavimui.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import numpy as np
from typing import Optional, Dict, List, Tuple
import logging
import json
import os

logger = logging.getLogger(__name__)


class ControllerNetwork:
    """
    Neurono tinklo kontrolerio klasė
    """
    
    def __init__(self, 
                 input_dim: int = 6,  # [y_prev, y_prev2, x_prev, x_prev2, z_prev, y_target]
                 hidden_layers: List[int] = [64, 32, 16],
                 dropout_rate: float = 0.2,
                 activation: str = 'relu',
                 output_activation: str = 'linear'):
        """
        Inicializuoja neurono tinklo kontrolerį
        
        Args:
            input_dim: Įėjimo dimensijos
            hidden_layers: Paslėptų sluoksnių neuronų skaičiai
            dropout_rate: Dropout koeficientas
            activation: Aktyvacijos funkcija paslėptiems sluoksniams
            output_activation: Išėjimo sluoksnio aktyvacijos funkcija
        """
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.activation = activation
        self.output_activation = output_activation
        
        self.model = None
        self.training_history = None
        self.is_compiled = False
        
        logger.info(f"ControllerNetwork sukurtas su {input_dim} įėjimais")
    
    def build_model(self) -> None:
        """
        Sukuria neurono tinklo architektūrą
        """
        model = models.Sequential()
        
        # Įėjimo sluoksnis
        model.add(layers.Input(shape=(self.input_dim,)))
        
        # Paslėpti sluoksniai
        for i, units in enumerate(self.hidden_layers):
            model.add(layers.Dense(
                units, 
                activation=self.activation,
                kernel_initializer='he_normal',
                name=f'hidden_{i+1}'
            ))
            
            # Pridedame Dropout regularizacijai
            if self.dropout_rate > 0:
                model.add(layers.Dropout(self.dropout_rate, name=f'dropout_{i+1}'))
        
        # Išėjimo sluoksnis (vienas neuron - x rekomendacija)
        model.add(layers.Dense(
            1, 
            activation=self.output_activation,
            name='output'
        ))
        
        self.model = model
        logger.info(f"Modelis sukurtas su {model.count_params()} parametrų")
        
    def compile_model(self, 
                     optimizer: str = 'adam',
                     learning_rate: float = 0.001,
                     loss: str = 'mse',
                     metrics: List[str] = ['mae']) -> None:
        """
        Kompiliuoja modelį
        
        Args:
            optimizer: Optimizatorius
            learning_rate: Mokymosi greitis
            loss: Nuostolių funkcija
            metrics: Papildomos metrikos
        """
        if self.model is None:
            self.build_model()
        
        # Sukuriame optimizatorių su learning rate
        if optimizer == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'rmsprop':
            opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            opt = optimizer
            
        self.model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics
        )
        
        self.is_compiled = True
        logger.info(f"Modelis sukompiliuotas su {optimizer} optimizatoriumi")
    
    def create_callbacks(self, 
                        model_checkpoint_path: Optional[str] = None,
                        early_stopping_patience: int = 20,
                        reduce_lr_patience: int = 10) -> List[callbacks.Callback]:
        """
        Sukuria callback'us mokymui
        
        Args:
            model_checkpoint_path: Kelias modelio checkpoint išsaugojimui
            early_stopping_patience: Early stopping kantrybė
            reduce_lr_patience: Learning rate mažinimo kantrybė
            
        Returns:
            Callback'ų sąrašas
        """
        callback_list = []
        
        # Early stopping
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        callback_list.append(early_stop)
        
        # Learning rate reduction
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1
        )
        callback_list.append(reduce_lr)
        
        # Model checkpoint
        if model_checkpoint_path:
            checkpoint = callbacks.ModelCheckpoint(
                model_checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
            callback_list.append(checkpoint)
        
        return callback_list
    
    def train(self, 
              X_train: np.ndarray, 
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 32,
              callbacks_list: Optional[List] = None) -> Dict:
        """
        Mokyti modelį
        
        Args:
            X_train: Mokymo duomenų įėjimai
            y_train: Mokymo duomenų išėjimai  
            X_val: Validacijos duomenų įėjimai
            y_val: Validacijos duomenų išėjimai
            epochs: Epochų skaičius
            batch_size: Batch dydis
            callbacks_list: Callback'ų sąrašas
            
        Returns:
            Mokymosi istorija
        """
        if not self.is_compiled:
            self.compile_model()
        
        # Paruošiame validacijos duomenis
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Mokymas
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1,
            shuffle=True
        )
        
        self.training_history = history.history
        logger.info(f"Mokymas baigtas po {len(history.history['loss'])} epochų")
        
        return self.training_history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Prognozuoja valdymo signalus
        
        Args:
            X: Įėjimo duomenys
            
        Returns:
            Prognozuoti valdymo signalai
        """
        if self.model is None:
            raise ValueError("Modelis dar neišmokytas arba neįkeltas")
        
        return self.model.predict(X)
    
    def predict_single(self, state_vector: np.ndarray) -> float:
        """
        Prognozuoja vieną valdymo signalą
        
        Args:
            state_vector: Sistemos būsenos vektorius
            
        Returns:
            Prognozuotas valdymo signalas
        """
        # Pridedame batch dimensiją
        X = state_vector.reshape(1, -1)
        prediction = self.predict(X)
        return float(prediction[0, 0])
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Įvertina modelio performance
        
        Args:
            X_test: Test duomenų įėjimai
            y_test: Test duomenų išėjimai
            
        Returns:
            Evaluation metrikos
        """
        if self.model is None:
            raise ValueError("Modelis dar neišmokytas arba neįkeltas")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        # Suformuojame rezultatus
        metric_names = ['loss'] + self.model.metrics_names[1:]  # Praleisti loss dublikatą
        evaluation_results = dict(zip(metric_names, results))
        
        logger.info(f"Evaluation rezultatai: {evaluation_results}")
        return evaluation_results
    
    def save_model(self, model_path: str, save_history: bool = True) -> None:
        """
        Išsaugo modelį
        
        Args:
            model_path: Kelias modelio išsaugojimui
            save_history: Ar išsaugoti mokymosi istoriją
        """
        if self.model is None:
            raise ValueError("Nėra modelio kurį išsaugoti")
        
        # Išsaugome modelį
        self.model.save(model_path)
        
        # Išsaugome konfigūraciją
        config = {
            'input_dim': self.input_dim,
            'hidden_layers': self.hidden_layers,
            'dropout_rate': self.dropout_rate,
            'activation': self.activation,
            'output_activation': self.output_activation
        }
        
        config_path = model_path.replace('.h5', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Išsaugome mokymosi istoriją
        if save_history and self.training_history:
            history_path = model_path.replace('.h5', '_history.json')
            with open(history_path, 'w') as f:
                json.dump(self.training_history, f, indent=2)
        
        logger.info(f"Modelis išsaugotas: {model_path}")
    
    def load_model(self, model_path: str) -> None:
        """
        Įkelia modelį
        
        Args:
            model_path: Kelias modelio įkėlimui
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelio failas nerastas: {model_path}")
        
        self.model = models.load_model(model_path)
        self.is_compiled = True
        
        # Įkeliame konfigūraciją jei yra
        config_path = model_path.replace('.h5', '_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                self.input_dim = config['input_dim']
                self.hidden_layers = config['hidden_layers']
                self.dropout_rate = config['dropout_rate']
                self.activation = config['activation']
                self.output_activation = config['output_activation']
        
        # Įkeliame mokymosi istoriją jei yra
        history_path = model_path.replace('.h5', '_history.json') 
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                self.training_history = json.load(f)
        
        logger.info(f"Modelis įkeltas: {model_path}")
    
    def get_model_summary(self) -> str:
        """
        Grąžina modelio santrauką
        
        Returns:
            Modelio santrauka string formatu
        """
        if self.model is None:
            return "Modelis dar nesurktas"
        
        return self.model.summary()


def create_custom_loss_function(lambda_stability: float = 0.1):
    """
    Sukuria custom loss funkciją kontrolei
    
    Args:
        lambda_stability: Stabilumo koeficientas
        
    Returns:
        Custom loss funkcija
    """
    def control_loss(y_true, y_pred):
        """
        Custom loss funkcija valdymui
        
        Args:
            y_true: Tikri valdymo signalai
            y_pred: Prognozuoti valdymo signalai
            
        Returns:
            Loss reikšmė
        """
        # Pagrindinė MSE loss
        tracking_error = tf.reduce_mean(tf.square(y_true - y_pred))
        
        # Control effort penalty (stabilumo terminas)
        control_penalty = lambda_stability * tf.reduce_mean(tf.square(y_pred))
        
        return tracking_error + control_penalty
    
    return control_loss


if __name__ == "__main__":
    # Testavimo kodas
    logging.basicConfig(level=logging.INFO)
    
    # Sukuriame test modelį
    controller = ControllerNetwork(input_dim=6, hidden_layers=[32, 16])
    controller.compile_model()
    
    print("Modelio santrauka:")
    print(controller.get_model_summary())
    
    # Test duomenys
    X_test = np.random.randn(100, 6)
    y_test = np.random.randn(100, 1)
    
    # Test prediction
    predictions = controller.predict(X_test[:5])
    print(f"Test predictions: {predictions.flatten()}")
