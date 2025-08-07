"""
Modelio mokymo modulis

Šis modulis implementuoja neurono tinklo mokymo logiką ir valdymą.
"""

import numpy as np
import logging
from typing import Dict, Optional, Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

from .neural_controller import ControllerNetwork, create_custom_loss_function
from .data_generator import DataGenerator

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Modelio mokymo ir validacijos klasė
    """
    
    def __init__(self, 
                 controller: Optional[ControllerNetwork] = None,
                 random_seed: int = 42):
        """
        Inicializuoja modelio trainerį
        
        Args:
            controller: ControllerNetwork objektas
            random_seed: Atsitiktinių skaičių seed
        """
        self.controller = controller
        self.random_seed = random_seed
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_data_scaled = False
        
        # Set seeds for reproducibility
        np.random.seed(random_seed)
        
        logger.info(f"ModelTrainer inicializuotas su seed={random_seed}")
    
    def prepare_data(self, 
                    dataset: Dict,
                    test_size: float = 0.2,
                    val_size: float = 0.2,
                    scale_features: bool = True) -> Tuple[np.ndarray, ...]:
        """
        Paruošia duomenis mokymui
        
        Args:
            dataset: Duomenų rinkinys iš DataGenerator
            test_size: Test duomenų dalis
            val_size: Validation duomenų dalis iš train duomenų
            scale_features: Ar normalizuoti duomenis
            
        Returns:
            Tuple su train/val/test duomenimis
        """
        X = dataset['X']
        y = dataset['y'].reshape(-1, 1)  # Ensure 2D shape
        
        logger.info(f"Pradinis duomenų dydis: X={X.shape}, y={y.shape}")
        
        # Split into train+val and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed
        )
        
        # Split train+val into train and val
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=self.random_seed
        )
        
        logger.info(f"Duomenų padalijimas:")
        logger.info(f"  Train: X={X_train.shape}, y={y_train.shape}")
        logger.info(f"  Val: X={X_val.shape}, y={y_val.shape}")  
        logger.info(f"  Test: X={X_test.shape}, y={y_test.shape}")
        
        # Scale features if requested
        if scale_features:
            X_train = self.scaler_X.fit_transform(X_train)
            X_val = self.scaler_X.transform(X_val)
            X_test = self.scaler_X.transform(X_test)
            
            y_train = self.scaler_y.fit_transform(y_train)
            y_val = self.scaler_y.transform(y_val)
            y_test = self.scaler_y.transform(y_test)
            
            self.is_data_scaled = True
            logger.info("Duomenys normalizuoti")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_training_pipeline(self,
                                num_sequences: int = 1000,
                                sequence_length: int = 200,
                                noise_level: float = 0.0,
                                **data_params) -> Dict:
        """
        Sukuria pilną mokymo pipeline
        
        Args:
            num_sequences: Duomenų sekų skaičius
            sequence_length: Sekos ilgis
            noise_level: Triukšmo lygis
            **data_params: Papildomi duomenų parametrai
            
        Returns:
            Paruošti duomenys mokymui
        """
        logger.info("Pradedamas duomenų generavimas...")
        
        # Generate training data
        generator = DataGenerator(random_seed=self.random_seed)
        dataset = generator.generate_training_data(
            num_sequences=num_sequences,
            sequence_length=sequence_length,
            noise_level=noise_level
        )
        
        logger.info(f"Sugeneruoti duomenys: {dataset['X'].shape}")
        
        # Prepare data for training
        data_splits = self.prepare_data(dataset, **data_params)
        
        return {
            'dataset': dataset,
            'splits': data_splits,
            'generator': generator
        }
    
    def train_model(self,
                   X_train: np.ndarray,
                   y_train: np.ndarray, 
                   X_val: np.ndarray,
                   y_val: np.ndarray,
                   model_config: Optional[Dict] = None,
                   training_config: Optional[Dict] = None,
                   save_path: Optional[str] = None) -> Dict:
        """
        Mokyti modelį su duomenimis
        
        Args:
            X_train, y_train: Mokymo duomenys
            X_val, y_val: Validacijos duomenys
            model_config: Modelio konfigūracija
            training_config: Mokymo konfigūracija
            save_path: Kelias modelio išsaugojimui
            
        Returns:
            Mokymosi istorija ir rezultatai
        """
        # Default configurations
        default_model_config = {
            'input_dim': X_train.shape[1],
            'hidden_layers': [64, 32, 16],
            'dropout_rate': 0.2
        }
        
        default_training_config = {
            'epochs': 100,
            'batch_size': 32,
            'learning_rate': 0.001,
            'early_stopping_patience': 20,
            'reduce_lr_patience': 10
        }
        
        # Update with provided configs
        model_config = {**default_model_config, **(model_config or {})}
        training_config = {**default_training_config, **(training_config or {})}
        
        logger.info(f"Model config: {model_config}")
        logger.info(f"Training config: {training_config}")
        
        # Create or use existing controller
        if self.controller is None:
            self.controller = ControllerNetwork(**model_config)
        
        # Compile model
        self.controller.compile_model(
            learning_rate=training_config['learning_rate']
        )
        
        # Create callbacks
        callbacks_list = self.controller.create_callbacks(
            model_checkpoint_path=save_path,
            early_stopping_patience=training_config['early_stopping_patience'],
            reduce_lr_patience=training_config['reduce_lr_patience']
        )
        
        logger.info("Pradedamas modelio mokymas...")
        
        # Train model
        history = self.controller.train(
            X_train, y_train,
            X_val, y_val,
            epochs=training_config['epochs'],
            batch_size=training_config['batch_size'],
            callbacks_list=callbacks_list
        )
        
        # Save model if path provided
        if save_path:
            self.controller.save_model(save_path)
        
        return {
            'history': history,
            'model_config': model_config,
            'training_config': training_config,
            'final_val_loss': min(history['val_loss']) if 'val_loss' in history else None
        }
    
    def hyperparameter_search(self,
                             X_train: np.ndarray,
                             y_train: np.ndarray,
                             X_val: np.ndarray, 
                             y_val: np.ndarray,
                             param_grid: Dict,
                             max_trials: int = 10) -> Dict:
        """
        Atlieka hiperparametrų paiešką
        
        Args:
            X_train, y_train: Mokymo duomenys
            X_val, y_val: Validacijos duomenys
            param_grid: Parametrų gridai
            max_trials: Maksimalus bandymų skaičius
            
        Returns:
            Geriausi parametrai ir rezultatai
        """
        logger.info(f"Pradedama hiperparametrų paieška su {max_trials} bandymais")
        
        best_score = float('inf')
        best_params = None
        best_history = None
        trial_results = []
        
        for trial in range(max_trials):
            logger.info(f"Trial {trial + 1}/{max_trials}")
            
            # Sample random parameters
            trial_params = {}
            for param, values in param_grid.items():
                if isinstance(values, list):
                    trial_params[param] = np.random.choice(values)
                elif isinstance(values, tuple) and len(values) == 2:
                    # Assume (min, max) range
                    trial_params[param] = np.random.uniform(values[0], values[1])
            
            try:
                # Create new controller for this trial
                controller = ControllerNetwork(
                    input_dim=X_train.shape[1],
                    hidden_layers=trial_params.get('hidden_layers', [64, 32, 16]),
                    dropout_rate=trial_params.get('dropout_rate', 0.2)
                )
                
                # Compile and train
                controller.compile_model(
                    learning_rate=trial_params.get('learning_rate', 0.001)
                )
                
                history = controller.train(
                    X_train, y_train,
                    X_val, y_val,
                    epochs=trial_params.get('epochs', 50),
                    batch_size=trial_params.get('batch_size', 32),
                    callbacks_list=controller.create_callbacks(early_stopping_patience=10)
                )
                
                # Evaluate performance
                final_val_loss = min(history['val_loss'])
                
                trial_results.append({
                    'trial': trial + 1,
                    'params': trial_params,
                    'val_loss': final_val_loss,
                    'history': history
                })
                
                # Check if this is the best so far
                if final_val_loss < best_score:
                    best_score = final_val_loss
                    best_params = trial_params.copy()
                    best_history = history
                    self.controller = controller  # Save best controller
                
                logger.info(f"Trial {trial + 1} val_loss: {final_val_loss:.6f}")
                
            except Exception as e:
                logger.error(f"Trial {trial + 1} failed: {e}")
                continue
        
        logger.info(f"Hiperparametrų paieška baigta. Geriausias val_loss: {best_score:.6f}")
        logger.info(f"Geriausi parametrai: {best_params}")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'best_history': best_history,
            'all_trials': trial_results
        }
    
    def save_preprocessing_artifacts(self, save_dir: str) -> None:
        """
        Išsaugo preprocessing artefaktus (scalers)
        
        Args:
            save_dir: Katalogo kelias
        """
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        if self.is_data_scaled:
            joblib.dump(self.scaler_X, os.path.join(save_dir, 'scaler_X.pkl'))
            joblib.dump(self.scaler_y, os.path.join(save_dir, 'scaler_y.pkl'))
            logger.info(f"Preprocessing artefaktai išsaugoti: {save_dir}")
    
    def load_preprocessing_artifacts(self, save_dir: str) -> None:
        """
        Įkelia preprocessing artefaktus
        
        Args:
            save_dir: Katalogo kelias
        """
        scaler_X_path = os.path.join(save_dir, 'scaler_X.pkl')
        scaler_y_path = os.path.join(save_dir, 'scaler_y.pkl')
        
        if os.path.exists(scaler_X_path) and os.path.exists(scaler_y_path):
            self.scaler_X = joblib.load(scaler_X_path)
            self.scaler_y = joblib.load(scaler_y_path)
            self.is_data_scaled = True
            logger.info(f"Preprocessing artefaktai įkelti iš: {save_dir}")
        else:
            logger.warning(f"Preprocessing artefaktai nerasti: {save_dir}")
    
    def predict_with_scaling(self, X: np.ndarray) -> np.ndarray:
        """
        Prognozuoja su duomenų skaliavimu
        
        Args:
            X: Įėjimo duomenys
            
        Returns:
            Prognozės originalius skalėse
        """
        if self.controller is None:
            raise ValueError("Kontroleris dar neišmokytas")
        
        # Scale input if needed
        if self.is_data_scaled:
            X_scaled = self.scaler_X.transform(X)
        else:
            X_scaled = X
        
        # Predict
        y_pred_scaled = self.controller.predict(X_scaled)
        
        # Inverse scale output if needed
        if self.is_data_scaled:
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
        else:
            y_pred = y_pred_scaled
        
        return y_pred


if __name__ == "__main__":
    # Testavimo kodas
    logging.basicConfig(level=logging.INFO)
    
    # Sukuriame trainer
    trainer = ModelTrainer()
    
    # Sukuriame test duomenis
    pipeline_data = trainer.create_training_pipeline(
        num_sequences=100,
        sequence_length=50
    )
    
    X_train, X_val, X_test, y_train, y_val, y_test = pipeline_data['splits']
    
    # Mokymas
    results = trainer.train_model(
        X_train, y_train, X_val, y_val,
        training_config={'epochs': 10}
    )
    
    print(f"Mokymas baigtas. Geriausias val_loss: {results['final_val_loss']:.6f}")
