"""
Unit testai ControllerNetwork klasei

Testuoja neurono tinklo kontrolerio implementaciją.
"""

import unittest
import numpy as np
import tempfile
import os
import sys

# Pridedame src path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from neural_controller import ControllerNetwork, create_custom_loss_function
import tensorflow as tf


class TestControllerNetwork(unittest.TestCase):
    """Test cases ControllerNetwork klasei"""
    
    def setUp(self):
        """Kiekvieno testo setup"""
        self.input_dim = 6
        self.controller = ControllerNetwork(
            input_dim=self.input_dim,
            hidden_layers=[16, 8],
            dropout_rate=0.1
        )
    
    def test_initialization(self):
        """Testuoja kontrolerio inicializaciją"""
        self.assertEqual(self.controller.input_dim, self.input_dim)
        self.assertEqual(self.controller.hidden_layers, [16, 8])
        self.assertEqual(self.controller.dropout_rate, 0.1)
        self.assertIsNone(self.controller.model)
        self.assertFalse(self.controller.is_compiled)
    
    def test_build_model(self):
        """Testuoja modelio kūrimą"""
        self.controller.build_model()
        
        # Patikrinti ar modelis sukurtas
        self.assertIsNotNone(self.controller.model)
        
        # Patikrinti input shape
        self.assertEqual(self.controller.model.input_shape, (None, self.input_dim))
        
        # Patikrinti output shape  
        self.assertEqual(self.controller.model.output_shape, (None, 1))
        
        # Patikrinti sluoksnių skaičių
        # Input + 2 hidden + 2 dropout + 1 output = 6 sluoksniai
        expected_layers = len(self.controller.hidden_layers) * 2 + 1  # hidden + dropout + output
        actual_layers = len([layer for layer in self.controller.model.layers 
                           if 'input' not in layer.name.lower()])
        self.assertEqual(actual_layers, expected_layers)
    
    def test_compile_model(self):
        """Testuoja modelio kompiliavimą"""
        self.controller.compile_model()
        
        # Patikrinti ar modelis sukurtas ir sukompiliuotas
        self.assertIsNotNone(self.controller.model)
        self.assertTrue(self.controller.is_compiled)
        
        # Patikrinti optimizatorių
        self.assertIsInstance(self.controller.model.optimizer, tf.keras.optimizers.Adam)
    
    def test_different_optimizers(self):
        """Testuoja skirtingus optimizatorius"""
        # Adam
        self.controller.compile_model(optimizer='adam', learning_rate=0.01)
        self.assertIsInstance(self.controller.model.optimizer, tf.keras.optimizers.Adam)
        
        # RMSprop
        controller2 = ControllerNetwork(input_dim=6)
        controller2.compile_model(optimizer='rmsprop', learning_rate=0.001)
        self.assertIsInstance(controller2.model.optimizer, tf.keras.optimizers.RMSprop)
    
    def test_prediction_single(self):
        """Testuoja vienkartinius spėjimus"""
        self.controller.compile_model()
        
        # Test duomenys
        state_vector = np.random.randn(self.input_dim)
        prediction = self.controller.predict_single(state_vector)
        
        # Patikrinti rezultatą
        self.assertIsInstance(prediction, float)
        self.assertFalse(np.isnan(prediction))
    
    def test_prediction_batch(self):
        """Testuoja batch spėjimus"""
        self.controller.compile_model()
        
        # Test duomenys
        batch_size = 10
        X_test = np.random.randn(batch_size, self.input_dim)
        predictions = self.controller.predict(X_test)
        
        # Patikrinti rezultatus
        self.assertEqual(predictions.shape, (batch_size, 1))
        self.assertFalse(np.any(np.isnan(predictions)))
    
    def test_training_basic(self):
        """Testuoja bazinį mokymą"""
        self.controller.compile_model()
        
        # Sukuriame test duomenis
        batch_size = 50
        X_train = np.random.randn(batch_size, self.input_dim)
        y_train = np.random.randn(batch_size, 1)
        X_val = np.random.randn(20, self.input_dim)
        y_val = np.random.randn(20, 1)
        
        # Mokymas
        history = self.controller.train(
            X_train, y_train, X_val, y_val,
            epochs=2, batch_size=10
        )
        
        # Patikrinti istoriją
        self.assertIsInstance(history, dict)
        self.assertIn('loss', history)
        self.assertIn('val_loss', history)
        self.assertEqual(len(history['loss']), 2)  # 2 epochs
    
    def test_evaluation(self):
        """Testuoja modelio vertinimą"""
        self.controller.compile_model()
        
        # Test duomenys
        X_test = np.random.randn(30, self.input_dim)
        y_test = np.random.randn(30, 1)
        
        # Evaluation
        results = self.controller.evaluate(X_test, y_test)
        
        # Patikrinti rezultatus
        self.assertIsInstance(results, dict)
        self.assertIn('loss', results)
        for value in results.values():
            self.assertIsInstance(value, float)
            self.assertFalse(np.isnan(value))
    
    def test_save_and_load_model(self):
        """Testuoja modelio išsaugojimą ir įkėlimą"""
        # Sukuriame ir išmokiname modelį
        self.controller.compile_model()
        
        X_train = np.random.randn(20, self.input_dim)
        y_train = np.random.randn(20, 1)
        self.controller.train(X_train, y_train, epochs=1)
        
        # Išsaugome modelį
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, 'test_model.h5')
            self.controller.save_model(model_path)
            
            # Patikrinti ar failai sukurti
            self.assertTrue(os.path.exists(model_path))
            self.assertTrue(os.path.exists(model_path.replace('.h5', '_config.json')))
            
            # Sukuriame naują kontrolerį ir įkeliame modelį
            new_controller = ControllerNetwork()
            new_controller.load_model(model_path)
            
            # Patikrinti ar modelis įkeltas teisingai
            self.assertIsNotNone(new_controller.model)
            self.assertTrue(new_controller.is_compiled)
            self.assertEqual(new_controller.input_dim, self.input_dim)
            
            # Testuojame spėjimus
            test_input = np.random.randn(5, self.input_dim)
            pred1 = self.controller.predict(test_input)
            pred2 = new_controller.predict(test_input)
            
            # Spėjimai turėtų būti vienodi
            np.testing.assert_array_almost_equal(pred1, pred2, decimal=6)
    
    def test_callbacks_creation(self):
        """Testuoja callback'ų kūrimą"""
        callbacks = self.controller.create_callbacks(
            model_checkpoint_path='test_checkpoint.h5',
            early_stopping_patience=10,
            reduce_lr_patience=5
        )
        
        # Patikrinti callback'ų tipus
        self.assertEqual(len(callbacks), 3)  # EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
        
        callback_types = [type(cb).__name__ for cb in callbacks]
        self.assertIn('EarlyStopping', callback_types)
        self.assertIn('ReduceLROnPlateau', callback_types)
        self.assertIn('ModelCheckpoint', callback_types)
    
    def test_model_summary(self):
        """Testuoja modelio santraukos gavimą"""
        # Prieš modelio sukūrimą
        summary = self.controller.get_model_summary()
        self.assertIn("nesurktas", summary.lower())
        
        # Po modelio sukūrimo
        self.controller.build_model()
        summary = self.controller.get_model_summary()
        self.assertIsNone(summary)  # model.summary() grąžina None, bet spausdina
    
    def test_different_architectures(self):
        """Testuoja skirtingas architektūras"""
        # Mažas tinklas
        small_controller = ControllerNetwork(
            input_dim=4,
            hidden_layers=[8],
            dropout_rate=0.0
        )
        small_controller.build_model()
        self.assertEqual(small_controller.model.input_shape, (None, 4))
        
        # Didelis tinklas
        large_controller = ControllerNetwork(
            input_dim=10,
            hidden_layers=[128, 64, 32, 16],
            dropout_rate=0.3
        )
        large_controller.build_model()
        self.assertEqual(large_controller.model.input_shape, (None, 10))
    
    def test_prediction_without_training(self):
        """Testuoja spėjimus be mokymo"""
        self.controller.compile_model()
        
        # Spėjimas su neišmokytu modeliu
        X_test = np.random.randn(5, self.input_dim)
        predictions = self.controller.predict(X_test)
        
        # Turėtų veikti, bet rezultatai bus random
        self.assertEqual(predictions.shape, (5, 1))
        self.assertFalse(np.any(np.isnan(predictions)))


class TestCustomLossFunction(unittest.TestCase):
    """Testuoja custom loss funkcijas"""
    
    def test_control_loss_function(self):
        """Testuoja control loss funkcijos kūrimą"""
        loss_fn = create_custom_loss_function(lambda_stability=0.2)
        
        # Test duomenys
        y_true = tf.constant([[1.0], [2.0], [0.5]], dtype=tf.float32)
        y_pred = tf.constant([[1.1], [1.9], [0.6]], dtype=tf.float32)
        
        # Apskaičiuojame loss
        loss_value = loss_fn(y_true, y_pred)
        
        # Patikrinti rezultatą
        self.assertIsInstance(loss_value.numpy(), float)
        self.assertFalse(np.isnan(loss_value.numpy()))
        self.assertGreater(loss_value.numpy(), 0)
    
    def test_control_loss_stability_term(self):
        """Testuoja stability termino poveikį"""
        # Loss be stability termino
        loss_fn_low = create_custom_loss_function(lambda_stability=0.0)
        
        # Loss su stability terminu
        loss_fn_high = create_custom_loss_function(lambda_stability=1.0)
        
        y_true = tf.constant([[0.0], [0.0]], dtype=tf.float32)
        y_pred = tf.constant([[2.0], [3.0]], dtype=tf.float32)  # Didelis control effort
        
        loss_low = loss_fn_low(y_true, y_pred)
        loss_high = loss_fn_high(y_true, y_pred)
        
        # Su stability terminu loss turėtų būti didesnis
        self.assertGreater(loss_high.numpy(), loss_low.numpy())


class TestControllerNetworkErrorHandling(unittest.TestCase):
    """Testuoja error handling"""
    
    def test_prediction_without_model(self):
        """Testuoja spėjimą be modelio"""
        controller = ControllerNetwork()
        
        with self.assertRaises(ValueError):
            controller.predict(np.random.randn(5, 6))
    
    def test_evaluation_without_model(self):
        """Testuoja evaluation be modelio"""
        controller = ControllerNetwork()
        
        with self.assertRaises(ValueError):
            controller.evaluate(np.random.randn(5, 6), np.random.randn(5, 1))
    
    def test_save_without_model(self):
        """Testuoja išsaugojimą be modelio"""
        controller = ControllerNetwork()
        
        with self.assertRaises(ValueError):
            controller.save_model('test.h5')
    
    def test_load_nonexistent_model(self):
        """Testuoja neegzistuojančio modelio įkėlimą"""
        controller = ControllerNetwork()
        
        with self.assertRaises(FileNotFoundError):
            controller.load_model('nonexistent_model.h5')


if __name__ == '__main__':
    unittest.main()
