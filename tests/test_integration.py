"""
Integration testai pilnai sistemai

Testuoja visų komponentų sąveiką ir end-to-end funkcionalumą.
"""

import unittest
import numpy as np
import tempfile
import os
import sys
import time

# Pridedame src path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from system_model import SystemModel
from data_generator import DataGenerator
from neural_controller import ControllerNetwork
from trainer import ModelTrainer
from evaluator import ModelEvaluator
from visualizer import Visualizer
from real_time_controller import RealTimeController


class TestEndToEndWorkflow(unittest.TestCase):
    """Integration testai pilnam workflow"""
    
    def setUp(self):
        """Setup integration testams"""
        self.temp_dir = tempfile.mkdtemp()
        self.random_seed = 42
    
    def tearDown(self):
        """Cleanup po testų"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_complete_training_pipeline(self):
        """Testuoja pilną mokymo pipeline"""
        # 1. Duomenų generavimas
        generator = DataGenerator(random_seed=self.random_seed)
        dataset = generator.generate_training_data(
            num_sequences=50,  # Mažas kiekis testams
            sequence_length=20,
            noise_level=0.01
        )
        
        self.assertIn('X', dataset)
        self.assertIn('y', dataset)
        self.assertGreater(dataset['X'].shape[0], 0)
        
        # 2. Trainer sukūrimas ir duomenų paruošimas
        trainer = ModelTrainer(random_seed=self.random_seed)
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(
            dataset, test_size=0.2, val_size=0.2, scale_features=True
        )
        
        # Patikrinti duomenų formas
        self.assertEqual(X_train.shape[1], X_val.shape[1])
        self.assertEqual(X_train.shape[1], X_test.shape[1])
        self.assertEqual(y_train.shape[1], 1)
        
        # 3. Modelio mokymas
        training_config = {
            'epochs': 5,  # Mažai epochų testams
            'batch_size': 16,
            'learning_rate': 0.01
        }
        
        model_path = os.path.join(self.temp_dir, 'test_model.h5')
        results = trainer.train_model(
            X_train, y_train, X_val, y_val,
            training_config=training_config,
            save_path=model_path
        )
        
        # Patikrinti mokymo rezultatus
        self.assertIn('history', results)
        self.assertIn('loss', results['history'])
        self.assertTrue(os.path.exists(model_path))
        
        # 4. Modelio vertinimas
        evaluator = ModelEvaluator(trainer.controller)
        basic_metrics = evaluator.evaluate_basic_metrics(X_test, y_test)
        
        self.assertIn('mse', basic_metrics)
        self.assertIn('mae', basic_metrics)
        self.assertIsInstance(basic_metrics['mse'], float)
        
        # 5. Kontrolės performance vertinimas
        scenarios = generator.generate_validation_scenarios()
        control_results = evaluator.evaluate_control_performance(
            scenarios, trainer.scaler_X, trainer.scaler_y
        )
        
        self.assertGreater(len(control_results), 0)
        for scenario_name, results in control_results.items():
            self.assertIn('mean_tracking_error', results)
            self.assertIn('y_actual', results)
    
    def test_model_persistence(self):
        """Testuoja modelio išsaugojimą ir įkėlimą"""
        # Sukuriame ir išmokiname modelį
        generator = DataGenerator(random_seed=self.random_seed)
        dataset = generator.generate_training_data(num_sequences=20, sequence_length=10)
        
        trainer = ModelTrainer(random_seed=self.random_seed)
        data_splits = trainer.prepare_data(dataset)
        X_train, X_val, _, y_train, y_val, _ = data_splits
        
        # Mokymas
        model_path = os.path.join(self.temp_dir, 'persistence_test.h5')
        trainer.train_model(
            X_train, y_train, X_val, y_val,
            training_config={'epochs': 2},
            save_path=model_path
        )
        
        # Išsaugome preprocessing artifacts
        trainer.save_preprocessing_artifacts(self.temp_dir)
        
        # Sukuriame naują trainer ir įkeliame modelį
        new_trainer = ModelTrainer()
        new_trainer.load_preprocessing_artifacts(self.temp_dir)
        new_trainer.controller = ControllerNetwork()
        new_trainer.controller.load_model(model_path)
        
        # Testuojame ar spėjimai sutampa
        test_input = X_train[:5]
        pred1 = trainer.predict_with_scaling(test_input)
        pred2 = new_trainer.predict_with_scaling(test_input)
        
        np.testing.assert_array_almost_equal(pred1, pred2, decimal=6)
    
    def test_real_time_controller_integration(self):
        """Testuoja realaus laiko kontrolerio integraciją"""
        # Sukuriame simple kontrolerį
        controller = ControllerNetwork(input_dim=6, hidden_layers=[8])
        controller.compile_model()
        
        # Sukuriame RealTimeController
        rt_controller = RealTimeController(
            controller=controller,
            control_frequency=5.0  # 5 Hz testams
        )
        
        # Testuojame status gavimą
        status = rt_controller.get_status()
        self.assertFalse(status['is_running'])
        self.assertEqual(status['current_setpoint'], 5.0)
        
        # Testuojame setpoint nustatymą
        rt_controller.set_setpoint(7.0)
        
        # Trumpas scenarijus
        scenario = [5.0, 6.0, 5.5]
        results = rt_controller.run_scenario(scenario, step_duration=0.5)
        
        # Patikrinti rezultatus
        self.assertIn('outputs', results)
        self.assertIn('controls', results)
        self.assertGreater(len(results['outputs']), 0)
    
    def test_visualization_integration(self):
        """Testuoja vizualizacijos integracijos"""
        # Sukuriame test duomenis
        generator = DataGenerator(random_seed=self.random_seed)
        scenarios = generator.generate_validation_scenarios()
        
        # Simuliuojame kontrolės rezultatus
        mock_results = {}
        for scenario_name, scenario in scenarios.items():
            if len(scenario['y_setpoints']) > 50:  # Trumpinamas testams
                scenario['y_setpoints'] = scenario['y_setpoints'][:50]
            
            mock_results[scenario_name] = {
                'y_setpoints': scenario['y_setpoints'],
                'y_actual': [y + np.random.normal(0, 0.1) for y in scenario['y_setpoints']],
                'x_control': [np.random.uniform(-1, 1) for _ in scenario['y_setpoints']],
                'z_values': [i * 0.1 for i in range(len(scenario['y_setpoints']))],
                'tracking_errors': [abs(np.random.normal(0, 0.05)) for _ in scenario['y_setpoints']],
                'mean_tracking_error': 0.05,
                'max_tracking_error': 0.2,
                'steady_state_error': 0.03,
                'max_overshoot_percent': 2.0,
                'avg_settling_time': 15.0,
                'control_effort_rms': 0.5
            }
        
        # Testuojame visualizer
        visualizer = Visualizer()
        
        # Test training history plot
        dummy_history = {
            'loss': list(np.random.exponential(scale=1, size=10)),
            'val_loss': list(np.random.exponential(scale=1.2, size=10))
        }
        
        # Testuojame dashboard data kūrimą
        dashboard_data = visualizer.create_dashboard_data(mock_results)
        self.assertIn('scenarios', dashboard_data)
        self.assertGreater(len(dashboard_data['scenarios']), 0)
    
    def test_hyperparameter_search_integration(self):
        """Testuoja hiperparametrų paieškos integraciją"""
        # Mažas duomenų rinkinys
        generator = DataGenerator(random_seed=self.random_seed)
        dataset = generator.generate_training_data(num_sequences=30, sequence_length=15)
        
        trainer = ModelTrainer(random_seed=self.random_seed)
        X_train, X_val, _, y_train, y_val, _ = trainer.prepare_data(dataset)
        
        # Parametrų gridai
        param_grid = {
            'hidden_layers': [[8], [16, 8], [32, 16]],
            'dropout_rate': [0.0, 0.1, 0.2],
            'learning_rate': (0.001, 0.01),
            'batch_size': [16, 32],
            'epochs': [3, 5]  # Mažai epochų testams
        }
        
        # Hiperparametrų paieška
        search_results = trainer.hyperparameter_search(
            X_train, y_train, X_val, y_val,
            param_grid=param_grid,
            max_trials=3  # Tik keli bandymai testams
        )
        
        # Patikrinti rezultatus
        self.assertIn('best_params', search_results)
        self.assertIn('best_score', search_results)
        self.assertIn('all_trials', search_results)
        self.assertEqual(len(search_results['all_trials']), 3)
        self.assertIsInstance(search_results['best_score'], float)
    
    def test_data_flow_consistency(self):
        """Testuoja duomenų srautų nuoseklumą"""
        # 1. Generuojame duomenis
        generator = DataGenerator(random_seed=self.random_seed)
        dataset = generator.generate_training_data(num_sequences=20, sequence_length=30)
        
        original_X_shape = dataset['X'].shape
        original_y_shape = dataset['y'].shape
        
        # 2. Duomenų preprocessing
        trainer = ModelTrainer(random_seed=self.random_seed)
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(dataset)
        
        # Patikrinti duomenų dalių skaičių
        total_samples = X_train.shape[0] + X_val.shape[0] + X_test.shape[0]
        self.assertEqual(total_samples, original_X_shape[0])
        
        # 3. Modelio mokymas
        controller = ControllerNetwork(input_dim=X_train.shape[1])
        controller.compile_model()
        
        history = controller.train(X_train, y_train, X_val, y_val, epochs=2)
        
        # 4. Spėjimų testavimas
        predictions = controller.predict(X_test)
        self.assertEqual(predictions.shape, y_test.shape)
        
        # 5. Sistemal simuliacijos testavimas su spėjimais
        system = SystemModel()
        
        # Imame pirmą test sample
        test_state = X_test[0, :5]  # Pirmieji 5 elementai - sistemos būsena
        target_y = X_test[0, 5]     # Paskutinis elementas - target
        
        # Prognozuojame kontrolės signalą
        predicted_x = controller.predict_single(X_test[0:1].flatten())
        
        # Simuliuojame sistemos atsaką
        y_result, z_result = system.step(predicted_x)
        
        # Rezultatai turi būti validūs skaičiai
        self.assertIsInstance(y_result, float)
        self.assertIsInstance(z_result, float)
        self.assertFalse(np.isnan(y_result))
        self.assertFalse(np.isnan(z_result))


class TestSystemRobustness(unittest.TestCase):
    """Testuoja sistemos atsparumą įvairioms sąlygoms"""
    
    def test_noisy_conditions(self):
        """Testuoja sistemos veikimą su triukšmu"""
        generator = DataGenerator(random_seed=42)
        
        # Duomenys su triukšmu
        dataset_noisy = generator.generate_training_data(
            num_sequences=30,
            sequence_length=20,
            noise_level=0.1  # 10% triukšmas
        )
        
        trainer = ModelTrainer(random_seed=42)
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(dataset_noisy)
        
        # Mokymas su triukšmingu duomenimis
        results = trainer.train_model(
            X_train, y_train, X_val, y_val,
            training_config={'epochs': 3}
        )
        
        # Patikrinti ar mokymas sėkmingas
        self.assertIn('history', results)
        self.assertFalse(np.isnan(results['final_val_loss']))
    
    def test_extreme_setpoints(self):
        """Testuoja sistemą su ekstremaliais setpoints"""
        controller = ControllerNetwork(input_dim=6, hidden_layers=[16])
        controller.compile_model()
        
        rt_controller = RealTimeController(
            controller=controller,
            control_frequency=2.0,
            safety_limits={
                'x_min': -10.0,
                'x_max': 10.0,
                'y_min': -20.0,
                'y_max': 30.0,
                'max_error': 50.0,
                'max_control_change': 5.0
            }
        )
        
        # Ekstremalūs setpoints
        extreme_scenario = [-5.0, 25.0, 0.0, 15.0]
        
        try:
            results = rt_controller.run_scenario(extreme_scenario, step_duration=0.3)
            self.assertIn('outputs', results)
        except Exception as e:
            # Jei klaida, patikrinti ar tai emergency stop
            self.assertIn('emergency', str(e).lower())
    
    def test_long_sequence_performance(self):
        """Testuoja performance su ilgomis sekomis"""
        # Ilga seka
        generator = DataGenerator(random_seed=42)
        long_setpoints = [5.0] * 500 + [7.0] * 500  # 1000 žingsnių
        
        scenario = {'test_long': {'y_setpoints': long_setpoints}}
        
        # Simuliuojame kontrolės rezultatus
        system = SystemModel()
        controller = ControllerNetwork(input_dim=6, hidden_layers=[16])
        controller.compile_model()
        
        results = []
        start_time = time.time()
        
        for i, target in enumerate(long_setpoints[:100]):  # Tik pirmieji 100 testams
            state = system.get_state_vector()
            state_with_target = np.append(state, target)
            
            control = controller.predict_single(state_with_target)
            y_out, z_out = system.step(control)
            
            results.append({
                'y': y_out,
                'x': control,
                'error': abs(target - y_out)
            })
        
        execution_time = time.time() - start_time
        
        # Patikrinti performance
        self.assertLess(execution_time, 10.0)  # Neturi trukti ilgiau nei 10s
        self.assertEqual(len(results), 100)
        
        # Patikrinti stabilumą
        final_errors = [r['error'] for r in results[-10:]]
        avg_final_error = np.mean(final_errors)
        self.assertLess(avg_final_error, 5.0)  # Priimtina klaida


if __name__ == '__main__':
    # Sukonfigūruojame logging testams
    import logging
    logging.basicConfig(level=logging.WARNING)  # Mažiau spam testams
    
    unittest.main()
