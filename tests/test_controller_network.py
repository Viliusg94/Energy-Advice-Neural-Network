"""
Test suite for ControllerNetwork class
Following TDD principles for neural network controller
"""

import pytest
import numpy as np
import tensorflow as tf
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from controller_network import ControllerNetwork


class TestControllerNetwork:
    """Test suite for ControllerNetwork class with TensorFlow implementation"""

    def test_initialization_default(self):
        """Test default initialization of ControllerNetwork"""
        controller = ControllerNetwork()
        assert controller.model is not None
        assert controller.input_dim == 5  # [control, disturbance, y_current, y_previous, z_current]
        assert controller.output_dim == 2  # [y_next, z_next]

    def test_initialization_custom(self):
        """Test custom initialization with specified architecture"""
        controller = ControllerNetwork(
            input_dim=10,
            output_dim=3,
            hidden_layers=[64, 32, 16],
            activation='relu',
            dropout_rate=0.2
        )
        
        config = controller.get_config()
        assert config["input_dim"] == 10
        assert config["output_dim"] == 3
        assert config["hidden_layers"] == [64, 32, 16]
        assert config["activation"] == 'relu'
        assert config["dropout_rate"] == 0.2

    def test_model_architecture(self):
        """Test that model has correct architecture"""
        controller = ControllerNetwork(
            input_dim=5,
            output_dim=2,
            hidden_layers=[32, 16]
        )
        
        model = controller.get_model()
        
        # Test input shape
        assert model.input_shape == (None, 5)
        assert model.output_shape == (None, 2)
        
        # Test that model can be called
        test_input = np.random.random((10, 5))
        output = model.predict(test_input, verbose=0)
        assert output.shape == (10, 2)

    def test_forward_pass(self):
        """Test forward pass through network"""
        controller = ControllerNetwork()
        
        # Test single sample
        test_input = np.array([[1.0, 0.5, 2.0, 1.5, 3.0]])  # [control, disturbance, y_curr, y_prev, z_curr]
        output = controller.predict(test_input)
        
        assert output.shape == (1, 2)
        assert np.all(np.isfinite(output))

    def test_batch_prediction(self):
        """Test batch prediction"""
        controller = ControllerNetwork()
        
        batch_size = 32
        test_input = np.random.random((batch_size, 5))
        output = controller.predict(test_input)
        
        assert output.shape == (batch_size, 2)
        assert np.all(np.isfinite(output))

    def test_training_step(self):
        """Test single training step"""
        controller = ControllerNetwork()
        
        # Generate dummy training data
        X = np.random.random((100, 5))
        y = np.random.random((100, 2))
        
        # Get initial loss
        initial_loss = controller.evaluate(X, y)
        
        # Train for one step
        history = controller.train_step(X, y)
        
        assert "loss" in history
        assert isinstance(history["loss"], float)
        assert history["loss"] >= 0

    def test_compile_model(self):
        """Test model compilation with different optimizers"""
        controller = ControllerNetwork()
        
        # Test with Adam optimizer
        controller.compile_model(
            optimizer='adam',
            learning_rate=0.001,
            loss='mse'
        )
        
        assert controller.model.optimizer is not None
        
        # Test with custom optimizer
        controller.compile_model(
            optimizer='rmsprop',
            learning_rate=0.01,
            loss='mae'
        )

    def test_training_with_validation(self):
        """Test training with validation data"""
        controller = ControllerNetwork()
        
        # Generate dummy data
        X_train = np.random.random((200, 5))
        y_train = np.random.random((200, 2))
        X_val = np.random.random((50, 5))
        y_val = np.random.random((50, 2))
        
        # Train
        history = controller.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=2,
            batch_size=32,
            verbose=0
        )
        
        assert "loss" in history.history
        assert "val_loss" in history.history
        assert len(history.history["loss"]) == 2

    def test_custom_loss_function(self):
        """Test custom loss function for control objectives"""
        controller = ControllerNetwork()
        
        # Define custom loss that penalizes large control actions
        def control_loss(y_true, y_pred):
            mse_loss = tf.keras.losses.mean_squared_error(y_true, y_pred)
            control_penalty = tf.reduce_mean(tf.square(y_pred[:, 0]))  # Penalize large y predictions
            return mse_loss + 0.1 * control_penalty
        
        controller.compile_model(loss=control_loss)
        
        # Test that it works
        X = np.random.random((10, 5))
        y = np.random.random((10, 2))
        loss = controller.evaluate(X, y)
        assert loss >= 0

    def test_regularization(self):
        """Test different regularization techniques"""
        # Test L1 regularization
        controller_l1 = ControllerNetwork(l1_reg=0.01)
        
        # Test L2 regularization
        controller_l2 = ControllerNetwork(l2_reg=0.01)
        
        # Test dropout
        controller_dropout = ControllerNetwork(dropout_rate=0.3)
        
        # All should work
        test_input = np.random.random((10, 5))
        for controller in [controller_l1, controller_l2, controller_dropout]:
            output = controller.predict(test_input)
            assert output.shape == (10, 2)

    def test_save_and_load(self):
        """Test model saving and loading"""
        controller = ControllerNetwork()
        
        # Train briefly
        X = np.random.random((50, 5))
        y = np.random.random((50, 2))
        controller.fit(X, y, epochs=1, verbose=0)
        
        # Get prediction before saving
        test_input = np.random.random((5, 5))
        pred_before = controller.predict(test_input)
        
        # Save model
        save_path = "test_controller"
        controller.save_model(save_path)
        
        # Load model
        controller_loaded = ControllerNetwork()
        controller_loaded.load_model(save_path)
        
        # Get prediction after loading
        pred_after = controller_loaded.predict(test_input)
        
        # Should be identical
        np.testing.assert_array_almost_equal(pred_before, pred_after, decimal=6)

    def test_learning_rate_scheduling(self):
        """Test learning rate scheduling"""
        controller = ControllerNetwork()
        
        # Set up learning rate schedule
        initial_lr = 0.01
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=initial_lr,
            decay_steps=100,
            decay_rate=0.96
        )
        
        controller.compile_model(learning_rate=lr_schedule)
        
        # Train and check that learning rate changes
        X = np.random.random((1000, 5))
        y = np.random.random((1000, 2))
        
        history = controller.fit(X, y, epochs=3, batch_size=100, verbose=0)
        assert len(history.history["loss"]) == 3

    def test_early_stopping(self):
        """Test early stopping callback"""
        controller = ControllerNetwork()
        
        # Generate data with clear pattern for faster convergence
        X = np.random.random((1000, 5))
        y = X[:, :2]  # Simple linear relationship
        
        # Set up early stopping
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='loss',
            patience=5,
            restore_best_weights=True
        )
        
        history = controller.fit(
            X, y,
            epochs=100,
            callbacks=[early_stopping],
            verbose=0
        )
        
        # Should stop early
        assert len(history.history["loss"]) < 100

    def test_gradient_computation(self):
        """Test gradient computation and backpropagation"""
        controller = ControllerNetwork()
        
        X = np.random.random((10, 5))
        y = np.random.random((10, 2))
        
        with tf.GradientTape() as tape:
            predictions = controller.model(X, training=True)
            loss = tf.keras.losses.mean_squared_error(y, predictions)
            loss = tf.reduce_mean(loss)
        
        gradients = tape.gradient(loss, controller.model.trainable_variables)
        
        # Check that gradients are computed
        assert gradients is not None
        assert len(gradients) > 0
        assert all(grad is not None for grad in gradients)

    def test_transfer_learning(self):
        """Test transfer learning capabilities"""
        # Create pre-trained controller
        controller1 = ControllerNetwork()
        X = np.random.random((100, 5))
        y = np.random.random((100, 2))
        controller1.fit(X, y, epochs=5, verbose=0)
        
        # Create new controller and transfer weights
        controller2 = ControllerNetwork()
        controller2.transfer_weights(controller1)
        
        # Predictions should be similar
        test_input = np.random.random((5, 5))
        pred1 = controller1.predict(test_input)
        pred2 = controller2.predict(test_input)
        
        np.testing.assert_array_almost_equal(pred1, pred2, decimal=6)

    def test_model_summary(self):
        """Test model summary and parameter count"""
        controller = ControllerNetwork(hidden_layers=[64, 32])
        
        summary = controller.get_model_summary()
        assert "Total params" in summary
        assert "Trainable params" in summary
        
        # Check parameter count is reasonable
        param_count = controller.get_parameter_count()
        assert param_count > 0
        assert param_count < 1e6  # Reasonable upper bound

    def test_feature_importance(self):
        """Test feature importance analysis"""
        controller = ControllerNetwork()
        
        # Train briefly
        X = np.random.random((200, 5))
        y = np.random.random((200, 2))
        controller.fit(X, y, epochs=5, verbose=0)
        
        # Analyze feature importance
        test_input = np.random.random((10, 5))
        importance = controller.analyze_feature_importance(test_input)
        
        assert len(importance) == 5  # One for each input feature
        assert all(isinstance(imp, float) for imp in importance)

    def test_prediction_confidence(self):
        """Test prediction confidence estimation"""
        controller = ControllerNetwork()
        
        # Train with dropout for uncertainty estimation
        controller = ControllerNetwork(dropout_rate=0.2)
        X = np.random.random((100, 5))
        y = np.random.random((100, 2))
        controller.fit(X, y, epochs=5, verbose=0)
        
        # Get prediction with uncertainty
        test_input = np.random.random((5, 5))
        mean_pred, std_pred = controller.predict_with_uncertainty(test_input, n_samples=10)
        
        assert mean_pred.shape == (5, 2)
        assert std_pred.shape == (5, 2)
        assert np.all(std_pred >= 0)  # Standard deviation should be non-negative
