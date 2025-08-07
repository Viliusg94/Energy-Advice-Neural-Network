
import tensorflow as tf
import numpy as np

class ControllerNetwork:
    def __init__(self, input_dim=5, output_dim=2, hidden_layers=None, activation='tanh', dropout_rate=0.0, l1_reg=0.0, l2_reg=0.0):
        if hidden_layers is None:
            hidden_layers = [64, 32]
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.dropout_rate = dropout_rate
        self.l1_reg = l1_reg
        self.l2_reg = l2_reg
        self.model = self._build_model()
        
    def _build_model(self):
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(self.input_dim,)))
        
        # Add hidden layers
        for units in self.hidden_layers:
            if self.l1_reg > 0 or self.l2_reg > 0:
                regularizer = tf.keras.regularizers.l1_l2(l1=self.l1_reg, l2=self.l2_reg)
            else:
                regularizer = None
                
            model.add(tf.keras.layers.Dense(units, activation=self.activation, kernel_regularizer=regularizer))
            
            if self.dropout_rate > 0:
                model.add(tf.keras.layers.Dropout(self.dropout_rate))
        
        # Output layer
        model.add(tf.keras.layers.Dense(self.output_dim, activation='linear'))
        
        # Compile with default settings
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
        
    def get_config(self):
        return {
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'hidden_layers': self.hidden_layers,
            'activation': self.activation,
            'dropout_rate': self.dropout_rate
        }
        
    def get_model(self):
        return self.model
        
    def predict(self, X):
        return self.model.predict(X, verbose=0)
        
    def evaluate(self, X, y):
        return self.model.evaluate(X, y, verbose=0)
        
    def train_step(self, X, y):
        history = self.model.fit(X, y, epochs=1, verbose=0)
        return {'loss': history.history['loss'][0]}
        
    def compile_model(self, optimizer='adam', learning_rate=0.001, loss='mse'):
        if isinstance(optimizer, str):
            if optimizer == 'adam':
                opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
            elif optimizer == 'rmsprop':
                opt = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
            else:
                opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        else:
            opt = optimizer
        self.model.compile(optimizer=opt, loss=loss, metrics=['mae'])
        
    def fit(self, X, y, validation_data=None, epochs=10, batch_size=32, verbose=1, callbacks=None):
        return self.model.fit(X, y, validation_data=validation_data, epochs=epochs, batch_size=batch_size, verbose=verbose, callbacks=callbacks)
        
    def save_model(self, filepath):
        self.model.save(filepath)
        
    def load_model(self, filepath):
        self.model = tf.keras.models.load_model(filepath)
        
    def transfer_weights(self, source_controller):
        self.model.set_weights(source_controller.model.get_weights())
        
    def get_model_summary(self):
        import io
        stream = io.StringIO()
        self.model.summary(print_fn=lambda x: stream.write(x + '\n'))
        return stream.getvalue()
        
    def get_parameter_count(self):
        return self.model.count_params()
        
    def analyze_feature_importance(self, X):
        # Simple feature importance using gradients
        with tf.GradientTape() as tape:
            X_tensor = tf.Variable(X.astype(np.float32))
            tape.watch(X_tensor)
            predictions = self.model(X_tensor)
            loss = tf.reduce_mean(predictions)
        
        gradients = tape.gradient(loss, X_tensor)
        importance = tf.reduce_mean(tf.abs(gradients), axis=0).numpy()
        return importance.tolist()
        
    def predict_with_uncertainty(self, X, n_samples=10):
        # Monte Carlo dropout for uncertainty estimation
        predictions = []
        for _ in range(n_samples):
            pred = self.model(X, training=True)  # Enable dropout during prediction
            predictions.append(pred.numpy())
        
        predictions = np.array(predictions)
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        return mean_pred, std_pred

