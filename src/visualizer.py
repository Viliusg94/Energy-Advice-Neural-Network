"""
Vizualizacijos modulis

Šis modulis implementuoja duomenų ir rezultatų vizualizacijos funkcionalumą.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.subplots as sp
from plotly.offline import plot
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class Visualizer:
    """
    Vizualizacijos ir grafikų generavimo klasė
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Inicializuoja visualizer
        
        Args:
            figsize: Numatytasis grafikų dydis
        """
        self.figsize = figsize
        self.color_palette = sns.color_palette("husl", 10)
        
        logger.info("Visualizer inicializuotas")
    
    def plot_training_history(self, 
                             history: Dict[str, List[float]], 
                             save_path: Optional[str] = None) -> None:
        """
        Vizualizuoja mokymo istoriją
        
        Args:
            history: Mokymo istorija iš ControllerNetwork
            save_path: Kelias grafikui išsaugoti
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Training History', fontsize=16)
        
        # Loss curves
        axes[0, 0].plot(history['loss'], label='Training Loss', color=self.color_palette[0])
        if 'val_loss' in history:
            axes[0, 0].plot(history['val_loss'], label='Validation Loss', color=self.color_palette[1])
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # MAE curves
        if 'mae' in history:
            axes[0, 1].plot(history['mae'], label='Training MAE', color=self.color_palette[2])
            if 'val_mae' in history:
                axes[0, 1].plot(history['val_mae'], label='Validation MAE', color=self.color_palette[3])
            axes[0, 1].set_title('Mean Absolute Error')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('MAE')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate (if available)
        if 'lr' in history:
            axes[1, 0].plot(history['lr'], color=self.color_palette[4])
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Loss zoom (last part of training)
        if len(history['loss']) > 20:
            start_idx = len(history['loss']) // 2
            axes[1, 1].plot(history['loss'][start_idx:], label='Training Loss', color=self.color_palette[0])
            if 'val_loss' in history:
                axes[1, 1].plot(history['val_loss'][start_idx:], label='Validation Loss', color=self.color_palette[1])
            axes[1, 1].set_title('Loss Curves (Second Half)')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved: {save_path}")
        
        plt.show()
    
    def plot_control_performance(self, 
                                scenario_results: Dict[str, Any],
                                scenario_name: str,
                                save_path: Optional[str] = None) -> None:
        """
        Vizualizuoja kontrolės performance vienam scenarijui
        
        Args:
            scenario_results: Scenarijaus rezultatai iš ModelEvaluator
            scenario_name: Scenarijaus pavadinimas
            save_path: Kelias grafikui išsaugoti
        """
        y_setpoints = scenario_results['y_setpoints']
        y_actual = scenario_results['y_actual']
        x_control = scenario_results['x_control']
        z_values = scenario_results['z_values']
        tracking_errors = scenario_results['tracking_errors']
        
        time_steps = np.arange(len(y_setpoints))
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Control Performance: {scenario_name}', fontsize=16)
        
        # Output tracking
        axes[0, 0].plot(time_steps, y_setpoints, 'r--', label='Setpoint', linewidth=2)
        axes[0, 0].plot(time_steps, y_actual, 'b-', label='Actual Output', linewidth=1.5)
        axes[0, 0].set_title('Output Tracking')
        axes[0, 0].set_xlabel('Time Step')
        axes[0, 0].set_ylabel('y(t)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Control signal
        axes[0, 1].plot(time_steps, x_control, 'g-', label='Control Signal', linewidth=1.5)
        axes[0, 1].set_title('Control Signal')
        axes[0, 1].set_xlabel('Time Step')
        axes[0, 1].set_ylabel('x(t)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Tracking error
        axes[1, 0].plot(time_steps, tracking_errors, 'r-', label='Tracking Error', linewidth=1.5)
        axes[1, 0].axhline(y=0.1, color='orange', linestyle='--', alpha=0.7, label='Target (±0.1)')
        axes[1, 0].axhline(y=-0.1, color='orange', linestyle='--', alpha=0.7)
        axes[1, 0].set_title('Tracking Error')
        axes[1, 0].set_xlabel('Time Step')
        axes[1, 0].set_ylabel('|Error|')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Z variable
        axes[1, 1].plot(time_steps, z_values, 'm-', label='z(t)', linewidth=1.5)
        axes[1, 1].set_title('Internal State z(t)')
        axes[1, 1].set_xlabel('Time Step')
        axes[1, 1].set_ylabel('z(t)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Control performance plot saved: {save_path}")
        
        plt.show()
    
    def plot_interactive_control_performance(self, 
                                           scenario_results: Dict[str, Any],
                                           scenario_name: str,
                                           save_path: Optional[str] = None) -> None:
        """
        Sukuria interaktyvų kontrolės performance grafiką su Plotly
        
        Args:
            scenario_results: Scenarijaus rezultatai
            scenario_name: Scenarijaus pavadinimas
            save_path: Kelias HTML failui išsaugoti
        """
        y_setpoints = scenario_results['y_setpoints']
        y_actual = scenario_results['y_actual']
        x_control = scenario_results['x_control']
        z_values = scenario_results['z_values']
        tracking_errors = scenario_results['tracking_errors']
        
        time_steps = np.arange(len(y_setpoints))
        
        # Sukuriame subplots
        fig = sp.make_subplots(
            rows=2, cols=2,
            subplot_titles=('Output Tracking', 'Control Signal', 'Tracking Error', 'Internal State z(t)'),
            vertical_spacing=0.1
        )
        
        # Output tracking
        fig.add_trace(
            go.Scatter(x=time_steps, y=y_setpoints, mode='lines', name='Setpoint', 
                      line=dict(color='red', dash='dash', width=3)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=time_steps, y=y_actual, mode='lines', name='Actual Output',
                      line=dict(color='blue', width=2)),
            row=1, col=1
        )
        
        # Control signal
        fig.add_trace(
            go.Scatter(x=time_steps, y=x_control, mode='lines', name='Control Signal',
                      line=dict(color='green', width=2)),
            row=1, col=2
        )
        
        # Tracking error
        fig.add_trace(
            go.Scatter(x=time_steps, y=tracking_errors, mode='lines', name='Tracking Error',
                      line=dict(color='red', width=2)),
            row=2, col=1
        )
        
        # Target lines for tracking error
        fig.add_hline(y=0.1, line_dash="dash", line_color="orange", 
                     annotation_text="Target (±0.1)", row=2, col=1)
        fig.add_hline(y=-0.1, line_dash="dash", line_color="orange", row=2, col=1)
        
        # Z values
        fig.add_trace(
            go.Scatter(x=time_steps, y=z_values, mode='lines', name='z(t)',
                      line=dict(color='magenta', width=2)),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title=f'Interactive Control Performance: {scenario_name}',
            showlegend=True,
            height=600
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Time Step", row=2, col=1)
        fig.update_xaxes(title_text="Time Step", row=2, col=2)
        fig.update_yaxes(title_text="y(t)", row=1, col=1)
        fig.update_yaxes(title_text="x(t)", row=1, col=2)
        fig.update_yaxes(title_text="|Error|", row=2, col=1)
        fig.update_yaxes(title_text="z(t)", row=2, col=2)
        
        if save_path:
            plot(fig, filename=save_path, auto_open=False)
            logger.info(f"Interactive plot saved: {save_path}")
        else:
            fig.show()
    
    def plot_metrics_comparison(self, 
                               evaluation_results: Dict[str, Dict],
                               save_path: Optional[str] = None) -> None:
        """
        Palygina metrikos skirtingų scenarijų
        
        Args:
            evaluation_results: Evaluation rezultatai iš ModelEvaluator
            save_path: Kelias grafikui išsaugoti
        """
        scenarios = list(evaluation_results.keys())
        metrics_to_plot = [
            'mean_tracking_error', 'max_tracking_error', 'steady_state_error',
            'max_overshoot_percent', 'avg_settling_time', 'control_effort_rms'
        ]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Performance Metrics Comparison Across Scenarios', fontsize=16)
        
        for i, metric in enumerate(metrics_to_plot):
            row = i // 3
            col = i % 3
            
            values = []
            scenario_names = []
            
            for scenario in scenarios:
                if metric in evaluation_results[scenario]:
                    values.append(evaluation_results[scenario][metric])
                    scenario_names.append(scenario)
            
            if values:
                bars = axes[row, col].bar(range(len(values)), values, 
                                         color=self.color_palette[:len(values)])
                axes[row, col].set_title(metric.replace('_', ' ').title())
                axes[row, col].set_xticks(range(len(scenario_names)))
                axes[row, col].set_xticklabels(scenario_names, rotation=45, ha='right')
                axes[row, col].grid(True, alpha=0.3)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[row, col].text(bar.get_x() + bar.get_width()/2., height,
                                       f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison plot saved: {save_path}")
        
        plt.show()
    
    def plot_prediction_vs_actual(self, 
                                 y_true: np.ndarray, 
                                 y_pred: np.ndarray,
                                 title: str = "Predictions vs Actual",
                                 save_path: Optional[str] = None) -> None:
        """
        Vizualizuoja prognozių palyginimą su tikrais duomenimis
        
        Args:
            y_true: Tikri duomenys
            y_pred: Prognozės
            title: Grafiko pavadinimas
            save_path: Kelias išsaugojimui
        """
        plt.figure(figsize=self.figsize)
        
        # Scatter plot
        plt.scatter(y_true, y_pred, alpha=0.6, color=self.color_palette[0])
        
        # Perfect prediction line
        min_val = min(np.min(y_true), np.min(y_pred))
        max_val = max(np.max(y_true), np.max(y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Add R² score
        from sklearn.metrics import r2_score
        r2 = r2_score(y_true.flatten(), y_pred.flatten())
        plt.text(0.05, 0.95, f'R² = {r2:.4f}', transform=plt.gca().transAxes, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Prediction vs actual plot saved: {save_path}")
        
        plt.show()
    
    def plot_residuals(self, 
                      y_true: np.ndarray, 
                      y_pred: np.ndarray,
                      save_path: Optional[str] = None) -> None:
        """
        Vizualizuoja residuals analizę
        
        Args:
            y_true: Tikri duomenys
            y_pred: Prognozės  
            save_path: Kelias išsaugojimui
        """
        residuals = y_true.flatten() - y_pred.flatten()
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred.flatten(), residuals, alpha=0.6, color=self.color_palette[1])
        axes[0].axhline(y=0, color='red', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residuals vs Predicted')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[1].hist(residuals, bins=30, alpha=0.7, color=self.color_palette[2], density=True)
        axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Density')
        axes[1].set_title('Residuals Distribution')
        axes[1].grid(True, alpha=0.3)
        
        # Add normal distribution overlay
        mu, sigma = np.mean(residuals), np.std(residuals)
        x = np.linspace(residuals.min(), residuals.max(), 100)
        normal_dist = (1/(sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        axes[1].plot(x, normal_dist, 'r-', linewidth=2, label='Normal Distribution')
        axes[1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Residuals plot saved: {save_path}")
        
        plt.show()
    
    def create_dashboard_data(self, 
                             evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Paruošia duomenis dashboard kūrimui
        
        Args:
            evaluation_results: Evaluation rezultatai
            
        Returns:
            Duomenys dashboard
        """
        dashboard_data = {
            'scenarios': {},
            'summary_metrics': {},
            'plots_data': {}
        }
        
        # Process each scenario
        for scenario_name, results in evaluation_results.items():
            if isinstance(results, dict) and 'y_setpoints' in results:
                dashboard_data['scenarios'][scenario_name] = {
                    'time_steps': list(range(len(results['y_setpoints']))),
                    'y_setpoints': results['y_setpoints'],
                    'y_actual': results['y_actual'],
                    'x_control': results['x_control'],
                    'tracking_errors': results['tracking_errors'],
                    'metrics': {
                        'mean_error': results.get('mean_tracking_error', 0),
                        'max_error': results.get('max_tracking_error', 0),
                        'overshoot': results.get('max_overshoot_percent', 0),
                        'settling_time': results.get('avg_settling_time', 0)
                    }
                }
        
        logger.info("Dashboard duomenys paruošti")
        return dashboard_data


if __name__ == "__main__":
    # Testavimo kodas
    logging.basicConfig(level=logging.INFO)
    
    visualizer = Visualizer()
    
    # Test training history plot
    dummy_history = {
        'loss': np.random.exponential(scale=1, size=50),
        'val_loss': np.random.exponential(scale=1.2, size=50),
        'mae': np.random.exponential(scale=0.5, size=50),
        'val_mae': np.random.exponential(scale=0.6, size=50)
    }
    
    visualizer.plot_training_history(dummy_history)
    print("Visualizer testavimas baigtas")
