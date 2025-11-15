"""
Experiment Tracking Utilities for Adaptive Self-Learning Framework.

This module provides comprehensive experiment tracking capabilities using
MLflow and Weights & Biases (wandb) for the adaptive intent classification system.
"""

import os
import json
import time
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from contextlib import contextmanager

# MLflow imports
try:
    import mlflow
    import mlflow.pytorch
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

# Weights & Biases imports
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Local imports
from .logging_utils import get_component_logger
from .metrics import ClassificationMetrics, MetricsCollector


@dataclass
class ExperimentConfig:
    """Configuration for experiment tracking."""
    # General settings
    experiment_name: str = "adaptive_self_learning"
    run_name: Optional[str] = None
    tags: Dict[str, str] = None
    
    # MLflow settings
    enable_mlflow: bool = True
    mlflow_tracking_uri: str = "./mlruns"
    mlflow_experiment_name: str = "adaptive_intent_classification"
    
    # Weights & Biases settings
    enable_wandb: bool = True
    wandb_project: str = "adaptive-self-learning"
    wandb_entity: Optional[str] = None
    wandb_group: Optional[str] = None
    
    # Logging settings
    log_model_checkpoints: bool = True
    log_artifacts: bool = True
    log_metrics_frequency: int = 100  # Log metrics every N steps
    log_system_metrics: bool = True
    
    # Model versioning
    enable_model_registry: bool = True
    model_registry_name: str = "adaptive_classifier"
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = {}
        
        if self.run_name is None:
            self.run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


class BaseExperimentTracker:
    """Base class for experiment tracking."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.logger = get_component_logger("experiment_tracker")
        self.is_active = False
        self.current_run_id = None
    
    def start_run(self, **kwargs):
        """Start a new experiment run."""
        raise NotImplementedError
    
    def end_run(self):
        """End the current experiment run."""
        raise NotImplementedError
    
    def log_params(self, params: Dict[str, Any]):
        """Log experiment parameters."""
        raise NotImplementedError
    
    def log_metrics(self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None):
        """Log experiment metrics."""
        raise NotImplementedError
    
    def log_artifact(self, artifact_path: str, artifact_name: Optional[str] = None):
        """Log an artifact."""
        raise NotImplementedError
    
    def log_model(self, model, model_name: str, **kwargs):
        """Log a model."""
        raise NotImplementedError


class MLflowTracker(BaseExperimentTracker):
    """MLflow experiment tracker."""
    
    def __init__(self, config: ExperimentConfig):
        super().__init__(config)
        
        if not MLFLOW_AVAILABLE:
            self.logger.warning("MLflow not available. Install with: pip install mlflow")
            return
        
        # Set tracking URI
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        
        # Set or create experiment
        try:
            experiment = mlflow.get_experiment_by_name(config.mlflow_experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(config.mlflow_experiment_name)
                self.logger.info(f"Created MLflow experiment: {config.mlflow_experiment_name}")
            else:
                experiment_id = experiment.experiment_id
            
            mlflow.set_experiment(experiment_id=experiment_id)
            self.logger.info(f"Using MLflow experiment: {config.mlflow_experiment_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to setup MLflow experiment: {e}")
    
    def start_run(self, **kwargs):
        """Start a new MLflow run."""
        if not MLFLOW_AVAILABLE:
            return
        
        try:
            run = mlflow.start_run(
                run_name=self.config.run_name,
                tags=self.config.tags,
                **kwargs
            )
            self.current_run_id = run.info.run_id
            self.is_active = True
            
            self.logger.info(f"Started MLflow run: {self.current_run_id}")
            
            # Log system information
            if self.config.log_system_metrics:
                self._log_system_info()
            
        except Exception as e:
            self.logger.error(f"Failed to start MLflow run: {e}")
    
    def end_run(self):
        """End the current MLflow run."""
        if not MLFLOW_AVAILABLE or not self.is_active:
            return
        
        try:
            mlflow.end_run()
            self.logger.info(f"Ended MLflow run: {self.current_run_id}")
            self.is_active = False
            self.current_run_id = None
            
        except Exception as e:
            self.logger.error(f"Failed to end MLflow run: {e}")
    
    def log_params(self, params: Dict[str, Any]):
        """Log parameters to MLflow."""
        if not MLFLOW_AVAILABLE or not self.is_active:
            return
        
        try:
            # Flatten nested dictionaries
            flat_params = self._flatten_dict(params)
            
            # MLflow has limitations on parameter values
            for key, value in flat_params.items():
                if isinstance(value, (dict, list)):
                    flat_params[key] = json.dumps(value)
                elif value is None:
                    flat_params[key] = "None"
                else:
                    flat_params[key] = str(value)
            
            mlflow.log_params(flat_params)
            self.logger.debug(f"Logged {len(flat_params)} parameters to MLflow")
            
        except Exception as e:
            self.logger.error(f"Failed to log parameters to MLflow: {e}")
    
    def log_metrics(self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None):
        """Log metrics to MLflow."""
        if not MLFLOW_AVAILABLE or not self.is_active:
            return
        
        try:
            # Filter out non-numeric values
            numeric_metrics = {}
            for key, value in metrics.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    if not (np.isnan(value) or np.isinf(value)):
                        numeric_metrics[key] = float(value)
            
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics, step=step)
                self.logger.debug(f"Logged {len(numeric_metrics)} metrics to MLflow")
            
        except Exception as e:
            self.logger.error(f"Failed to log metrics to MLflow: {e}")
    
    def log_artifact(self, artifact_path: str, artifact_name: Optional[str] = None):
        """Log artifact to MLflow."""
        if not MLFLOW_AVAILABLE or not self.is_active:
            return
        
        try:
            if os.path.isfile(artifact_path):
                mlflow.log_artifact(artifact_path, artifact_name)
                self.logger.debug(f"Logged artifact to MLflow: {artifact_path}")
            else:
                self.logger.warning(f"Artifact file not found: {artifact_path}")
                
        except Exception as e:
            self.logger.error(f"Failed to log artifact to MLflow: {e}")
    
    def log_model(self, model, model_name: str, **kwargs):
        """Log model to MLflow."""
        if not MLFLOW_AVAILABLE or not self.is_active:
            return
        
        try:
            # Determine model type and log accordingly
            if hasattr(model, 'state_dict'):  # PyTorch model
                mlflow.pytorch.log_model(model, model_name, **kwargs)
            else:
                # Try sklearn format
                try:
                    mlflow.sklearn.log_model(model, model_name, **kwargs)
                except:
                    # Fallback to pickle
                    mlflow.log_artifact(model, model_name)
            
            self.logger.info(f"Logged model to MLflow: {model_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to log model to MLflow: {e}")
    
    def _log_system_info(self):
        """Log system information."""
        try:
            import platform
            import psutil
            
            system_info = {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "cpu_count": psutil.cpu_count(),
                "memory_gb": round(psutil.virtual_memory().total / (1024**3), 2)
            }
            
            # Add GPU information if available
            try:
                import torch
                if torch.cuda.is_available():
                    system_info["gpu_count"] = torch.cuda.device_count()
                    system_info["gpu_name"] = torch.cuda.get_device_name(0)
            except ImportError:
                pass
            
            self.log_params({"system": system_info})
            
        except Exception as e:
            self.logger.warning(f"Failed to log system info: {e}")
    
    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
        """Flatten nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)


class WandBTracker(BaseExperimentTracker):
    """Weights & Biases experiment tracker."""
    
    def __init__(self, config: ExperimentConfig):
        super().__init__(config)
        
        if not WANDB_AVAILABLE:
            self.logger.warning("Weights & Biases not available. Install with: pip install wandb")
            return
        
        self.run = None
    
    def start_run(self, **kwargs):
        """Start a new W&B run."""
        if not WANDB_AVAILABLE:
            return
        
        try:
            self.run = wandb.init(
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group=self.config.wandb_group,
                name=self.config.run_name,
                tags=list(self.config.tags.values()) if self.config.tags else None,
                **kwargs
            )
            
            self.current_run_id = self.run.id
            self.is_active = True
            
            self.logger.info(f"Started W&B run: {self.current_run_id}")
            
        except Exception as e:
            self.logger.error(f"Failed to start W&B run: {e}")
    
    def end_run(self):
        """End the current W&B run."""
        if not WANDB_AVAILABLE or not self.is_active:
            return
        
        try:
            wandb.finish()
            self.logger.info(f"Ended W&B run: {self.current_run_id}")
            self.is_active = False
            self.current_run_id = None
            
        except Exception as e:
            self.logger.error(f"Failed to end W&B run: {e}")
    
    def log_params(self, params: Dict[str, Any]):
        """Log parameters to W&B."""
        if not WANDB_AVAILABLE or not self.is_active:
            return
        
        try:
            wandb.config.update(params)
            self.logger.debug(f"Logged parameters to W&B")
            
        except Exception as e:
            self.logger.error(f"Failed to log parameters to W&B: {e}")
    
    def log_metrics(self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None):
        """Log metrics to W&B."""
        if not WANDB_AVAILABLE or not self.is_active:
            return
        
        try:
            # Filter out non-numeric values
            numeric_metrics = {}
            for key, value in metrics.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    if not (np.isnan(value) or np.isinf(value)):
                        numeric_metrics[key] = float(value)
            
            if numeric_metrics:
                if step is not None:
                    numeric_metrics["step"] = step
                
                wandb.log(numeric_metrics)
                self.logger.debug(f"Logged {len(numeric_metrics)} metrics to W&B")
            
        except Exception as e:
            self.logger.error(f"Failed to log metrics to W&B: {e}")
    
    def log_artifact(self, artifact_path: str, artifact_name: Optional[str] = None):
        """Log artifact to W&B."""
        if not WANDB_AVAILABLE or not self.is_active:
            return
        
        try:
            if os.path.isfile(artifact_path):
                artifact = wandb.Artifact(
                    name=artifact_name or Path(artifact_path).stem,
                    type="dataset"
                )
                artifact.add_file(artifact_path)
                wandb.log_artifact(artifact)
                self.logger.debug(f"Logged artifact to W&B: {artifact_path}")
            else:
                self.logger.warning(f"Artifact file not found: {artifact_path}")
                
        except Exception as e:
            self.logger.error(f"Failed to log artifact to W&B: {e}")
    
    def log_model(self, model, model_name: str, **kwargs):
        """Log model to W&B."""
        if not WANDB_AVAILABLE or not self.is_active:
            return
        
        try:
            # Save model temporarily
            temp_path = f"/tmp/{model_name}.pth"
            
            if hasattr(model, 'state_dict'):  # PyTorch model
                import torch
                torch.save(model.state_dict(), temp_path)
            else:
                import pickle
                with open(temp_path, 'wb') as f:
                    pickle.dump(model, f)
            
            # Create W&B artifact
            model_artifact = wandb.Artifact(
                name=model_name,
                type="model"
            )
            model_artifact.add_file(temp_path)
            wandb.log_artifact(model_artifact)
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            self.logger.info(f"Logged model to W&B: {model_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to log model to W&B: {e}")


class ExperimentTracker:
    """Main experiment tracker that coordinates multiple backends."""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.logger = get_component_logger("experiment_tracker")
        
        # Initialize trackers
        self.trackers = []
        
        if config.enable_mlflow and MLFLOW_AVAILABLE:
            self.trackers.append(MLflowTracker(config))
        
        if config.enable_wandb and WANDB_AVAILABLE:
            self.trackers.append(WandBTracker(config))
        
        if not self.trackers:
            self.logger.warning("No experiment tracking backends available")
        
        self.step_counter = 0
        self.metrics_buffer = {}
    
    @contextmanager
    def experiment_run(self, **kwargs):
        """Context manager for experiment runs."""
        try:
            self.start_run(**kwargs)
            yield self
        finally:
            self.end_run()
    
    def start_run(self, **kwargs):
        """Start experiment run on all trackers."""
        for tracker in self.trackers:
            tracker.start_run(**kwargs)
        
        self.logger.info(f"Started experiment run: {self.config.run_name}")
    
    def end_run(self):
        """End experiment run on all trackers."""
        for tracker in self.trackers:
            tracker.end_run()
        
        self.logger.info(f"Ended experiment run: {self.config.run_name}")
    
    def log_params(self, params: Dict[str, Any]):
        """Log parameters to all trackers."""
        for tracker in self.trackers:
            tracker.log_params(params)
    
    def log_metrics(self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None):
        """Log metrics to all trackers."""
        if step is None:
            step = self.step_counter
            self.step_counter += 1
        
        for tracker in self.trackers:
            tracker.log_metrics(metrics, step=step)
    
    def log_artifact(self, artifact_path: str, artifact_name: Optional[str] = None):
        """Log artifact to all trackers."""
        for tracker in self.trackers:
            tracker.log_artifact(artifact_path, artifact_name)
    
    def log_model(self, model, model_name: str, **kwargs):
        """Log model to all trackers."""
        for tracker in self.trackers:
            tracker.log_model(model, model_name, **kwargs)
    
    def log_classification_metrics(self, metrics: ClassificationMetrics, step: Optional[int] = None):
        """Log classification metrics."""
        metrics_dict = {
            "accuracy": metrics.accuracy,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1_score": metrics.f1_score,
            "avg_confidence": metrics.avg_confidence,
            "confidence_accuracy_correlation": metrics.confidence_accuracy_correlation,
            "calibration_error": metrics.calibration_error,
            "student_usage_rate": metrics.student_usage_rate,
            "teacher_usage_rate": metrics.teacher_usage_rate,
            "escalation_rate": metrics.escalation_rate,
            "avg_latency_ms": metrics.avg_latency_ms,
            "throughput_per_second": metrics.throughput_per_second,
            "total_cost": metrics.total_cost,
            "cost_per_prediction": metrics.cost_per_prediction,
            "cost_savings_vs_teacher_only": metrics.cost_savings_vs_teacher_only
        }
        
        self.log_metrics(metrics_dict, step=step)
    
    def log_training_step(
        self,
        epoch: int,
        step: int,
        loss: float,
        accuracy: Optional[float] = None,
        learning_rate: Optional[float] = None,
        **additional_metrics
    ):
        """Log training step metrics."""
        metrics = {
            "epoch": epoch,
            "train_loss": loss,
            "learning_rate": learning_rate or 0.0
        }
        
        if accuracy is not None:
            metrics["train_accuracy"] = accuracy
        
        metrics.update(additional_metrics)
        
        self.log_metrics(metrics, step=step)
    
    def log_evaluation_results(
        self,
        eval_metrics: Dict[str, float],
        dataset_name: str = "eval",
        step: Optional[int] = None
    ):
        """Log evaluation results."""
        prefixed_metrics = {f"{dataset_name}_{key}": value for key, value in eval_metrics.items()}
        self.log_metrics(prefixed_metrics, step=step)
    
    def log_hyperparameters(self, hyperparams: Dict[str, Any]):
        """Log hyperparameters."""
        self.log_params({"hyperparameters": hyperparams})
    
    def log_dataset_info(self, dataset_info: Dict[str, Any]):
        """Log dataset information."""
        self.log_params({"dataset": dataset_info})
    
    def log_model_config(self, model_config: Dict[str, Any]):
        """Log model configuration."""
        self.log_params({"model_config": model_config})
    
    def buffer_metrics(self, metrics: Dict[str, Union[int, float]]):
        """Buffer metrics for batch logging."""
        self.metrics_buffer.update(metrics)
    
    def flush_metrics(self, step: Optional[int] = None):
        """Flush buffered metrics."""
        if self.metrics_buffer:
            self.log_metrics(self.metrics_buffer, step=step)
            self.metrics_buffer.clear()
    
    def create_experiment_summary(self) -> Dict[str, Any]:
        """Create experiment summary."""
        return {
            "experiment_name": self.config.experiment_name,
            "run_name": self.config.run_name,
            "tags": self.config.tags,
            "trackers_active": len([t for t in self.trackers if t.is_active]),
            "total_steps": self.step_counter,
            "timestamp": datetime.now().isoformat()
        }


# Decorators for automatic experiment tracking
def track_experiment(config: ExperimentConfig):
    """Decorator to automatically track experiments."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            tracker = ExperimentTracker(config)
            
            with tracker.experiment_run():
                # Log function parameters as experiment parameters
                func_params = {
                    "function": func.__name__,
                    "args": str(args)[:1000],  # Truncate long arguments
                    "kwargs": {k: str(v)[:1000] for k, v in kwargs.items()}
                }
                tracker.log_params(func_params)
                
                # Execute function
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    
                    # Log execution time
                    execution_time = time.time() - start_time
                    tracker.log_metrics({"execution_time_seconds": execution_time})
                    
                    return result
                    
                except Exception as e:
                    # Log error
                    tracker.log_metrics({"error": 1})
                    tracker.log_params({"error_message": str(e)})
                    raise
        
        return wrapper
    return decorator


# Example usage and testing
if __name__ == "__main__":
    # Example configuration
    config = ExperimentConfig(
        experiment_name="test_experiment",
        run_name="test_run",
        enable_mlflow=True,
        enable_wandb=False,  # Set to True if you have wandb configured
        tags={"version": "1.0", "model": "distilbert"}
    )
    
    # Create tracker
    tracker = ExperimentTracker(config)
    
    # Test experiment tracking
    with tracker.experiment_run():
        # Log parameters
        tracker.log_params({
            "learning_rate": 0.001,
            "batch_size": 32,
            "model_type": "distilbert"
        })
        
        # Simulate training steps
        for step in range(10):
            metrics = {
                "train_loss": 1.0 - (step * 0.1),
                "train_accuracy": step * 0.1,
                "learning_rate": 0.001
            }
            tracker.log_training_step(
                epoch=0,
                step=step,
                loss=metrics["train_loss"],
                accuracy=metrics["train_accuracy"],
                learning_rate=metrics["learning_rate"]
            )
        
        # Log evaluation results
        eval_metrics = {
            "accuracy": 0.85,
            "f1_score": 0.83,
            "precision": 0.86,
            "recall": 0.81
        }
        tracker.log_evaluation_results(eval_metrics)
    
    print("Experiment tracking test completed")