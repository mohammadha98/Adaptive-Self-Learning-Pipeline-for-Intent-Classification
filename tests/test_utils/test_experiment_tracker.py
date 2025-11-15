"""
Tests for the experiment tracker module.
"""

import pytest
import tempfile
import os
import json
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime
import numpy as np

from utils.experiment_tracker import (
    ExperimentConfig, ExperimentTracker, BaseExperimentTracker,
    MLflowTracker, WandBTracker, track_experiment, log_hyperparameters
)


class TestExperimentConfig:
    """Test ExperimentConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid experiment configuration."""
        config = ExperimentConfig(
            experiment_name="test_experiment",
            project_name="test_project",
            enable_mlflow=True,
            enable_wandb=False
        )
        
        assert config.experiment_name == "test_experiment"
        assert config.project_name == "test_project"
        assert config.enable_mlflow is True
        assert config.enable_wandb is False
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = ExperimentConfig()
        
        assert config.experiment_name is None
        assert config.project_name == "ml-experiments"
        assert config.enable_mlflow is True
        assert config.enable_wandb is False
        assert config.mlflow_tracking_uri == "file:./mlruns"
        assert config.wandb_entity is None
        assert config.auto_log is True
        assert config.log_artifacts is True
        assert config.log_models is True
        assert config.tags == {}


class TestBaseExperimentTracker:
    """Test BaseExperimentTracker abstract class."""
    
    def test_base_tracker_interface(self):
        """Test that BaseExperimentTracker defines the correct interface."""
        # Should not be able to instantiate abstract class
        with pytest.raises(TypeError):
            BaseExperimentTracker()


class TestMLflowTracker:
    """Test MLflowTracker implementation."""
    
    @patch('mlflow.set_tracking_uri')
    @patch('mlflow.set_experiment')
    @patch('mlflow.start_run')
    def test_tracker_initialization(self, mock_start_run, mock_set_experiment, mock_set_uri):
        """Test MLflow tracker initialization."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            mlflow_tracking_uri="file:./test_mlruns"
        )
        
        tracker = MLflowTracker(config)
        
        mock_set_uri.assert_called_with("file:./test_mlruns")
        assert tracker.config == config
    
    @patch('mlflow.set_tracking_uri')
    @patch('mlflow.set_experiment')
    @patch('mlflow.start_run')
    @patch('mlflow.log_param')
    def test_log_parameters(self, mock_log_param, mock_start_run, mock_set_experiment, mock_set_uri):
        """Test logging parameters."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = MLflowTracker(config)
        
        params = {"learning_rate": 0.001, "batch_size": 32}
        tracker.log_parameters(params)
        
        # Should log each parameter
        assert mock_log_param.call_count == 2
    
    @patch('mlflow.set_tracking_uri')
    @patch('mlflow.set_experiment')
    @patch('mlflow.start_run')
    @patch('mlflow.log_metric')
    def test_log_metrics(self, mock_log_metric, mock_start_run, mock_set_experiment, mock_set_uri):
        """Test logging metrics."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = MLflowTracker(config)
        
        metrics = {"accuracy": 0.85, "loss": 0.25}
        tracker.log_metrics(metrics, step=100)
        
        # Should log each metric
        assert mock_log_metric.call_count == 2
    
    @patch('mlflow.set_tracking_uri')
    @patch('mlflow.set_experiment')
    @patch('mlflow.start_run')
    @patch('mlflow.log_artifact')
    def test_log_artifact(self, mock_log_artifact, mock_start_run, mock_set_experiment, mock_set_uri):
        """Test logging artifacts."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = MLflowTracker(config)
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("test artifact content")
            artifact_path = f.name
        
        try:
            tracker.log_artifact(artifact_path, "test_artifacts")
            mock_log_artifact.assert_called_once()
        finally:
            os.unlink(artifact_path)
    
    @patch('mlflow.set_tracking_uri')
    @patch('mlflow.set_experiment')
    @patch('mlflow.start_run')
    @patch('mlflow.pytorch.log_model')
    def test_log_model(self, mock_log_model, mock_start_run, mock_set_experiment, mock_set_uri):
        """Test logging models."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = MLflowTracker(config)
        
        mock_model = Mock()
        tracker.log_model(mock_model, "test_model")
        
        mock_log_model.assert_called_once()
    
    @patch('mlflow.set_tracking_uri')
    @patch('mlflow.set_experiment')
    @patch('mlflow.start_run')
    @patch('mlflow.end_run')
    def test_start_and_end_run(self, mock_end_run, mock_start_run, mock_set_experiment, mock_set_uri):
        """Test starting and ending runs."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = MLflowTracker(config)
        
        # Start run
        tracker.start_run("test_run")
        mock_start_run.assert_called()
        
        # End run
        tracker.end_run()
        mock_end_run.assert_called()


class TestWandBTracker:
    """Test WandBTracker implementation."""
    
    @patch('wandb.init')
    def test_tracker_initialization(self, mock_wandb_init):
        """Test WandB tracker initialization."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            project_name="test_project",
            wandb_entity="test_entity"
        )
        
        tracker = WandBTracker(config)
        
        mock_wandb_init.assert_called_with(
            project="test_project",
            entity="test_entity",
            name="test_exp",
            tags=[]
        )
    
    @patch('wandb.init')
    @patch('wandb.config')
    def test_log_parameters(self, mock_config, mock_wandb_init):
        """Test logging parameters."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = WandBTracker(config)
        
        params = {"learning_rate": 0.001, "batch_size": 32}
        tracker.log_parameters(params)
        
        # Should update wandb config
        mock_config.update.assert_called_with(params)
    
    @patch('wandb.init')
    @patch('wandb.log')
    def test_log_metrics(self, mock_wandb_log, mock_wandb_init):
        """Test logging metrics."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = WandBTracker(config)
        
        metrics = {"accuracy": 0.85, "loss": 0.25}
        tracker.log_metrics(metrics, step=100)
        
        expected_log = {**metrics, "step": 100}
        mock_wandb_log.assert_called_with(expected_log)
    
    @patch('wandb.init')
    @patch('wandb.save')
    def test_log_artifact(self, mock_wandb_save, mock_wandb_init):
        """Test logging artifacts."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = WandBTracker(config)
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("test artifact content")
            artifact_path = f.name
        
        try:
            tracker.log_artifact(artifact_path, "test_artifacts")
            mock_wandb_save.assert_called()
        finally:
            os.unlink(artifact_path)
    
    @patch('wandb.init')
    @patch('wandb.watch')
    def test_log_model(self, mock_wandb_watch, mock_wandb_init):
        """Test logging models."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = WandBTracker(config)
        
        mock_model = Mock()
        tracker.log_model(mock_model, "test_model")
        
        mock_wandb_watch.assert_called_with(mock_model)
    
    @patch('wandb.init')
    @patch('wandb.finish')
    def test_start_and_end_run(self, mock_wandb_finish, mock_wandb_init):
        """Test starting and ending runs."""
        config = ExperimentConfig(experiment_name="test_exp")
        tracker = WandBTracker(config)
        
        # Start run (already called in __init__)
        tracker.start_run("test_run")
        
        # End run
        tracker.end_run()
        mock_wandb_finish.assert_called()


class TestExperimentTracker:
    """Test main ExperimentTracker class."""
    
    def test_tracker_initialization_mlflow_only(self):
        """Test tracker initialization with MLflow only."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=False
        )
        
        with patch('utils.experiment_tracker.MLflowTracker') as mock_mlflow:
            tracker = ExperimentTracker(config)
            
            assert len(tracker.trackers) == 1
            mock_mlflow.assert_called_once_with(config)
    
    def test_tracker_initialization_wandb_only(self):
        """Test tracker initialization with WandB only."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=False,
            enable_wandb=True
        )
        
        with patch('utils.experiment_tracker.WandBTracker') as mock_wandb:
            tracker = ExperimentTracker(config)
            
            assert len(tracker.trackers) == 1
            mock_wandb.assert_called_once_with(config)
    
    def test_tracker_initialization_both(self):
        """Test tracker initialization with both backends."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        with patch('utils.experiment_tracker.MLflowTracker') as mock_mlflow, \
             patch('utils.experiment_tracker.WandBTracker') as mock_wandb:
            
            tracker = ExperimentTracker(config)
            
            assert len(tracker.trackers) == 2
            mock_mlflow.assert_called_once_with(config)
            mock_wandb.assert_called_once_with(config)
    
    def test_tracker_initialization_none(self):
        """Test tracker initialization with no backends."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=False,
            enable_wandb=False
        )
        
        tracker = ExperimentTracker(config)
        assert len(tracker.trackers) == 0
    
    def test_log_parameters_multiple_trackers(self):
        """Test logging parameters to multiple trackers."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        mock_mlflow = Mock()
        mock_wandb = Mock()
        
        with patch('utils.experiment_tracker.MLflowTracker', return_value=mock_mlflow), \
             patch('utils.experiment_tracker.WandBTracker', return_value=mock_wandb):
            
            tracker = ExperimentTracker(config)
            
            params = {"learning_rate": 0.001}
            tracker.log_parameters(params)
            
            mock_mlflow.log_parameters.assert_called_once_with(params)
            mock_wandb.log_parameters.assert_called_once_with(params)
    
    def test_log_metrics_multiple_trackers(self):
        """Test logging metrics to multiple trackers."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        mock_mlflow = Mock()
        mock_wandb = Mock()
        
        with patch('utils.experiment_tracker.MLflowTracker', return_value=mock_mlflow), \
             patch('utils.experiment_tracker.WandBTracker', return_value=mock_wandb):
            
            tracker = ExperimentTracker(config)
            
            metrics = {"accuracy": 0.85}
            tracker.log_metrics(metrics, step=100)
            
            mock_mlflow.log_metrics.assert_called_once_with(metrics, step=100)
            mock_wandb.log_metrics.assert_called_once_with(metrics, step=100)
    
    def test_log_artifact_multiple_trackers(self):
        """Test logging artifacts to multiple trackers."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        mock_mlflow = Mock()
        mock_wandb = Mock()
        
        with patch('utils.experiment_tracker.MLflowTracker', return_value=mock_mlflow), \
             patch('utils.experiment_tracker.WandBTracker', return_value=mock_wandb):
            
            tracker = ExperimentTracker(config)
            
            tracker.log_artifact("test_file.txt", "artifacts")
            
            mock_mlflow.log_artifact.assert_called_once_with("test_file.txt", "artifacts")
            mock_wandb.log_artifact.assert_called_once_with("test_file.txt", "artifacts")
    
    def test_log_model_multiple_trackers(self):
        """Test logging models to multiple trackers."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        mock_mlflow = Mock()
        mock_wandb = Mock()
        
        with patch('utils.experiment_tracker.MLflowTracker', return_value=mock_mlflow), \
             patch('utils.experiment_tracker.WandBTracker', return_value=mock_wandb):
            
            tracker = ExperimentTracker(config)
            
            mock_model = Mock()
            tracker.log_model(mock_model, "test_model")
            
            mock_mlflow.log_model.assert_called_once_with(mock_model, "test_model")
            mock_wandb.log_model.assert_called_once_with(mock_model, "test_model")
    
    def test_start_and_end_run_multiple_trackers(self):
        """Test starting and ending runs with multiple trackers."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        mock_mlflow = Mock()
        mock_wandb = Mock()
        
        with patch('utils.experiment_tracker.MLflowTracker', return_value=mock_mlflow), \
             patch('utils.experiment_tracker.WandBTracker', return_value=mock_wandb):
            
            tracker = ExperimentTracker(config)
            
            # Start run
            tracker.start_run("test_run")
            mock_mlflow.start_run.assert_called_once_with("test_run")
            mock_wandb.start_run.assert_called_once_with("test_run")
            
            # End run
            tracker.end_run()
            mock_mlflow.end_run.assert_called_once()
            mock_wandb.end_run.assert_called_once()
    
    def test_error_handling_single_tracker_failure(self):
        """Test error handling when single tracker fails."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        mock_mlflow = Mock()
        mock_wandb = Mock()
        
        # Make MLflow tracker fail
        mock_mlflow.log_parameters.side_effect = Exception("MLflow error")
        
        with patch('utils.experiment_tracker.MLflowTracker', return_value=mock_mlflow), \
             patch('utils.experiment_tracker.WandBTracker', return_value=mock_wandb):
            
            tracker = ExperimentTracker(config)
            
            # Should not raise exception, but continue with other trackers
            params = {"learning_rate": 0.001}
            tracker.log_parameters(params)
            
            # WandB should still be called
            mock_wandb.log_parameters.assert_called_once_with(params)


class TestTrackExperimentDecorator:
    """Test track_experiment decorator."""
    
    def test_decorator_basic_usage(self):
        """Test basic decorator usage."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=False,
            enable_wandb=False
        )
        
        @track_experiment(config)
        def test_function():
            return "test_result"
        
        result = test_function()
        assert result == "test_result"
    
    def test_decorator_with_parameters(self):
        """Test decorator with parameter logging."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=False
        )
        
        mock_tracker = Mock()
        
        with patch('utils.experiment_tracker.ExperimentTracker', return_value=mock_tracker):
            @track_experiment(config, log_params={"param1": "value1"})
            def test_function():
                return "test_result"
            
            result = test_function()
            
            assert result == "test_result"
            mock_tracker.log_parameters.assert_called_with({"param1": "value1"})
    
    def test_decorator_with_metrics(self):
        """Test decorator with metrics logging."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=True,
            enable_wandb=False
        )
        
        mock_tracker = Mock()
        
        with patch('utils.experiment_tracker.ExperimentTracker', return_value=mock_tracker):
            @track_experiment(config, log_metrics={"metric1": 0.85})
            def test_function():
                return "test_result"
            
            result = test_function()
            
            assert result == "test_result"
            mock_tracker.log_metrics.assert_called_with({"metric1": 0.85}, step=None)
    
    @pytest.mark.asyncio
    async def test_decorator_async_function(self):
        """Test decorator with async function."""
        config = ExperimentConfig(
            experiment_name="test_exp",
            enable_mlflow=False,
            enable_wandb=False
        )
        
        @track_experiment(config)
        async def async_test_function():
            return "async_result"
        
        result = await async_test_function()
        assert result == "async_result"


class TestLogHyperparametersDecorator:
    """Test log_hyperparameters decorator."""
    
    def test_decorator_basic_usage(self):
        """Test basic hyperparameters logging."""
        mock_tracker = Mock()
        
        @log_hyperparameters(mock_tracker)
        def test_function(learning_rate=0.001, batch_size=32):
            return "test_result"
        
        result = test_function()
        
        assert result == "test_result"
        mock_tracker.log_parameters.assert_called_with({
            "learning_rate": 0.001,
            "batch_size": 32
        })
    
    def test_decorator_with_args_and_kwargs(self):
        """Test decorator with mixed arguments."""
        mock_tracker = Mock()
        
        @log_hyperparameters(mock_tracker)
        def test_function(model_type, learning_rate=0.001, batch_size=32):
            return f"{model_type}_result"
        
        result = test_function("transformer", batch_size=64)
        
        assert result == "transformer_result"
        mock_tracker.log_parameters.assert_called_with({
            "model_type": "transformer",
            "learning_rate": 0.001,
            "batch_size": 64
        })
    
    def test_decorator_exclude_params(self):
        """Test decorator with parameter exclusion."""
        mock_tracker = Mock()
        
        @log_hyperparameters(mock_tracker, exclude=["secret_key"])
        def test_function(learning_rate=0.001, secret_key="secret"):
            return "test_result"
        
        result = test_function()
        
        assert result == "test_result"
        mock_tracker.log_parameters.assert_called_with({
            "learning_rate": 0.001
        })


@pytest.mark.integration
class TestExperimentTrackerIntegration:
    """Integration tests for experiment tracking."""
    
    def test_complete_experiment_workflow(self):
        """Test complete experiment tracking workflow."""
        config = ExperimentConfig(
            experiment_name="integration_test",
            enable_mlflow=True,
            enable_wandb=False,  # Disable WandB for testing
            mlflow_tracking_uri="file:./test_mlruns"
        )
        
        with patch('mlflow.set_tracking_uri'), \
             patch('mlflow.set_experiment'), \
             patch('mlflow.start_run'), \
             patch('mlflow.log_param'), \
             patch('mlflow.log_metric'), \
             patch('mlflow.log_artifact'), \
             patch('mlflow.end_run'):
            
            tracker = ExperimentTracker(config)
            
            # Start experiment
            tracker.start_run("integration_test_run")
            
            # Log hyperparameters
            params = {
                "learning_rate": 0.001,
                "batch_size": 32,
                "model_type": "transformer"
            }
            tracker.log_parameters(params)
            
            # Simulate training loop
            for epoch in range(3):
                metrics = {
                    "train_loss": 0.5 - epoch * 0.1,
                    "val_loss": 0.6 - epoch * 0.08,
                    "train_acc": 0.7 + epoch * 0.05,
                    "val_acc": 0.65 + epoch * 0.04
                }
                tracker.log_metrics(metrics, step=epoch)
            
            # Log final metrics
            final_metrics = {
                "final_accuracy": 0.85,
                "final_f1": 0.82
            }
            tracker.log_metrics(final_metrics)
            
            # End experiment
            tracker.end_run()
    
    def test_experiment_with_artifacts(self):
        """Test experiment tracking with artifacts."""
        config = ExperimentConfig(
            experiment_name="artifact_test",
            enable_mlflow=True,
            enable_wandb=False
        )
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test artifacts
            config_file = os.path.join(temp_dir, "config.json")
            with open(config_file, 'w') as f:
                json.dump({"test": "config"}, f)
            
            results_file = os.path.join(temp_dir, "results.txt")
            with open(results_file, 'w') as f:
                f.write("Test results content")
            
            with patch('mlflow.set_tracking_uri'), \
                 patch('mlflow.set_experiment'), \
                 patch('mlflow.start_run'), \
                 patch('mlflow.log_artifact') as mock_log_artifact, \
                 patch('mlflow.end_run'):
                
                tracker = ExperimentTracker(config)
                tracker.start_run("artifact_test_run")
                
                # Log artifacts
                tracker.log_artifact(config_file, "configs")
                tracker.log_artifact(results_file, "results")
                
                tracker.end_run()
                
                # Verify artifacts were logged
                assert mock_log_artifact.call_count == 2
    
    def test_experiment_error_recovery(self):
        """Test experiment tracking with error recovery."""
        config = ExperimentConfig(
            experiment_name="error_test",
            enable_mlflow=True,
            enable_wandb=True
        )
        
        # Mock MLflow to work, WandB to fail
        mock_mlflow = Mock()
        mock_wandb = Mock()
        mock_wandb.log_parameters.side_effect = Exception("WandB connection error")
        
        with patch('utils.experiment_tracker.MLflowTracker', return_value=mock_mlflow), \
             patch('utils.experiment_tracker.WandBTracker', return_value=mock_wandb):
            
            tracker = ExperimentTracker(config)
            
            # Should continue working despite WandB failure
            params = {"learning_rate": 0.001}
            tracker.log_parameters(params)
            
            metrics = {"accuracy": 0.85}
            tracker.log_metrics(metrics)
            
            # MLflow should still be called
            mock_mlflow.log_parameters.assert_called_with(params)
            mock_mlflow.log_metrics.assert_called_with(metrics, step=None)
    
    def test_concurrent_experiment_tracking(self):
        """Test concurrent experiment tracking."""
        import threading
        import time
        
        config = ExperimentConfig(
            experiment_name="concurrent_test",
            enable_mlflow=True,
            enable_wandb=False
        )
        
        with patch('mlflow.set_tracking_uri'), \
             patch('mlflow.set_experiment'), \
             patch('mlflow.start_run'), \
             patch('mlflow.log_metric') as mock_log_metric, \
             patch('mlflow.end_run'):
            
            tracker = ExperimentTracker(config)
            tracker.start_run("concurrent_test_run")
            
            def worker_function(worker_id):
                for i in range(5):
                    metrics = {f"worker_{worker_id}_metric": i * 0.1}
                    tracker.log_metrics(metrics, step=i)
                    time.sleep(0.01)
            
            # Start multiple threads
            threads = []
            for i in range(3):
                thread = threading.Thread(target=worker_function, args=(i,))
                threads.append(thread)
                thread.start()
            
            # Wait for completion
            for thread in threads:
                thread.join()
            
            tracker.end_run()
            
            # Should have logged metrics from all threads
            assert mock_log_metric.call_count == 15  # 3 workers * 5 metrics each


if __name__ == "__main__":
    pytest.main([__file__])