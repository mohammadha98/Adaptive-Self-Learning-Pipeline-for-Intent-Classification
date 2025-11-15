"""
Tests for the run_banking77.py experiment script.
"""

import pytest
import tempfile
import os
import json
import yaml
from unittest.mock import Mock, patch, MagicMock
import torch
import numpy as np
from pathlib import Path

# Import the experiment script functions
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from run_banking77 import (
    load_experiment_config, setup_experiment, run_experiment,
    evaluate_model, save_results, main
)


class TestExperimentConfig:
    """Test experiment configuration loading and validation."""
    
    def test_load_valid_config(self, temp_config_file):
        """Test loading a valid configuration file."""
        config_data = {
            "experiment": {
                "name": "test_banking77",
                "seed": 42,
                "device": "cpu"
            },
            "model": {
                "student": {
                    "model_name": "distilbert-base-uncased",
                    "num_classes": 77
                },
                "teacher": {
                    "model_name": "gpt-3.5-turbo",
                    "api_key": "test_key"
                }
            },
            "data": {
                "dataset_name": "banking77",
                "train_size": 0.8,
                "val_size": 0.1,
                "test_size": 0.1
            },
            "training": {
                "batch_size": 32,
                "learning_rate": 2e-5,
                "num_epochs": 3,
                "warmup_steps": 100
            }
        }
        
        with open(temp_config_file, 'w') as f:
            yaml.dump(config_data, f)
        
        config = load_experiment_config(temp_config_file)
        
        assert config["experiment"]["name"] == "test_banking77"
        assert config["experiment"]["seed"] == 42
        assert config["model"]["student"]["num_classes"] == 77
        assert config["training"]["batch_size"] == 32
    
    def test_load_nonexistent_config(self):
        """Test loading a non-existent configuration file."""
        with pytest.raises(FileNotFoundError):
            load_experiment_config("nonexistent_config.yaml")
    
    def test_load_invalid_yaml(self, temp_config_file):
        """Test loading an invalid YAML file."""
        with open(temp_config_file, 'w') as f:
            f.write("invalid: yaml: content: [")
        
        with pytest.raises(yaml.YAMLError):
            load_experiment_config(temp_config_file)
    
    def test_config_validation(self, temp_config_file):
        """Test configuration validation."""
        # Missing required fields
        config_data = {
            "experiment": {
                "name": "test_banking77"
                # Missing seed and device
            }
        }
        
        with open(temp_config_file, 'w') as f:
            yaml.dump(config_data, f)
        
        config = load_experiment_config(temp_config_file)
        
        # Should have default values or raise appropriate errors
        assert "name" in config["experiment"]


class TestExperimentSetup:
    """Test experiment setup functionality."""
    
    @patch('torch.manual_seed')
    @patch('numpy.random.seed')
    @patch('random.seed')
    def test_setup_experiment_seeding(self, mock_random_seed, mock_np_seed, mock_torch_seed):
        """Test experiment setup with proper seeding."""
        config = {
            "experiment": {
                "name": "test_experiment",
                "seed": 42,
                "device": "cpu"
            }
        }
        
        setup_experiment(config)
        
        mock_torch_seed.assert_called_with(42)
        mock_np_seed.assert_called_with(42)
        mock_random_seed.assert_called_with(42)
    
    @patch('torch.cuda.is_available', return_value=True)
    @patch('torch.cuda.manual_seed')
    def test_setup_experiment_cuda_seeding(self, mock_cuda_seed, mock_cuda_available):
        """Test experiment setup with CUDA seeding."""
        config = {
            "experiment": {
                "name": "test_experiment",
                "seed": 42,
                "device": "cuda"
            }
        }
        
        setup_experiment(config)
        
        mock_cuda_seed.assert_called_with(42)
    
    @patch('utils.logging_utils.setup_logging')
    def test_setup_experiment_logging(self, mock_setup_logging):
        """Test experiment setup with logging configuration."""
        config = {
            "experiment": {
                "name": "test_experiment",
                "seed": 42,
                "device": "cpu"
            }
        }
        
        setup_experiment(config)
        
        mock_setup_logging.assert_called_once()
    
    @patch('utils.experiment_tracker.ExperimentTracker')
    def test_setup_experiment_tracking(self, mock_tracker_class):
        """Test experiment setup with experiment tracking."""
        config = {
            "experiment": {
                "name": "test_experiment",
                "seed": 42,
                "device": "cpu"
            },
            "tracking": {
                "enable_mlflow": True,
                "enable_wandb": False
            }
        }
        
        mock_tracker = Mock()
        mock_tracker_class.return_value = mock_tracker
        
        result = setup_experiment(config)
        
        mock_tracker_class.assert_called_once()
        assert "tracker" in result


class TestModelEvaluation:
    """Test model evaluation functionality."""
    
    def test_evaluate_model_basic(self, sample_dataset):
        """Test basic model evaluation."""
        # Mock model
        mock_model = Mock()
        mock_model.predict_batch.return_value = [
            {"predicted_class": "account_blocked", "confidence": 0.9},
            {"predicted_class": "card_delivery_estimate", "confidence": 0.8}
        ]
        
        # Mock dataset
        test_data = [
            {"text": "My account is blocked", "intent": "account_blocked"},
            {"text": "When will my card arrive?", "intent": "card_delivery_estimate"}
        ]
        
        results = evaluate_model(mock_model, test_data)
        
        assert "accuracy" in results
        assert "precision" in results
        assert "recall" in results
        assert "f1_score" in results
        assert results["accuracy"] == 1.0  # Perfect predictions
    
    def test_evaluate_model_with_errors(self, sample_dataset):
        """Test model evaluation with prediction errors."""
        # Mock model with some incorrect predictions
        mock_model = Mock()
        mock_model.predict_batch.return_value = [
            {"predicted_class": "account_blocked", "confidence": 0.9},
            {"predicted_class": "wrong_intent", "confidence": 0.8}
        ]
        
        test_data = [
            {"text": "My account is blocked", "intent": "account_blocked"},
            {"text": "When will my card arrive?", "intent": "card_delivery_estimate"}
        ]
        
        results = evaluate_model(mock_model, test_data)
        
        assert results["accuracy"] == 0.5  # 50% accuracy
        assert "confusion_matrix" in results
    
    def test_evaluate_model_empty_dataset(self):
        """Test model evaluation with empty dataset."""
        mock_model = Mock()
        test_data = []
        
        with pytest.raises(ValueError, match="Empty test dataset"):
            evaluate_model(mock_model, test_data)
    
    def test_evaluate_model_confidence_analysis(self, sample_dataset):
        """Test model evaluation with confidence analysis."""
        mock_model = Mock()
        mock_model.predict_batch.return_value = [
            {"predicted_class": "account_blocked", "confidence": 0.95},
            {"predicted_class": "card_delivery_estimate", "confidence": 0.6}
        ]
        
        test_data = [
            {"text": "My account is blocked", "intent": "account_blocked"},
            {"text": "When will my card arrive?", "intent": "card_delivery_estimate"}
        ]
        
        results = evaluate_model(mock_model, test_data)
        
        assert "avg_confidence" in results
        assert "confidence_distribution" in results
        assert results["avg_confidence"] == 0.775


class TestResultsSaving:
    """Test results saving functionality."""
    
    def test_save_results_basic(self):
        """Test basic results saving."""
        results = {
            "accuracy": 0.85,
            "f1_score": 0.82,
            "experiment_config": {"name": "test_experiment"}
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            results_file = os.path.join(temp_dir, "results.json")
            
            save_results(results, results_file)
            
            # Verify file was created and contains correct data
            assert os.path.exists(results_file)
            
            with open(results_file, 'r') as f:
                saved_results = json.load(f)
            
            assert saved_results["accuracy"] == 0.85
            assert saved_results["f1_score"] == 0.82
    
    def test_save_results_with_timestamp(self):
        """Test results saving with timestamp."""
        results = {
            "accuracy": 0.85,
            "f1_score": 0.82
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            results_file = os.path.join(temp_dir, "results.json")
            
            save_results(results, results_file, include_timestamp=True)
            
            with open(results_file, 'r') as f:
                saved_results = json.load(f)
            
            assert "timestamp" in saved_results
            assert "accuracy" in saved_results
    
    def test_save_results_create_directory(self):
        """Test results saving with directory creation."""
        results = {"accuracy": 0.85}
        
        with tempfile.TemporaryDirectory() as temp_dir:
            nested_dir = os.path.join(temp_dir, "nested", "results")
            results_file = os.path.join(nested_dir, "results.json")
            
            save_results(results, results_file)
            
            assert os.path.exists(results_file)
    
    def test_save_results_invalid_path(self):
        """Test results saving with invalid path."""
        results = {"accuracy": 0.85}
        
        # Try to save to a path that can't be created
        invalid_path = "/invalid/path/results.json"
        
        with pytest.raises(OSError):
            save_results(results, invalid_path)


class TestMainExperimentFlow:
    """Test the main experiment flow."""
    
    @patch('run_banking77.load_experiment_config')
    @patch('run_banking77.setup_experiment')
    @patch('run_banking77.run_experiment')
    @patch('run_banking77.save_results')
    def test_main_function_success(self, mock_save, mock_run, mock_setup, mock_load):
        """Test successful main function execution."""
        # Mock configuration
        mock_config = {
            "experiment": {"name": "test_experiment"},
            "output": {"results_file": "results.json"}
        }
        mock_load.return_value = mock_config
        
        # Mock setup
        mock_setup.return_value = {"tracker": Mock()}
        
        # Mock experiment results
        mock_results = {"accuracy": 0.85, "f1_score": 0.82}
        mock_run.return_value = mock_results
        
        # Run main function
        with patch('sys.argv', ['run_banking77.py', 'config.yaml']):
            main()
        
        # Verify all functions were called
        mock_load.assert_called_once_with('config.yaml')
        mock_setup.assert_called_once_with(mock_config)
        mock_run.assert_called_once()
        mock_save.assert_called_once()
    
    @patch('run_banking77.load_experiment_config')
    def test_main_function_config_error(self, mock_load):
        """Test main function with configuration error."""
        mock_load.side_effect = FileNotFoundError("Config file not found")
        
        with patch('sys.argv', ['run_banking77.py', 'nonexistent.yaml']):
            with pytest.raises(SystemExit):
                main()
    
    def test_main_function_no_args(self):
        """Test main function without arguments."""
        with patch('sys.argv', ['run_banking77.py']):
            with pytest.raises(SystemExit):
                main()


@patch('data.dataset.DatasetManager')
@patch('models.student_model.StudentModel')
@patch('models.teacher_model.TeacherModel')
@patch('training.trainer.OnlineTrainer')
class TestRunExperiment:
    """Test the main experiment running functionality."""
    
    def test_run_experiment_basic(self, mock_trainer_class, mock_teacher_class, 
                                 mock_student_class, mock_dataset_class):
        """Test basic experiment execution."""
        # Mock configuration
        config = {
            "experiment": {"name": "test_experiment"},
            "model": {
                "student": {"model_name": "distilbert-base-uncased", "num_classes": 77},
                "teacher": {"model_name": "gpt-3.5-turbo"}
            },
            "data": {"dataset_name": "banking77"},
            "training": {"num_epochs": 1}
        }
        
        # Mock dataset manager
        mock_dataset = Mock()
        mock_dataset.get_train_dataloader.return_value = Mock()
        mock_dataset.get_val_dataloader.return_value = Mock()
        mock_dataset.get_test_data.return_value = [
            {"text": "test", "intent": "test_intent"}
        ]
        mock_dataset_class.return_value = mock_dataset
        
        # Mock models
        mock_student = Mock()
        mock_teacher = Mock()
        mock_student_class.return_value = mock_student
        mock_teacher_class.return_value = mock_teacher
        
        # Mock trainer
        mock_trainer = Mock()
        mock_trainer.train.return_value = {"train_loss": 0.5}
        mock_trainer_class.return_value = mock_trainer
        
        # Mock evaluation results
        with patch('run_banking77.evaluate_model') as mock_evaluate:
            mock_evaluate.return_value = {
                "accuracy": 0.85,
                "f1_score": 0.82
            }
            
            results = run_experiment(config)
            
            assert "accuracy" in results
            assert "f1_score" in results
            assert "training_metrics" in results
    
    def test_run_experiment_with_tracking(self, mock_trainer_class, mock_teacher_class,
                                        mock_student_class, mock_dataset_class):
        """Test experiment execution with tracking."""
        config = {
            "experiment": {"name": "test_experiment"},
            "model": {
                "student": {"model_name": "distilbert-base-uncased", "num_classes": 77},
                "teacher": {"model_name": "gpt-3.5-turbo"}
            },
            "data": {"dataset_name": "banking77"},
            "training": {"num_epochs": 1}
        }
        
        # Mock tracker
        mock_tracker = Mock()
        
        # Setup mocks similar to basic test
        mock_dataset = Mock()
        mock_dataset.get_train_dataloader.return_value = Mock()
        mock_dataset.get_val_dataloader.return_value = Mock()
        mock_dataset.get_test_data.return_value = [{"text": "test", "intent": "test_intent"}]
        mock_dataset_class.return_value = mock_dataset
        
        mock_student = Mock()
        mock_teacher = Mock()
        mock_student_class.return_value = mock_student
        mock_teacher_class.return_value = mock_teacher
        
        mock_trainer = Mock()
        mock_trainer.train.return_value = {"train_loss": 0.5}
        mock_trainer_class.return_value = mock_trainer
        
        with patch('run_banking77.evaluate_model') as mock_evaluate:
            mock_evaluate.return_value = {"accuracy": 0.85}
            
            results = run_experiment(config, tracker=mock_tracker)
            
            # Verify tracker was used
            mock_tracker.log_parameters.assert_called()
            mock_tracker.log_metrics.assert_called()
    
    def test_run_experiment_training_failure(self, mock_trainer_class, mock_teacher_class,
                                           mock_student_class, mock_dataset_class):
        """Test experiment execution with training failure."""
        config = {
            "experiment": {"name": "test_experiment"},
            "model": {
                "student": {"model_name": "distilbert-base-uncased", "num_classes": 77},
                "teacher": {"model_name": "gpt-3.5-turbo"}
            },
            "data": {"dataset_name": "banking77"},
            "training": {"num_epochs": 1}
        }
        
        # Mock dataset and models
        mock_dataset = Mock()
        mock_dataset_class.return_value = mock_dataset
        mock_student_class.return_value = Mock()
        mock_teacher_class.return_value = Mock()
        
        # Mock trainer to raise exception
        mock_trainer = Mock()
        mock_trainer.train.side_effect = RuntimeError("Training failed")
        mock_trainer_class.return_value = mock_trainer
        
        with pytest.raises(RuntimeError, match="Training failed"):
            run_experiment(config)


@pytest.mark.integration
class TestExperimentIntegration:
    """Integration tests for the complete experiment pipeline."""
    
    def test_full_experiment_pipeline(self, temp_config_file):
        """Test the complete experiment pipeline end-to-end."""
        # Create a minimal valid configuration
        config_data = {
            "experiment": {
                "name": "integration_test",
                "seed": 42,
                "device": "cpu"
            },
            "model": {
                "student": {
                    "model_name": "distilbert-base-uncased",
                    "num_classes": 77,
                    "max_length": 128
                },
                "teacher": {
                    "model_name": "gpt-3.5-turbo",
                    "api_key": "test_key"
                }
            },
            "data": {
                "dataset_name": "banking77",
                "train_size": 0.8,
                "val_size": 0.1,
                "test_size": 0.1,
                "max_samples": 100  # Limit for testing
            },
            "training": {
                "batch_size": 8,
                "learning_rate": 2e-5,
                "num_epochs": 1,
                "warmup_steps": 10
            },
            "output": {
                "results_dir": "test_results",
                "save_model": False
            }
        }
        
        with open(temp_config_file, 'w') as f:
            yaml.dump(config_data, f)
        
        # Mock external dependencies
        with patch('data.dataset.DatasetManager') as mock_dataset_class, \
             patch('models.student_model.StudentModel') as mock_student_class, \
             patch('models.teacher_model.TeacherModel') as mock_teacher_class, \
             patch('training.trainer.OnlineTrainer') as mock_trainer_class, \
             patch('run_banking77.evaluate_model') as mock_evaluate:
            
            # Setup mocks
            mock_dataset = Mock()
            mock_dataset.get_test_data.return_value = [
                {"text": "test query", "intent": "test_intent"}
            ]
            mock_dataset_class.return_value = mock_dataset
            
            mock_student_class.return_value = Mock()
            mock_teacher_class.return_value = Mock()
            
            mock_trainer = Mock()
            mock_trainer.train.return_value = {"train_loss": 0.5}
            mock_trainer_class.return_value = mock_trainer
            
            mock_evaluate.return_value = {
                "accuracy": 0.85,
                "f1_score": 0.82,
                "precision": 0.83,
                "recall": 0.81
            }
            
            # Run the experiment
            with patch('sys.argv', ['run_banking77.py', temp_config_file]):
                try:
                    main()
                except SystemExit as e:
                    # Should exit successfully
                    assert e.code == 0 or e.code is None
    
    def test_experiment_with_real_config_validation(self):
        """Test experiment with realistic configuration validation."""
        # Test various configuration scenarios
        configs_to_test = [
            # Minimal config
            {
                "experiment": {"name": "minimal_test"},
                "model": {
                    "student": {"model_name": "distilbert-base-uncased", "num_classes": 77},
                    "teacher": {"model_name": "gpt-3.5-turbo"}
                }
            },
            # Full config
            {
                "experiment": {
                    "name": "full_test",
                    "seed": 42,
                    "device": "cpu"
                },
                "model": {
                    "student": {
                        "model_name": "distilbert-base-uncased",
                        "num_classes": 77,
                        "max_length": 128,
                        "dropout": 0.1
                    },
                    "teacher": {
                        "model_name": "gpt-3.5-turbo",
                        "api_key": "test_key",
                        "temperature": 0.7
                    }
                },
                "data": {
                    "dataset_name": "banking77",
                    "train_size": 0.8,
                    "val_size": 0.1,
                    "test_size": 0.1
                },
                "training": {
                    "batch_size": 32,
                    "learning_rate": 2e-5,
                    "num_epochs": 3,
                    "warmup_steps": 100
                },
                "tracking": {
                    "enable_mlflow": True,
                    "enable_wandb": False
                }
            }
        ]
        
        for i, config in enumerate(configs_to_test):
            with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
                yaml.dump(config, f)
                config_file = f.name
            
            try:
                # Should be able to load without errors
                loaded_config = load_experiment_config(config_file)
                assert loaded_config is not None
                assert "experiment" in loaded_config
                assert "model" in loaded_config
            finally:
                os.unlink(config_file)


# Fixtures
@pytest.fixture
def temp_config_file():
    """Create a temporary configuration file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        config_file = f.name
    
    yield config_file
    
    # Cleanup
    if os.path.exists(config_file):
        os.unlink(config_file)


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing."""
    return [
        {"text": "My account is blocked", "intent": "account_blocked"},
        {"text": "When will my card arrive?", "intent": "card_delivery_estimate"},
        {"text": "I want to transfer money", "intent": "transfer"},
        {"text": "Check my balance", "intent": "balance"}
    ]


if __name__ == "__main__":
    pytest.main([__file__])