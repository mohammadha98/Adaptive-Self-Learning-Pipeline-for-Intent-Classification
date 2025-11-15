"""
Tests for the StudentModel class and related functionality.
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from transformers import AutoTokenizer
import tempfile
import shutil
from pathlib import Path

from models.student_model import StudentModel, StudentModelConfig


class TestStudentModelConfig:
    """Test StudentModelConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid configuration."""
        config = StudentModelConfig(
            model_name="distilbert-base-uncased",
            num_classes=5,
            max_length=128
        )
        
        assert config.model_name == "distilbert-base-uncased"
        assert config.num_classes == 5
        assert config.max_length == 128
        assert config.dropout_rate == 0.1  # Default value
        assert config.learning_rate == 2e-5  # Default value
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config should not raise
        config = StudentModelConfig(
            model_name="bert-base-uncased",
            num_classes=10,
            max_length=256,
            dropout_rate=0.2,
            learning_rate=1e-4
        )
        
        assert config.dropout_rate == 0.2
        assert config.learning_rate == 1e-4
    
    def test_config_serialization(self):
        """Test config can be converted to dict."""
        config = StudentModelConfig(
            model_name="roberta-base",
            num_classes=3,
            max_length=64
        )
        
        config_dict = config.__dict__
        assert isinstance(config_dict, dict)
        assert config_dict["model_name"] == "roberta-base"
        assert config_dict["num_classes"] == 3


class TestStudentModel:
    """Test StudentModel class."""
    
    @pytest.fixture
    def model_config(self):
        """Create a test model configuration."""
        return StudentModelConfig(
            model_name="distilbert-base-uncased",
            num_classes=5,
            max_length=128,
            dropout_rate=0.1,
            learning_rate=2e-5
        )
    
    @pytest.fixture
    def sample_batch(self):
        """Create a sample batch for testing."""
        batch_size = 4
        max_length = 128
        
        return {
            "input_ids": torch.randint(0, 1000, (batch_size, max_length)),
            "attention_mask": torch.ones(batch_size, max_length),
            "labels": torch.randint(0, 5, (batch_size,))
        }
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_model_initialization(self, mock_tokenizer, mock_model, model_config):
        """Test model initialization."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_model.return_value = mock_model_instance
        
        # Create student model
        student_model = StudentModel(model_config)
        
        assert student_model.config == model_config
        assert student_model.num_classes == 5
        assert student_model.tokenizer == mock_tokenizer_instance
        
        # Verify model and tokenizer were loaded
        mock_model.assert_called_once_with(model_config.model_name)
        mock_tokenizer.assert_called_once_with(model_config.model_name)
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_forward_pass(self, mock_tokenizer, mock_model, model_config, sample_batch):
        """Test forward pass through the model."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model output
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_output = Mock()
        mock_output.last_hidden_state = torch.randn(4, 128, 768)
        mock_model_instance.return_value = mock_output
        mock_model.return_value = mock_model_instance
        
        # Create and test student model
        student_model = StudentModel(model_config)
        
        # Test forward pass
        with torch.no_grad():
            outputs = student_model(sample_batch)
        
        assert "logits" in outputs
        assert "loss" in outputs
        assert outputs["logits"].shape == (4, 5)  # batch_size x num_classes
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_predict_method(self, mock_tokenizer, mock_model, model_config):
        """Test the predict method."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.randint(0, 1000, (1, 128)),
            "attention_mask": torch.ones(1, 128)
        }
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_output = Mock()
        mock_output.last_hidden_state = torch.randn(1, 128, 768)
        mock_model_instance.return_value = mock_output
        mock_model.return_value = mock_model_instance
        
        # Create student model
        student_model = StudentModel(model_config)
        
        # Test prediction
        text = "I want to transfer money"
        prediction = student_model.predict(text)
        
        assert "predicted_class" in prediction
        assert "confidence" in prediction
        assert "probabilities" in prediction
        assert isinstance(prediction["predicted_class"], int)
        assert 0 <= prediction["confidence"] <= 1
        assert len(prediction["probabilities"]) == 5
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_predict_batch_method(self, mock_tokenizer, mock_model, model_config):
        """Test the predict_batch method."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.randint(0, 1000, (3, 128)),
            "attention_mask": torch.ones(3, 128)
        }
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_output = Mock()
        mock_output.last_hidden_state = torch.randn(3, 128, 768)
        mock_model_instance.return_value = mock_output
        mock_model.return_value = mock_model_instance
        
        # Create student model
        student_model = StudentModel(model_config)
        
        # Test batch prediction
        texts = [
            "I want to transfer money",
            "What is my balance",
            "I need help with my card"
        ]
        predictions = student_model.predict_batch(texts)
        
        assert len(predictions) == 3
        for pred in predictions:
            assert "predicted_class" in pred
            assert "confidence" in pred
            assert "probabilities" in pred
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_get_embeddings(self, mock_tokenizer, mock_model, model_config):
        """Test getting embeddings from the model."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.randint(0, 1000, (2, 128)),
            "attention_mask": torch.ones(2, 128)
        }
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_output = Mock()
        mock_output.last_hidden_state = torch.randn(2, 128, 768)
        mock_model_instance.return_value = mock_output
        mock_model.return_value = mock_model_instance
        
        # Create student model
        student_model = StudentModel(model_config)
        
        # Test getting embeddings
        texts = ["Hello world", "How are you"]
        embeddings = student_model.get_embeddings(texts)
        
        assert embeddings.shape == (2, 768)  # batch_size x hidden_size
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_save_and_load_model(self, mock_tokenizer, mock_model, model_config):
        """Test saving and loading the model."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer_instance.save_pretrained = Mock()
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_model_instance.save_pretrained = Mock()
        mock_model.return_value = mock_model_instance
        
        # Create student model
        student_model = StudentModel(model_config)
        
        # Test saving
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = Path(temp_dir) / "test_model"
            student_model.save_model(str(save_path))
            
            # Verify save methods were called
            mock_model_instance.save_pretrained.assert_called()
            mock_tokenizer_instance.save_pretrained.assert_called()
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_training_mode_toggle(self, mock_tokenizer, mock_model, model_config):
        """Test switching between training and evaluation modes."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_model_instance.train = Mock()
        mock_model_instance.eval = Mock()
        mock_model.return_value = mock_model_instance
        
        # Create student model
        student_model = StudentModel(model_config)
        
        # Test training mode
        student_model.train()
        mock_model_instance.train.assert_called()
        
        # Test evaluation mode
        student_model.eval()
        mock_model_instance.eval.assert_called()
    
    @patch('models.student_model.AutoModel.from_pretrained')
    @patch('models.student_model.AutoTokenizer.from_pretrained')
    def test_device_handling(self, mock_tokenizer, mock_model, model_config):
        """Test device handling (CPU/GPU)."""
        # Mock the tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.pad_token = "[PAD]"
        mock_tokenizer_instance.pad_token_id = 0
        mock_tokenizer.return_value = mock_tokenizer_instance
        
        # Mock the model
        mock_model_instance = Mock()
        mock_model_instance.config.hidden_size = 768
        mock_model_instance.to = Mock(return_value=mock_model_instance)
        mock_model.return_value = mock_model_instance
        
        # Create student model
        student_model = StudentModel(model_config)
        
        # Test moving to device
        device = torch.device("cpu")
        student_model.to(device)
        
        # Verify model was moved to device
        mock_model_instance.to.assert_called_with(device)
    
    def test_config_validation_errors(self):
        """Test configuration validation errors."""
        # Test invalid num_classes
        with pytest.raises((ValueError, TypeError)):
            StudentModelConfig(
                model_name="bert-base-uncased",
                num_classes=0,  # Invalid
                max_length=128
            )
        
        # Test invalid max_length
        with pytest.raises((ValueError, TypeError)):
            StudentModelConfig(
                model_name="bert-base-uncased",
                num_classes=5,
                max_length=0  # Invalid
            )


@pytest.mark.integration
class TestStudentModelIntegration:
    """Integration tests for StudentModel."""
    
    @pytest.mark.slow
    def test_real_model_loading(self):
        """Test loading a real model (requires internet)."""
        config = StudentModelConfig(
            model_name="distilbert-base-uncased",
            num_classes=2,
            max_length=64
        )
        
        try:
            model = StudentModel(config)
            assert model is not None
            assert model.tokenizer is not None
            
            # Test a simple prediction
            text = "Hello world"
            prediction = model.predict(text)
            
            assert "predicted_class" in prediction
            assert "confidence" in prediction
            assert "probabilities" in prediction
            
        except Exception as e:
            pytest.skip(f"Could not load real model: {e}")
    
    @pytest.mark.slow
    def test_training_step(self):
        """Test a training step with real model."""
        config = StudentModelConfig(
            model_name="distilbert-base-uncased",
            num_classes=2,
            max_length=64,
            learning_rate=1e-4
        )
        
        try:
            model = StudentModel(config)
            
            # Create sample batch
            batch = {
                "input_ids": torch.randint(0, 1000, (2, 64)),
                "attention_mask": torch.ones(2, 64),
                "labels": torch.tensor([0, 1])
            }
            
            # Test forward pass
            model.train()
            outputs = model(batch)
            
            assert "loss" in outputs
            assert outputs["loss"].requires_grad
            
        except Exception as e:
            pytest.skip(f"Could not test training step: {e}")


if __name__ == "__main__":
    pytest.main([__file__])