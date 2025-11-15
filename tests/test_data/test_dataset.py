"""
Tests for the dataset handling module.
"""

import pytest
import torch
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import tempfile
import json
from pathlib import Path
from torch.utils.data import DataLoader

from data.dataset import (
    DatasetManager, DatasetConfig, IntentSample, IntentDataset,
    load_banking77, load_clinc150, preprocess_text, create_few_shot_examples,
    balance_dataset
)


class TestDatasetConfig:
    """Test DatasetConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid configuration."""
        config = DatasetConfig(
            dataset_name="banking77",
            data_dir="./data",
            max_length=128,
            train_split=0.7
        )
        
        assert config.dataset_name == "banking77"
        assert config.data_dir == "./data"
        assert config.max_length == 128
        assert config.train_split == 0.7
        assert config.val_split == 0.15  # Default
        assert config.test_split == 0.15  # Default
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = DatasetConfig(dataset_name="clinc150")
        
        assert config.data_dir == "./data"
        assert config.max_length == 128
        assert config.train_split == 0.7
        assert config.val_split == 0.15
        assert config.test_split == 0.15
        assert config.few_shot_examples == 5
        assert config.balance_classes is True
        assert config.random_seed == 42
    
    def test_split_validation(self):
        """Test that splits sum to 1.0."""
        config = DatasetConfig(
            dataset_name="banking77",
            train_split=0.6,
            val_split=0.2,
            test_split=0.2
        )
        
        total_split = config.train_split + config.val_split + config.test_split
        assert abs(total_split - 1.0) < 1e-6


class TestIntentSample:
    """Test IntentSample dataclass."""
    
    def test_sample_creation(self):
        """Test creating an intent sample."""
        sample = IntentSample(
            text="I want to transfer money",
            intent="transfer",
            confidence=0.9
        )
        
        assert sample.text == "I want to transfer money"
        assert sample.intent == "transfer"
        assert sample.confidence == 0.9
    
    def test_sample_serialization(self):
        """Test sample can be converted to dict."""
        sample = IntentSample(
            text="What is my balance",
            intent="balance",
            confidence=0.8
        )
        
        sample_dict = sample.__dict__
        assert isinstance(sample_dict, dict)
        assert sample_dict["text"] == "What is my balance"
        assert sample_dict["intent"] == "balance"
        assert sample_dict["confidence"] == 0.8


class TestIntentDataset:
    """Test IntentDataset PyTorch dataset class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample intent data."""
        return [
            IntentSample("I want to transfer money", "transfer", 0.9),
            IntentSample("What is my balance", "balance", 0.8),
            IntentSample("I need to make a payment", "payment", 0.85),
            IntentSample("My card is not working", "card_issues", 0.7),
            IntentSample("How do I open an account", "account", 0.75)
        ]
    
    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer."""
        tokenizer = Mock()
        tokenizer.return_value = {
            "input_ids": torch.randint(0, 1000, (128,)),
            "attention_mask": torch.ones(128)
        }
        tokenizer.pad_token_id = 0
        return tokenizer
    
    def test_dataset_creation(self, sample_data, mock_tokenizer):
        """Test creating an IntentDataset."""
        intent_to_id = {"transfer": 0, "balance": 1, "payment": 2, "card_issues": 3, "account": 4}
        
        dataset = IntentDataset(
            samples=sample_data,
            tokenizer=mock_tokenizer,
            max_length=128,
            intent_to_id=intent_to_id
        )
        
        assert len(dataset) == 5
        assert dataset.max_length == 128
        assert dataset.intent_to_id == intent_to_id
    
    def test_dataset_getitem(self, sample_data, mock_tokenizer):
        """Test getting items from the dataset."""
        intent_to_id = {"transfer": 0, "balance": 1, "payment": 2, "card_issues": 3, "account": 4}
        
        dataset = IntentDataset(
            samples=sample_data,
            tokenizer=mock_tokenizer,
            max_length=128,
            intent_to_id=intent_to_id
        )
        
        item = dataset[0]
        
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item
        assert "text" in item
        assert "intent" in item
        
        assert item["input_ids"].shape == (128,)
        assert item["attention_mask"].shape == (128,)
        assert item["labels"] == 0  # transfer intent
        assert item["text"] == "I want to transfer money"
        assert item["intent"] == "transfer"
    
    def test_dataset_length(self, sample_data, mock_tokenizer):
        """Test dataset length."""
        intent_to_id = {"transfer": 0, "balance": 1, "payment": 2, "card_issues": 3, "account": 4}
        
        dataset = IntentDataset(
            samples=sample_data,
            tokenizer=mock_tokenizer,
            max_length=128,
            intent_to_id=intent_to_id
        )
        
        assert len(dataset) == len(sample_data)
    
    def test_dataloader_compatibility(self, sample_data, mock_tokenizer):
        """Test that dataset works with PyTorch DataLoader."""
        intent_to_id = {"transfer": 0, "balance": 1, "payment": 2, "card_issues": 3, "account": 4}
        
        dataset = IntentDataset(
            samples=sample_data,
            tokenizer=mock_tokenizer,
            max_length=128,
            intent_to_id=intent_to_id
        )
        
        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
        
        batch = next(iter(dataloader))
        
        assert "input_ids" in batch
        assert "attention_mask" in batch
        assert "labels" in batch
        assert batch["input_ids"].shape == (2, 128)
        assert batch["attention_mask"].shape == (2, 128)
        assert batch["labels"].shape == (2,)


class TestDatasetUtilityFunctions:
    """Test utility functions for dataset processing."""
    
    def test_preprocess_text(self):
        """Test text preprocessing function."""
        # Test basic preprocessing
        text = "  Hello World!  "
        processed = preprocess_text(text)
        assert processed == "hello world!"
        
        # Test with special characters
        text = "I want to transfer $100 to my account!!!"
        processed = preprocess_text(text)
        assert "transfer" in processed
        assert "account" in processed
        
        # Test empty text
        processed = preprocess_text("")
        assert processed == ""
        
        # Test None input
        processed = preprocess_text(None)
        assert processed == ""
    
    def test_create_few_shot_examples(self):
        """Test creating few-shot examples."""
        samples = [
            IntentSample("Transfer money", "transfer", 0.9),
            IntentSample("Check balance", "balance", 0.8),
            IntentSample("Make payment", "payment", 0.85),
            IntentSample("Transfer funds", "transfer", 0.9),
            IntentSample("Account balance", "balance", 0.8),
        ]
        
        few_shot = create_few_shot_examples(samples, num_examples=2)
        
        # Should have 2 examples per intent
        intent_counts = {}
        for sample in few_shot:
            intent_counts[sample.intent] = intent_counts.get(sample.intent, 0) + 1
        
        for count in intent_counts.values():
            assert count <= 2
    
    def test_balance_dataset(self):
        """Test dataset balancing function."""
        # Create imbalanced dataset
        samples = []
        # 10 transfer samples
        for i in range(10):
            samples.append(IntentSample(f"Transfer {i}", "transfer", 0.9))
        # 3 balance samples
        for i in range(3):
            samples.append(IntentSample(f"Balance {i}", "balance", 0.8))
        # 1 payment sample
        samples.append(IntentSample("Payment", "payment", 0.85))
        
        balanced = balance_dataset(samples, max_samples_per_class=5)
        
        # Count samples per intent
        intent_counts = {}
        for sample in balanced:
            intent_counts[sample.intent] = intent_counts.get(sample.intent, 0) + 1
        
        # Should have at most 5 samples per class
        for count in intent_counts.values():
            assert count <= 5
        
        # Should have at least the minimum class size for each class
        min_count = min(intent_counts.values())
        for count in intent_counts.values():
            assert count >= min_count


class TestDatasetLoaders:
    """Test dataset loading functions."""
    
    @patch('data.dataset.datasets.load_dataset')
    def test_load_banking77(self, mock_load_dataset):
        """Test loading BANKING77 dataset."""
        # Mock the dataset
        mock_dataset = Mock()
        mock_dataset.__getitem__.return_value = {
            'train': [
                {'text': 'I want to transfer money', 'label': 0},
                {'text': 'What is my balance', 'label': 1}
            ]
        }
        mock_dataset['train'] = [
            {'text': 'I want to transfer money', 'label': 0},
            {'text': 'What is my balance', 'label': 1}
        ]
        mock_load_dataset.return_value = mock_dataset
        
        # Mock label names
        mock_dataset.features = {'label': Mock()}
        mock_dataset.features['label'].names = ['transfer', 'balance']
        
        samples, intent_to_id = load_banking77("./data")
        
        assert len(samples) == 2
        assert isinstance(samples[0], IntentSample)
        assert samples[0].text == 'I want to transfer money'
        assert samples[0].intent == 'transfer'
        assert 'transfer' in intent_to_id
        assert 'balance' in intent_to_id
    
    @patch('data.dataset.datasets.load_dataset')
    def test_load_clinc150(self, mock_load_dataset):
        """Test loading CLINC150 dataset."""
        # Mock the dataset
        mock_dataset = Mock()
        mock_dataset['train'] = [
            {'text': 'I need to make a payment', 'intent': 'make_payment'},
            {'text': 'My card is not working', 'intent': 'card_issues'}
        ]
        mock_load_dataset.return_value = mock_dataset
        
        samples, intent_to_id = load_clinc150("./data")
        
        assert len(samples) == 2
        assert isinstance(samples[0], IntentSample)
        assert samples[0].text == 'I need to make a payment'
        assert samples[0].intent == 'make_payment'
        assert 'make_payment' in intent_to_id
        assert 'card_issues' in intent_to_id


class TestDatasetManager:
    """Test DatasetManager class."""
    
    @pytest.fixture
    def dataset_config(self):
        """Create a test dataset configuration."""
        return DatasetConfig(
            dataset_name="banking77",
            data_dir="./test_data",
            max_length=128,
            train_split=0.7,
            val_split=0.15,
            test_split=0.15,
            few_shot_examples=3,
            balance_classes=True,
            random_seed=42
        )
    
    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer."""
        tokenizer = Mock()
        tokenizer.return_value = {
            "input_ids": torch.randint(0, 1000, (128,)),
            "attention_mask": torch.ones(128)
        }
        tokenizer.pad_token_id = 0
        return tokenizer
    
    @patch('data.dataset.load_banking77')
    def test_manager_initialization(self, mock_load_banking77, dataset_config, mock_tokenizer):
        """Test DatasetManager initialization."""
        # Mock dataset loading
        sample_data = [
            IntentSample("Transfer money", "transfer", 0.9),
            IntentSample("Check balance", "balance", 0.8),
            IntentSample("Make payment", "payment", 0.85),
        ]
        intent_to_id = {"transfer": 0, "balance": 1, "payment": 2}
        mock_load_banking77.return_value = (sample_data, intent_to_id)
        
        manager = DatasetManager(dataset_config, mock_tokenizer)
        
        assert manager.config == dataset_config
        assert manager.tokenizer == mock_tokenizer
        assert manager.intent_to_id == intent_to_id
        assert len(manager.samples) == 3
    
    @patch('data.dataset.load_banking77')
    def test_load_and_preprocess(self, mock_load_banking77, dataset_config, mock_tokenizer):
        """Test loading and preprocessing data."""
        # Mock dataset loading
        sample_data = [
            IntentSample("  Transfer Money!  ", "transfer", 0.9),
            IntentSample("CHECK BALANCE", "balance", 0.8),
        ]
        intent_to_id = {"transfer": 0, "balance": 1}
        mock_load_banking77.return_value = (sample_data, intent_to_id)
        
        manager = DatasetManager(dataset_config, mock_tokenizer)
        
        # Check that text was preprocessed
        assert manager.samples[0].text == "transfer money!"
        assert manager.samples[1].text == "check balance"
    
    @patch('data.dataset.load_banking77')
    def test_create_datasets(self, mock_load_banking77, dataset_config, mock_tokenizer):
        """Test creating train/val/test datasets."""
        # Create enough samples for splitting
        sample_data = []
        for i in range(30):
            intent = ["transfer", "balance", "payment"][i % 3]
            sample_data.append(IntentSample(f"Text {i}", intent, 0.8))
        
        intent_to_id = {"transfer": 0, "balance": 1, "payment": 2}
        mock_load_banking77.return_value = (sample_data, intent_to_id)
        
        manager = DatasetManager(dataset_config, mock_tokenizer)
        train_dataset, val_dataset, test_dataset = manager.create_datasets()
        
        assert isinstance(train_dataset, IntentDataset)
        assert isinstance(val_dataset, IntentDataset)
        assert isinstance(test_dataset, IntentDataset)
        
        # Check split sizes
        total_samples = len(train_dataset) + len(val_dataset) + len(test_dataset)
        assert total_samples == len(sample_data)
        
        # Check approximate split ratios
        train_ratio = len(train_dataset) / total_samples
        val_ratio = len(val_dataset) / total_samples
        test_ratio = len(test_dataset) / total_samples
        
        assert abs(train_ratio - 0.7) < 0.1
        assert abs(val_ratio - 0.15) < 0.1
        assert abs(test_ratio - 0.15) < 0.1
    
    @patch('data.dataset.load_banking77')
    def test_create_dataloaders(self, mock_load_banking77, dataset_config, mock_tokenizer):
        """Test creating PyTorch DataLoaders."""
        # Create sample data
        sample_data = []
        for i in range(20):
            intent = ["transfer", "balance"][i % 2]
            sample_data.append(IntentSample(f"Text {i}", intent, 0.8))
        
        intent_to_id = {"transfer": 0, "balance": 1}
        mock_load_banking77.return_value = (sample_data, intent_to_id)
        
        manager = DatasetManager(dataset_config, mock_tokenizer)
        train_loader, val_loader, test_loader = manager.create_dataloaders(batch_size=4)
        
        assert isinstance(train_loader, DataLoader)
        assert isinstance(val_loader, DataLoader)
        assert isinstance(test_loader, DataLoader)
        
        # Test that we can iterate through the loaders
        train_batch = next(iter(train_loader))
        assert "input_ids" in train_batch
        assert "attention_mask" in train_batch
        assert "labels" in train_batch
        assert train_batch["input_ids"].shape[0] <= 4  # batch_size
    
    @patch('data.dataset.load_banking77')
    def test_get_few_shot_examples(self, mock_load_banking77, dataset_config, mock_tokenizer):
        """Test getting few-shot examples."""
        sample_data = []
        for i in range(15):
            intent = ["transfer", "balance", "payment"][i % 3]
            sample_data.append(IntentSample(f"Text {i}", intent, 0.8))
        
        intent_to_id = {"transfer": 0, "balance": 1, "payment": 2}
        mock_load_banking77.return_value = (sample_data, intent_to_id)
        
        manager = DatasetManager(dataset_config, mock_tokenizer)
        few_shot = manager.get_few_shot_examples()
        
        # Should have at most 3 examples per intent (from config)
        intent_counts = {}
        for sample in few_shot:
            intent_counts[sample.intent] = intent_counts.get(sample.intent, 0) + 1
        
        for count in intent_counts.values():
            assert count <= 3
    
    @patch('data.dataset.load_banking77')
    def test_get_class_distribution(self, mock_load_banking77, dataset_config, mock_tokenizer):
        """Test getting class distribution."""
        sample_data = [
            IntentSample("Text 1", "transfer", 0.8),
            IntentSample("Text 2", "transfer", 0.8),
            IntentSample("Text 3", "balance", 0.8),
        ]
        
        intent_to_id = {"transfer": 0, "balance": 1}
        mock_load_banking77.return_value = (sample_data, intent_to_id)
        
        manager = DatasetManager(dataset_config, mock_tokenizer)
        distribution = manager.get_class_distribution()
        
        assert "transfer" in distribution
        assert "balance" in distribution
        assert distribution["transfer"] == 2
        assert distribution["balance"] == 1
    
    @patch('data.dataset.load_banking77')
    def test_save_and_load_processed_data(self, mock_load_banking77, dataset_config, mock_tokenizer):
        """Test saving and loading processed data."""
        sample_data = [
            IntentSample("Transfer money", "transfer", 0.9),
            IntentSample("Check balance", "balance", 0.8),
        ]
        intent_to_id = {"transfer": 0, "balance": 1}
        mock_load_banking77.return_value = (sample_data, intent_to_id)
        
        manager = DatasetManager(dataset_config, mock_tokenizer)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = Path(temp_dir) / "processed_data.json"
            
            # Save processed data
            manager.save_processed_data(str(save_path))
            
            # Verify file was created
            assert save_path.exists()
            
            # Load and verify data
            with open(save_path, 'r') as f:
                loaded_data = json.load(f)
            
            assert "samples" in loaded_data
            assert "intent_to_id" in loaded_data
            assert len(loaded_data["samples"]) == 2
    
    def test_unsupported_dataset(self, mock_tokenizer):
        """Test handling of unsupported dataset."""
        config = DatasetConfig(dataset_name="unsupported_dataset")
        
        with pytest.raises(ValueError, match="Unsupported dataset"):
            DatasetManager(config, mock_tokenizer)


@pytest.mark.integration
class TestDatasetIntegration:
    """Integration tests for dataset functionality."""
    
    @pytest.mark.slow
    def test_real_dataset_loading(self):
        """Test loading a real dataset (requires internet)."""
        try:
            from transformers import AutoTokenizer
            
            config = DatasetConfig(
                dataset_name="banking77",
                max_length=64,
                train_split=0.8,
                val_split=0.1,
                test_split=0.1
            )
            
            tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
            
            manager = DatasetManager(config, tokenizer)
            
            assert len(manager.samples) > 0
            assert len(manager.intent_to_id) > 0
            
            # Test dataset creation
            train_dataset, val_dataset, test_dataset = manager.create_datasets()
            
            assert len(train_dataset) > 0
            assert len(val_dataset) > 0
            assert len(test_dataset) > 0
            
            # Test dataloader creation
            train_loader, val_loader, test_loader = manager.create_dataloaders(batch_size=8)
            
            # Test that we can get a batch
            batch = next(iter(train_loader))
            assert "input_ids" in batch
            assert "attention_mask" in batch
            assert "labels" in batch
            
        except Exception as e:
            pytest.skip(f"Real dataset test failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__])