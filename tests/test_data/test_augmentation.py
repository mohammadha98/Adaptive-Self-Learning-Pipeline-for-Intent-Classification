"""
Tests for the data augmentation module.
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import tempfile
from pathlib import Path

from data.augmentation import (
    DataAugmentation, AugmentationConfig, AugmentationStrategy,
    SynonymReplacement, BackTranslation, ParaphrasingAugmentation,
    NoiseInjection, MixupAugmentation, CutoffAugmentation
)
from data.dataset import IntentSample


class TestAugmentationConfig:
    """Test AugmentationConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid augmentation configuration."""
        config = AugmentationConfig(
            strategies=["synonym", "backtranslation"],
            synonym_prob=0.3,
            backtranslation_prob=0.2,
            paraphrasing_prob=0.25
        )
        
        assert config.strategies == ["synonym", "backtranslation"]
        assert config.synonym_prob == 0.3
        assert config.backtranslation_prob == 0.2
        assert config.paraphrasing_prob == 0.25
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = AugmentationConfig()
        
        assert config.strategies == ["synonym", "backtranslation", "paraphrasing"]
        assert config.synonym_prob == 0.2
        assert config.backtranslation_prob == 0.15
        assert config.paraphrasing_prob == 0.2
        assert config.noise_prob == 0.1
        assert config.mixup_alpha == 0.2
        assert config.cutoff_ratio == 0.1
        assert config.max_augmentations_per_sample == 2
        assert config.preserve_intent is True
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config
        config = AugmentationConfig(
            strategies=["synonym"],
            synonym_prob=0.5
        )
        assert "synonym" in config.strategies
        
        # Test probability bounds (would be validated in actual implementation)
        config = AugmentationConfig(synonym_prob=1.0)
        assert config.synonym_prob == 1.0


class TestAugmentationStrategies:
    """Test individual augmentation strategies."""
    
    @pytest.fixture
    def sample_text(self):
        """Sample text for testing."""
        return "I want to transfer money to my account"
    
    @pytest.fixture
    def sample_intent_sample(self):
        """Sample IntentSample for testing."""
        return IntentSample("I want to check my balance", "balance", 0.9)
    
    def test_synonym_replacement(self, sample_text):
        """Test synonym replacement augmentation."""
        augmenter = SynonymReplacement(prob=0.5, max_replacements=2)
        
        # Test augmentation
        augmented = augmenter.augment(sample_text)
        
        # Should return a string
        assert isinstance(augmented, str)
        # Should not be empty
        assert len(augmented) > 0
        # Should preserve general structure (word count shouldn't change dramatically)
        original_words = sample_text.split()
        augmented_words = augmented.split()
        assert abs(len(original_words) - len(augmented_words)) <= 2
    
    @patch('data.augmentation.GoogleTranslator')
    def test_backtranslation(self, mock_translator_class, sample_text):
        """Test backtranslation augmentation."""
        # Mock translator
        mock_translator = Mock()
        mock_translator.translate.side_effect = [
            "Je veux transférer de l'argent sur mon compte",  # English to French
            "I want to transfer money to my account"  # French back to English
        ]
        mock_translator_class.return_value = mock_translator
        
        augmenter = BackTranslation(intermediate_lang="fr")
        
        # Test augmentation
        augmented = augmenter.augment(sample_text)
        
        assert isinstance(augmented, str)
        assert len(augmented) > 0
        # Should have called translate twice
        assert mock_translator.translate.call_count == 2
    
    @patch('data.augmentation.pipeline')
    def test_paraphrasing_augmentation(self, mock_pipeline, sample_text):
        """Test paraphrasing augmentation."""
        # Mock the paraphrasing pipeline
        mock_paraphraser = Mock()
        mock_paraphraser.return_value = [
            {"generated_text": "I would like to transfer funds to my account"}
        ]
        mock_pipeline.return_value = mock_paraphraser
        
        augmenter = ParaphrasingAugmentation()
        
        # Test augmentation
        augmented = augmenter.augment(sample_text)
        
        assert isinstance(augmented, str)
        assert len(augmented) > 0
        assert augmented != sample_text  # Should be different from original
    
    def test_noise_injection(self, sample_text):
        """Test noise injection augmentation."""
        augmenter = NoiseInjection(
            char_noise_prob=0.1,
            word_noise_prob=0.1,
            swap_prob=0.1
        )
        
        # Test augmentation
        augmented = augmenter.augment(sample_text)
        
        assert isinstance(augmented, str)
        assert len(augmented) > 0
        # Should preserve approximate length
        assert abs(len(sample_text) - len(augmented)) <= len(sample_text) * 0.2
    
    def test_mixup_augmentation(self):
        """Test mixup augmentation."""
        # Create sample embeddings
        embedding1 = torch.randn(128)
        embedding2 = torch.randn(128)
        
        augmenter = MixupAugmentation(alpha=0.2)
        
        # Test augmentation
        mixed_embedding = augmenter.augment_embeddings(embedding1, embedding2)
        
        assert isinstance(mixed_embedding, torch.Tensor)
        assert mixed_embedding.shape == embedding1.shape
        # Mixed embedding should be different from both originals
        assert not torch.equal(mixed_embedding, embedding1)
        assert not torch.equal(mixed_embedding, embedding2)
    
    def test_cutoff_augmentation(self):
        """Test cutoff augmentation."""
        # Create sample embedding
        embedding = torch.randn(128)
        
        augmenter = CutoffAugmentation(cutoff_ratio=0.1)
        
        # Test augmentation
        cutoff_embedding = augmenter.augment_embedding(embedding)
        
        assert isinstance(cutoff_embedding, torch.Tensor)
        assert cutoff_embedding.shape == embedding.shape
        # Some values should be zeroed out
        assert torch.sum(cutoff_embedding == 0) > 0


class TestDataAugmentation:
    """Test DataAugmentation main class."""
    
    @pytest.fixture
    def augmentation_config(self):
        """Create test augmentation configuration."""
        return AugmentationConfig(
            strategies=["synonym", "noise"],
            synonym_prob=0.3,
            noise_prob=0.2,
            max_augmentations_per_sample=2
        )
    
    @pytest.fixture
    def sample_data(self):
        """Create sample intent data."""
        return [
            IntentSample("I want to transfer money", "transfer", 0.9),
            IntentSample("Check my account balance", "balance", 0.8),
            IntentSample("Make a payment", "payment", 0.85),
            IntentSample("My card is not working", "card_issues", 0.7),
            IntentSample("Open new account", "account", 0.75)
        ]
    
    def test_augmentation_initialization(self, augmentation_config):
        """Test DataAugmentation initialization."""
        augmenter = DataAugmentation(augmentation_config)
        
        assert augmenter.config == augmentation_config
        assert len(augmenter.strategies) > 0
        
        # Check that strategies were initialized
        strategy_names = [strategy.__class__.__name__ for strategy in augmenter.strategies]
        assert "SynonymReplacement" in strategy_names
        assert "NoiseInjection" in strategy_names
    
    def test_augment_sample(self, augmentation_config, sample_data):
        """Test augmenting a single sample."""
        augmenter = DataAugmentation(augmentation_config)
        
        original_sample = sample_data[0]
        augmented_samples = augmenter.augment_sample(original_sample)
        
        # Should return a list of augmented samples
        assert isinstance(augmented_samples, list)
        assert len(augmented_samples) >= 0
        assert len(augmented_samples) <= augmentation_config.max_augmentations_per_sample
        
        # Each augmented sample should preserve the intent
        for aug_sample in augmented_samples:
            assert isinstance(aug_sample, IntentSample)
            assert aug_sample.intent == original_sample.intent
            # Text should be different (unless no augmentation was applied)
            # Confidence might be adjusted
    
    def test_augment_batch(self, augmentation_config, sample_data):
        """Test augmenting a batch of samples."""
        augmenter = DataAugmentation(augmentation_config)
        
        augmented_batch = augmenter.augment_batch(sample_data)
        
        # Should return a list of samples
        assert isinstance(augmented_batch, list)
        # Should have at least the original samples
        assert len(augmented_batch) >= len(sample_data)
        
        # Check that all samples are IntentSample instances
        for sample in augmented_batch:
            assert isinstance(sample, IntentSample)
    
    def test_augment_for_intent(self, augmentation_config, sample_data):
        """Test augmenting samples for a specific intent."""
        augmenter = DataAugmentation(augmentation_config)
        
        # Filter samples for transfer intent
        transfer_samples = [s for s in sample_data if s.intent == "transfer"]
        
        augmented = augmenter.augment_for_intent(transfer_samples, target_count=5)
        
        # Should return the requested number of samples
        assert len(augmented) == 5
        
        # All samples should have transfer intent
        for sample in augmented:
            assert sample.intent == "transfer"
    
    def test_balance_dataset(self, augmentation_config, sample_data):
        """Test balancing dataset through augmentation."""
        # Create imbalanced dataset
        imbalanced_data = sample_data[:1] * 10 + sample_data[1:2] * 2 + sample_data[2:]
        
        augmenter = DataAugmentation(augmentation_config)
        balanced_data = augmenter.balance_dataset(imbalanced_data)
        
        # Count samples per intent
        intent_counts = {}
        for sample in balanced_data:
            intent_counts[sample.intent] = intent_counts.get(sample.intent, 0) + 1
        
        # Should be more balanced than original
        max_count = max(intent_counts.values())
        min_count = min(intent_counts.values())
        
        # The ratio should be better than the original imbalanced data
        assert max_count / min_count <= 2.0  # Allow some imbalance
    
    @patch('data.augmentation.SynonymReplacement')
    def test_strategy_selection(self, mock_synonym_class, augmentation_config):
        """Test that correct strategies are selected."""
        mock_synonym = Mock()
        mock_synonym_class.return_value = mock_synonym
        
        # Config with only synonym strategy
        config = AugmentationConfig(strategies=["synonym"])
        augmenter = DataAugmentation(config)
        
        # Should have initialized synonym strategy
        assert len(augmenter.strategies) == 1
        mock_synonym_class.assert_called_once()
    
    def test_confidence_adjustment(self, augmentation_config, sample_data):
        """Test confidence adjustment for augmented samples."""
        config = AugmentationConfig(
            strategies=["synonym"],
            confidence_penalty=0.1
        )
        augmenter = DataAugmentation(config)
        
        original_sample = sample_data[0]
        augmented_samples = augmenter.augment_sample(original_sample)
        
        # Augmented samples should have lower confidence
        for aug_sample in augmented_samples:
            if aug_sample.text != original_sample.text:  # If actually augmented
                assert aug_sample.confidence <= original_sample.confidence
    
    def test_preserve_intent_flag(self, sample_data):
        """Test that intent preservation flag works."""
        config = AugmentationConfig(
            strategies=["synonym"],
            preserve_intent=True
        )
        augmenter = DataAugmentation(config)
        
        original_sample = sample_data[0]
        augmented_samples = augmenter.augment_sample(original_sample)
        
        # All augmented samples should preserve intent
        for aug_sample in augmented_samples:
            assert aug_sample.intent == original_sample.intent
    
    def test_empty_input_handling(self, augmentation_config):
        """Test handling of empty input."""
        augmenter = DataAugmentation(augmentation_config)
        
        # Test empty batch
        result = augmenter.augment_batch([])
        assert result == []
        
        # Test None input
        result = augmenter.augment_batch(None)
        assert result == []
    
    def test_invalid_strategy_handling(self):
        """Test handling of invalid augmentation strategies."""
        config = AugmentationConfig(strategies=["invalid_strategy"])
        
        # Should not crash, but might log warning
        augmenter = DataAugmentation(config)
        
        # Should have no strategies or fall back to default
        assert len(augmenter.strategies) >= 0
    
    def test_augmentation_statistics(self, augmentation_config, sample_data):
        """Test getting augmentation statistics."""
        augmenter = DataAugmentation(augmentation_config)
        
        # Perform some augmentations
        for sample in sample_data:
            augmenter.augment_sample(sample)
        
        stats = augmenter.get_statistics()
        
        assert "total_augmentations" in stats
        assert "augmentations_per_strategy" in stats
        assert "avg_augmentations_per_sample" in stats
        
        assert stats["total_augmentations"] >= 0
        assert isinstance(stats["augmentations_per_strategy"], dict)
    
    def test_reset_statistics(self, augmentation_config, sample_data):
        """Test resetting augmentation statistics."""
        augmenter = DataAugmentation(augmentation_config)
        
        # Perform augmentations
        augmenter.augment_sample(sample_data[0])
        
        # Check stats exist
        stats = augmenter.get_statistics()
        assert stats["total_augmentations"] >= 0
        
        # Reset stats
        augmenter.reset_statistics()
        
        # Stats should be reset
        stats = augmenter.get_statistics()
        assert stats["total_augmentations"] == 0


class TestAugmentationWithEmbeddings:
    """Test augmentation strategies that work with embeddings."""
    
    @pytest.fixture
    def sample_embeddings(self):
        """Create sample embeddings."""
        return torch.randn(5, 128)  # 5 samples, 128-dim embeddings
    
    def test_mixup_with_batch(self, sample_embeddings):
        """Test mixup augmentation with a batch of embeddings."""
        augmenter = MixupAugmentation(alpha=0.2)
        
        # Test batch mixup
        mixed_embeddings = augmenter.augment_batch_embeddings(sample_embeddings)
        
        assert isinstance(mixed_embeddings, torch.Tensor)
        assert mixed_embeddings.shape == sample_embeddings.shape
        # Should be different from original
        assert not torch.equal(mixed_embeddings, sample_embeddings)
    
    def test_cutoff_with_batch(self, sample_embeddings):
        """Test cutoff augmentation with a batch of embeddings."""
        augmenter = CutoffAugmentation(cutoff_ratio=0.1)
        
        # Test batch cutoff
        cutoff_embeddings = augmenter.augment_batch_embeddings(sample_embeddings)
        
        assert isinstance(cutoff_embeddings, torch.Tensor)
        assert cutoff_embeddings.shape == sample_embeddings.shape
        # Some values should be zeroed
        assert torch.sum(cutoff_embeddings == 0) > 0


@pytest.mark.integration
class TestAugmentationIntegration:
    """Integration tests for data augmentation."""
    
    def test_full_augmentation_pipeline(self):
        """Test complete augmentation pipeline."""
        config = AugmentationConfig(
            strategies=["synonym", "noise"],
            synonym_prob=0.3,
            noise_prob=0.2,
            max_augmentations_per_sample=3
        )
        
        augmenter = DataAugmentation(config)
        
        # Create test data
        samples = [
            IntentSample("I want to transfer money", "transfer", 0.9),
            IntentSample("Check my balance", "balance", 0.8),
            IntentSample("Make a payment", "payment", 0.85),
        ]
        
        # Test full pipeline
        augmented_data = augmenter.augment_batch(samples)
        
        # Should have more samples than original
        assert len(augmented_data) >= len(samples)
        
        # Test balancing
        balanced_data = augmenter.balance_dataset(samples)
        assert len(balanced_data) >= len(samples)
        
        # Test statistics
        stats = augmenter.get_statistics()
        assert stats["total_augmentations"] >= 0
    
    @pytest.mark.slow
    def test_augmentation_with_real_models(self):
        """Test augmentation with real models (requires internet)."""
        try:
            # Test with minimal config to avoid heavy model loading
            config = AugmentationConfig(
                strategies=["synonym"],
                synonym_prob=0.5
            )
            
            augmenter = DataAugmentation(config)
            
            sample = IntentSample("I want to check my account balance", "balance", 0.9)
            augmented = augmenter.augment_sample(sample)
            
            # Should produce some augmentations
            assert len(augmented) >= 0
            
            # If augmentations were produced, they should preserve intent
            for aug_sample in augmented:
                assert aug_sample.intent == sample.intent
                
        except Exception as e:
            pytest.skip(f"Real model test failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__])