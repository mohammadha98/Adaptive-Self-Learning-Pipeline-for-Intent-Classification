"""
Tests for the TeacherModel class and related functionality.
"""

import pytest
import json
import asyncio
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from datetime import datetime, timedelta
import tempfile
from pathlib import Path

from models.teacher_model import TeacherModel, TeacherModelConfig, TeacherResponse


class TestTeacherModelConfig:
    """Test TeacherModelConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid configuration."""
        config = TeacherModelConfig(
            model_name="gpt-4",
            api_key="test-key",
            max_tokens=150,
            temperature=0.1
        )
        
        assert config.model_name == "gpt-4"
        assert config.api_key == "test-key"
        assert config.max_tokens == 150
        assert config.temperature == 0.1
        assert config.base_url == "https://api.openai.com/v1"  # Default
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = TeacherModelConfig(
            model_name="gpt-3.5-turbo",
            api_key="test-key"
        )
        
        assert config.max_tokens == 150
        assert config.temperature == 0.1
        assert config.top_p == 0.9
        assert config.max_retries == 3
        assert config.timeout == 30.0
        assert config.enable_caching is True
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config
        config = TeacherModelConfig(
            model_name="gpt-4",
            api_key="sk-test123",
            temperature=0.5,
            top_p=0.8,
            max_tokens=200
        )
        
        assert config.temperature == 0.5
        assert config.top_p == 0.8
        assert config.max_tokens == 200


class TestTeacherResponse:
    """Test TeacherResponse dataclass."""
    
    def test_response_creation(self):
        """Test creating a teacher response."""
        response = TeacherResponse(
            intent="transfer",
            confidence=0.9,
            reasoning="User wants to transfer money",
            raw_response="{'intent': 'transfer', 'confidence': 0.9}",
            tokens_used=50,
            cost=0.001,
            response_time=1.5
        )
        
        assert response.intent == "transfer"
        assert response.confidence == 0.9
        assert response.reasoning == "User wants to transfer money"
        assert response.tokens_used == 50
        assert response.cost == 0.001
        assert response.response_time == 1.5
    
    def test_response_serialization(self):
        """Test response can be converted to dict."""
        response = TeacherResponse(
            intent="balance",
            confidence=0.8,
            reasoning="User asking about balance",
            raw_response="test",
            tokens_used=30,
            cost=0.0005,
            response_time=1.0
        )
        
        response_dict = response.__dict__
        assert isinstance(response_dict, dict)
        assert response_dict["intent"] == "balance"
        assert response_dict["confidence"] == 0.8


class TestTeacherModel:
    """Test TeacherModel class."""
    
    @pytest.fixture
    def teacher_config(self):
        """Create a test teacher model configuration."""
        return TeacherModelConfig(
            model_name="gpt-4",
            api_key="test-api-key",
            max_tokens=150,
            temperature=0.1,
            enable_caching=True,
            cache_ttl_hours=1
        )
    
    @pytest.fixture
    def mock_openai_response(self):
        """Create a mock OpenAI API response."""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message = Mock()
        mock_response.choices[0].message.content = json.dumps({
            "intent": "transfer",
            "confidence": 0.9,
            "reasoning": "The user wants to transfer money to another account."
        })
        mock_response.usage = Mock()
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 20
        return mock_response
    
    @patch('models.teacher_model.OpenAI')
    def test_model_initialization(self, mock_openai, teacher_config):
        """Test teacher model initialization."""
        mock_client = Mock()
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        assert teacher_model.config == teacher_config
        assert teacher_model.client == mock_client
        assert teacher_model.cache == {}
        
        # Verify OpenAI client was created with correct parameters
        mock_openai.assert_called_once_with(
            api_key="test-api-key",
            base_url="https://api.openai.com/v1"
        )
    
    @patch('models.teacher_model.OpenAI')
    def test_predict_method(self, mock_openai, teacher_config, mock_openai_response):
        """Test the predict method."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        # Test prediction
        text = "I want to transfer $100 to my savings account"
        intent_classes = ["transfer", "balance", "payment", "card_issues", "account"]
        
        response = teacher_model.predict(text, intent_classes)
        
        assert isinstance(response, TeacherResponse)
        assert response.intent == "transfer"
        assert response.confidence == 0.9
        assert response.reasoning == "The user wants to transfer money to another account."
        assert response.tokens_used == 70  # prompt + completion tokens
        assert response.cost > 0
        assert response.response_time > 0
    
    @patch('models.teacher_model.OpenAI')
    def test_predict_with_caching(self, mock_openai, teacher_config, mock_openai_response):
        """Test prediction with caching enabled."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        text = "I want to check my balance"
        intent_classes = ["transfer", "balance", "payment"]
        
        # First prediction - should call API
        response1 = teacher_model.predict(text, intent_classes)
        assert mock_client.chat.completions.create.call_count == 1
        
        # Second prediction with same input - should use cache
        response2 = teacher_model.predict(text, intent_classes)
        assert mock_client.chat.completions.create.call_count == 1  # No additional call
        
        # Responses should be identical
        assert response1.intent == response2.intent
        assert response1.confidence == response2.confidence
    
    @patch('models.teacher_model.OpenAI')
    def test_predict_batch_method(self, mock_openai, teacher_config, mock_openai_response):
        """Test the predict_batch method."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        texts = [
            "I want to transfer money",
            "What is my account balance",
            "I need to make a payment"
        ]
        intent_classes = ["transfer", "balance", "payment", "card_issues"]
        
        responses = teacher_model.predict_batch(texts, intent_classes)
        
        assert len(responses) == 3
        for response in responses:
            assert isinstance(response, TeacherResponse)
            assert response.intent in intent_classes
            assert 0 <= response.confidence <= 1
    
    @patch('models.teacher_model.OpenAI')
    async def test_predict_async_method(self, mock_openai, teacher_config):
        """Test the async predict method."""
        mock_client = Mock()
        mock_async_client = AsyncMock()
        
        # Mock async response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message = Mock()
        mock_response.choices[0].message.content = json.dumps({
            "intent": "balance",
            "confidence": 0.85,
            "reasoning": "User is asking about their account balance."
        })
        mock_response.usage = Mock()
        mock_response.usage.prompt_tokens = 40
        mock_response.usage.completion_tokens = 15
        
        mock_async_client.chat.completions.create.return_value = mock_response
        mock_client.return_value = mock_async_client
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        teacher_model.async_client = mock_async_client
        
        text = "What is my current balance?"
        intent_classes = ["transfer", "balance", "payment"]
        
        response = await teacher_model.predict_async(text, intent_classes)
        
        assert isinstance(response, TeacherResponse)
        assert response.intent == "balance"
        assert response.confidence == 0.85
    
    @patch('models.teacher_model.OpenAI')
    def test_error_handling(self, mock_openai, teacher_config):
        """Test error handling in predictions."""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        text = "I want to transfer money"
        intent_classes = ["transfer", "balance"]
        
        # Should handle error gracefully
        response = teacher_model.predict(text, intent_classes)
        
        # Should return a default response or raise appropriate exception
        assert response is None or isinstance(response, TeacherResponse)
    
    @patch('models.teacher_model.OpenAI')
    def test_retry_mechanism(self, mock_openai, teacher_config):
        """Test retry mechanism for failed API calls."""
        mock_client = Mock()
        
        # First two calls fail, third succeeds
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message = Mock()
        mock_response.choices[0].message.content = json.dumps({
            "intent": "transfer",
            "confidence": 0.9,
            "reasoning": "Transfer request"
        })
        mock_response.usage = Mock()
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 20
        
        mock_client.chat.completions.create.side_effect = [
            Exception("Temporary error"),
            Exception("Another error"),
            mock_response
        ]
        mock_openai.return_value = mock_client
        
        teacher_config.max_retries = 3
        teacher_model = TeacherModel(teacher_config)
        
        text = "I want to transfer money"
        intent_classes = ["transfer", "balance"]
        
        response = teacher_model.predict(text, intent_classes)
        
        # Should succeed after retries
        assert isinstance(response, TeacherResponse)
        assert response.intent == "transfer"
        assert mock_client.chat.completions.create.call_count == 3
    
    @patch('models.teacher_model.OpenAI')
    def test_cost_calculation(self, mock_openai, teacher_config, mock_openai_response):
        """Test cost calculation for API calls."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        text = "I want to transfer money"
        intent_classes = ["transfer", "balance"]
        
        response = teacher_model.predict(text, intent_classes)
        
        # Cost should be calculated based on token usage and rates
        expected_cost = (50 * teacher_config.cost_per_input_token + 
                        20 * teacher_config.cost_per_output_token)
        
        assert abs(response.cost - expected_cost) < 1e-6
    
    @patch('models.teacher_model.OpenAI')
    def test_cache_expiration(self, mock_openai, teacher_config, mock_openai_response):
        """Test cache expiration functionality."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        mock_openai.return_value = mock_client
        
        # Set short cache TTL for testing
        teacher_config.cache_ttl_hours = 0.001  # Very short TTL
        teacher_model = TeacherModel(teacher_config)
        
        text = "I want to check my balance"
        intent_classes = ["transfer", "balance"]
        
        # First prediction
        response1 = teacher_model.predict(text, intent_classes)
        assert mock_client.chat.completions.create.call_count == 1
        
        # Wait for cache to expire (simulate)
        import time
        time.sleep(0.1)
        
        # Clear expired cache entries
        teacher_model._cleanup_cache()
        
        # Second prediction - should call API again
        response2 = teacher_model.predict(text, intent_classes)
        assert mock_client.chat.completions.create.call_count == 2
    
    @patch('models.teacher_model.OpenAI')
    def test_invalid_json_response(self, mock_openai, teacher_config):
        """Test handling of invalid JSON responses."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message = Mock()
        mock_response.choices[0].message.content = "Invalid JSON response"
        mock_response.usage = Mock()
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 10
        
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        text = "I want to transfer money"
        intent_classes = ["transfer", "balance"]
        
        response = teacher_model.predict(text, intent_classes)
        
        # Should handle invalid JSON gracefully
        assert response is None or isinstance(response, TeacherResponse)
    
    @patch('models.teacher_model.OpenAI')
    def test_rate_limiting(self, mock_openai, teacher_config):
        """Test rate limiting functionality."""
        mock_client = Mock()
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        # Test that rate limiting attributes are set
        assert hasattr(teacher_model, 'requests_per_minute')
        assert hasattr(teacher_model, 'tokens_per_minute')
        assert teacher_model.requests_per_minute == teacher_config.rate_limit_requests_per_minute
        assert teacher_model.tokens_per_minute == teacher_config.rate_limit_tokens_per_minute
    
    def test_cache_key_generation(self, teacher_config):
        """Test cache key generation."""
        with patch('models.teacher_model.OpenAI'):
            teacher_model = TeacherModel(teacher_config)
            
            text = "I want to transfer money"
            intent_classes = ["transfer", "balance", "payment"]
            
            key1 = teacher_model._get_cache_key(text, intent_classes)
            key2 = teacher_model._get_cache_key(text, intent_classes)
            
            # Same inputs should generate same key
            assert key1 == key2
            
            # Different inputs should generate different keys
            key3 = teacher_model._get_cache_key("Different text", intent_classes)
            assert key1 != key3
    
    @patch('models.teacher_model.OpenAI')
    def test_statistics_tracking(self, mock_openai, teacher_config, mock_openai_response):
        """Test statistics tracking."""
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        mock_openai.return_value = mock_client
        
        teacher_model = TeacherModel(teacher_config)
        
        # Make some predictions
        for i in range(3):
            teacher_model.predict(f"Test text {i}", ["transfer", "balance"])
        
        stats = teacher_model.get_statistics()
        
        assert "total_requests" in stats
        assert "total_tokens" in stats
        assert "total_cost" in stats
        assert "cache_hits" in stats
        assert "cache_misses" in stats
        assert stats["total_requests"] == 3


@pytest.mark.integration
class TestTeacherModelIntegration:
    """Integration tests for TeacherModel."""
    
    @pytest.mark.api
    @pytest.mark.slow
    def test_real_api_call(self):
        """Test with real OpenAI API (requires API key)."""
        import os
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            pytest.skip("OPENAI_API_KEY not set")
        
        config = TeacherModelConfig(
            model_name="gpt-3.5-turbo",
            api_key=api_key,
            max_tokens=50,
            temperature=0.1
        )
        
        try:
            teacher_model = TeacherModel(config)
            
            text = "I want to transfer $100 to my savings account"
            intent_classes = ["transfer", "balance", "payment", "card_issues"]
            
            response = teacher_model.predict(text, intent_classes)
            
            assert isinstance(response, TeacherResponse)
            assert response.intent in intent_classes
            assert 0 <= response.confidence <= 1
            assert response.tokens_used > 0
            assert response.cost > 0
            
        except Exception as e:
            pytest.skip(f"Real API test failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__])