"""
Tests for the inference pipeline module.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
import time
from datetime import datetime

from inference.pipeline import (
    AdaptiveInferencePipeline, PipelineConfig, PredictionRequest,
    PredictionResponse, PipelineStatistics
)
from data.dataset import IntentSample


class TestPipelineConfig:
    """Test PipelineConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid pipeline configuration."""
        config = PipelineConfig(
            confidence_threshold=0.8,
            teacher_escalation_threshold=0.6,
            max_batch_size=32,
            cache_ttl=300
        )
        
        assert config.confidence_threshold == 0.8
        assert config.teacher_escalation_threshold == 0.6
        assert config.max_batch_size == 32
        assert config.cache_ttl == 300
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = PipelineConfig()
        
        assert config.confidence_threshold == 0.8
        assert config.teacher_escalation_threshold == 0.5
        assert config.max_batch_size == 16
        assert config.cache_ttl == 3600
        assert config.enable_caching is True
        assert config.enable_async_processing is True
        assert config.max_concurrent_requests == 10
        assert config.request_timeout == 30.0
        assert config.enable_feedback_learning is True
        assert config.feedback_buffer_size == 1000
        assert config.health_check_interval == 60


class TestPredictionRequest:
    """Test PredictionRequest dataclass."""
    
    def test_request_creation(self):
        """Test creating a prediction request."""
        request = PredictionRequest(
            text="Transfer money",
            request_id="req_123",
            user_id="user_456",
            context={"session": "abc"}
        )
        
        assert request.text == "Transfer money"
        assert request.request_id == "req_123"
        assert request.user_id == "user_456"
        assert request.context == {"session": "abc"}
    
    def test_request_defaults(self):
        """Test default request values."""
        request = PredictionRequest(text="Test text")
        
        assert request.text == "Test text"
        assert request.request_id is not None
        assert request.user_id is None
        assert request.context == {}
        assert isinstance(request.timestamp, datetime)


class TestPredictionResponse:
    """Test PredictionResponse dataclass."""
    
    def test_response_creation(self):
        """Test creating a prediction response."""
        response = PredictionResponse(
            prediction="transfer",
            confidence=0.85,
            request_id="req_123",
            escalated_to_teacher=False,
            processing_time=0.1
        )
        
        assert response.prediction == "transfer"
        assert response.confidence == 0.85
        assert response.request_id == "req_123"
        assert response.escalated_to_teacher is False
        assert response.processing_time == 0.1
    
    def test_response_defaults(self):
        """Test default response values."""
        response = PredictionResponse(
            prediction="test",
            confidence=0.8,
            request_id="req_123"
        )
        
        assert response.prediction == "test"
        assert response.confidence == 0.8
        assert response.request_id == "req_123"
        assert response.escalated_to_teacher is False
        assert response.processing_time == 0.0
        assert response.cached is False
        assert response.metadata == {}
        assert isinstance(response.timestamp, datetime)


class TestPipelineStatistics:
    """Test PipelineStatistics dataclass."""
    
    def test_statistics_creation(self):
        """Test creating pipeline statistics."""
        stats = PipelineStatistics(
            total_requests=100,
            successful_requests=95,
            failed_requests=5,
            teacher_escalations=20
        )
        
        assert stats.total_requests == 100
        assert stats.successful_requests == 95
        assert stats.failed_requests == 5
        assert stats.teacher_escalations == 20
    
    def test_statistics_defaults(self):
        """Test default statistics values."""
        stats = PipelineStatistics()
        
        assert stats.total_requests == 0
        assert stats.successful_requests == 0
        assert stats.failed_requests == 0
        assert stats.teacher_escalations == 0
        assert stats.cache_hits == 0
        assert stats.cache_misses == 0
        assert stats.avg_processing_time == 0.0
        assert stats.avg_confidence == 0.0
        assert stats.feedback_samples == 0


class TestAdaptiveInferencePipeline:
    """Test AdaptiveInferencePipeline class."""
    
    @pytest.fixture
    def pipeline_config(self):
        """Create test pipeline configuration."""
        return PipelineConfig(
            confidence_threshold=0.8,
            teacher_escalation_threshold=0.6,
            max_batch_size=8,
            cache_ttl=60,
            max_concurrent_requests=5,
            request_timeout=10.0
        )
    
    @pytest.fixture
    def mock_student_model(self):
        """Create mock student model."""
        model = Mock()
        model.predict = Mock(return_value=("intent", 0.85))
        model.predict_batch = Mock(return_value=(["intent1", "intent2"], [0.8, 0.9]))
        return model
    
    @pytest.fixture
    def mock_teacher_model(self):
        """Create mock teacher model."""
        model = Mock()
        model.predict = Mock(return_value="teacher_intent")
        model.predict_batch = Mock(return_value=["teacher_intent1", "teacher_intent2"])
        model.predict_async = AsyncMock(return_value="async_teacher_intent")
        return model
    
    @pytest.fixture
    def mock_confidence_estimator(self):
        """Create mock confidence estimator."""
        estimator = Mock()
        estimator.estimate_confidence = Mock(return_value=0.85)
        estimator.estimate_batch_confidence = Mock(return_value=[0.8, 0.9])
        return estimator
    
    @pytest.fixture
    def mock_gating_mechanism(self):
        """Create mock confidence gating mechanism."""
        gating = Mock()
        gating.should_escalate = Mock(return_value=False)
        gating.should_escalate_batch = Mock(return_value=[False, True])
        gating.get_statistics = Mock(return_value={"escalation_rate": 0.2})
        return gating
    
    @pytest.fixture
    def mock_buffer(self):
        """Create mock experience buffer."""
        buffer = Mock()
        buffer.add_sample = Mock()
        buffer.get_statistics = Mock(return_value={"size": 100})
        return buffer
    
    @pytest.fixture
    def mock_metrics_collector(self):
        """Create mock metrics collector."""
        collector = Mock()
        collector.record_prediction = Mock()
        collector.get_statistics = Mock(return_value={"accuracy": 0.85})
        return collector
    
    def test_pipeline_initialization(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test pipeline initialization."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        assert pipeline.config == pipeline_config
        assert pipeline.student_model == mock_student_model
        assert pipeline.teacher_model == mock_teacher_model
        assert pipeline.confidence_estimator == mock_confidence_estimator
        assert pipeline.gating_mechanism == mock_gating_mechanism
        assert pipeline.buffer == mock_buffer
        assert pipeline.metrics_collector == mock_metrics_collector
        
        # Check that cache and statistics were initialized
        assert pipeline.cache == {}
        assert isinstance(pipeline.statistics, PipelineStatistics)
    
    def test_predict_single_request(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test single prediction request."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        request = PredictionRequest(text="Transfer money", request_id="req_123")
        
        # Make prediction
        response = pipeline.predict(request)
        
        # Check response
        assert isinstance(response, PredictionResponse)
        assert response.request_id == "req_123"
        assert response.prediction is not None
        assert response.confidence > 0
        
        # Check that student model was called
        mock_student_model.predict.assert_called_once_with("Transfer money")
        
        # Check that confidence was estimated
        mock_confidence_estimator.estimate_confidence.assert_called()
        
        # Check that gating was checked
        mock_gating_mechanism.should_escalate.assert_called()
        
        # Check statistics were updated
        assert pipeline.statistics.total_requests > 0
    
    def test_predict_with_teacher_escalation(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test prediction with teacher escalation."""
        # Configure gating to escalate
        mock_gating_mechanism.should_escalate.return_value = True
        
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        request = PredictionRequest(text="Unclear request", request_id="req_456")
        
        # Make prediction
        response = pipeline.predict(request)
        
        # Should have escalated to teacher
        assert response.escalated_to_teacher is True
        mock_teacher_model.predict.assert_called_once_with("Unclear request")
        
        # Check statistics
        assert pipeline.statistics.teacher_escalations > 0
    
    def test_predict_batch(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test batch prediction."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        requests = [
            PredictionRequest(text="Transfer money", request_id="req_1"),
            PredictionRequest(text="Check balance", request_id="req_2")
        ]
        
        # Make batch prediction
        responses = pipeline.predict_batch(requests)
        
        # Check responses
        assert len(responses) == 2
        assert all(isinstance(r, PredictionResponse) for r in responses)
        assert responses[0].request_id == "req_1"
        assert responses[1].request_id == "req_2"
        
        # Check that batch methods were called
        mock_student_model.predict_batch.assert_called()
        mock_confidence_estimator.estimate_batch_confidence.assert_called()
        mock_gating_mechanism.should_escalate_batch.assert_called()
    
    @pytest.mark.asyncio
    async def test_predict_async(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test asynchronous prediction."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        request = PredictionRequest(text="Transfer money", request_id="req_async")
        
        # Make async prediction
        response = await pipeline.predict_async(request)
        
        # Check response
        assert isinstance(response, PredictionResponse)
        assert response.request_id == "req_async"
    
    def test_caching_functionality(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test response caching."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        request1 = PredictionRequest(text="Transfer money", request_id="req_1")
        request2 = PredictionRequest(text="Transfer money", request_id="req_2")
        
        # First prediction (cache miss)
        response1 = pipeline.predict(request1)
        assert response1.cached is False
        assert pipeline.statistics.cache_misses > 0
        
        # Second prediction with same text (cache hit)
        response2 = pipeline.predict(request2)
        assert response2.cached is True
        assert pipeline.statistics.cache_hits > 0
        
        # Predictions should be the same
        assert response1.prediction == response2.prediction
        assert response1.confidence == response2.confidence
    
    def test_cache_expiration(
        self, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test cache expiration."""
        config = PipelineConfig(cache_ttl=1)  # 1 second TTL
        
        pipeline = AdaptiveInferencePipeline(
            config=config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        request = PredictionRequest(text="Transfer money", request_id="req_1")
        
        # First prediction
        response1 = pipeline.predict(request)
        assert response1.cached is False
        
        # Immediate second prediction (should be cached)
        response2 = pipeline.predict(request)
        assert response2.cached is True
        
        # Wait for cache to expire
        time.sleep(1.1)
        
        # Third prediction (cache should be expired)
        response3 = pipeline.predict(request)
        assert response3.cached is False
    
    def test_feedback_learning(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test feedback learning functionality."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        # Provide feedback
        pipeline.provide_feedback(
            request_id="req_123",
            correct_intent="transfer",
            user_feedback="correct"
        )
        
        # Check that buffer was updated
        mock_buffer.add_sample.assert_called()
        
        # Check statistics
        assert pipeline.statistics.feedback_samples > 0
    
    def test_health_check(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test health check functionality."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        # Perform health check
        health_status = pipeline.health_check()
        
        assert "status" in health_status
        assert "components" in health_status
        assert "statistics" in health_status
        assert "timestamp" in health_status
    
    def test_get_statistics(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test getting pipeline statistics."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        # Make some predictions to generate statistics
        request = PredictionRequest(text="Test", request_id="req_test")
        pipeline.predict(request)
        
        # Get statistics
        stats = pipeline.get_statistics()
        
        assert "pipeline_stats" in stats
        assert "gating_stats" in stats
        assert "buffer_stats" in stats
        assert "metrics_stats" in stats
        
        # Check that component statistics were called
        mock_gating_mechanism.get_statistics.assert_called()
        mock_buffer.get_statistics.assert_called()
        mock_metrics_collector.get_statistics.assert_called()
    
    def test_reset_statistics(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test resetting pipeline statistics."""
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        # Make prediction to generate statistics
        request = PredictionRequest(text="Test", request_id="req_test")
        pipeline.predict(request)
        
        assert pipeline.statistics.total_requests > 0
        
        # Reset statistics
        pipeline.reset_statistics()
        
        assert pipeline.statistics.total_requests == 0
        assert pipeline.statistics.successful_requests == 0
    
    def test_error_handling(
        self, pipeline_config, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test error handling in pipeline."""
        # Configure student model to raise exception
        mock_student_model.predict.side_effect = Exception("Model error")
        
        pipeline = AdaptiveInferencePipeline(
            config=pipeline_config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        request = PredictionRequest(text="Test", request_id="req_error")
        
        # Should handle error gracefully
        with pytest.raises(Exception):
            pipeline.predict(request)
        
        # Failed requests should be tracked
        assert pipeline.statistics.failed_requests > 0
    
    def test_concurrent_request_limiting(
        self, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test concurrent request limiting."""
        config = PipelineConfig(max_concurrent_requests=2)
        
        pipeline = AdaptiveInferencePipeline(
            config=config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        # Check that semaphore was created with correct limit
        assert pipeline._request_semaphore._value == 2
    
    def test_batch_size_limiting(
        self, mock_student_model, mock_teacher_model,
        mock_confidence_estimator, mock_gating_mechanism, mock_buffer,
        mock_metrics_collector
    ):
        """Test batch size limiting."""
        config = PipelineConfig(max_batch_size=2)
        
        pipeline = AdaptiveInferencePipeline(
            config=config,
            student_model=mock_student_model,
            teacher_model=mock_teacher_model,
            confidence_estimator=mock_confidence_estimator,
            gating_mechanism=mock_gating_mechanism,
            buffer=mock_buffer,
            metrics_collector=mock_metrics_collector
        )
        
        # Create batch larger than limit
        requests = [
            PredictionRequest(text=f"Text {i}", request_id=f"req_{i}")
            for i in range(5)
        ]
        
        # Should process in smaller batches
        responses = pipeline.predict_batch(requests)
        
        assert len(responses) == 5
        # Should have made multiple batch calls due to size limit
        assert mock_student_model.predict_batch.call_count >= 2


@pytest.mark.integration
class TestPipelineIntegration:
    """Integration tests for pipeline functionality."""
    
    def test_full_pipeline_workflow(self):
        """Test complete pipeline workflow."""
        config = PipelineConfig(
            confidence_threshold=0.8,
            teacher_escalation_threshold=0.6,
            max_batch_size=4,
            cache_ttl=60
        )
        
        # Create mock components
        student_model = Mock()
        student_model.predict = Mock(return_value=("intent", 0.85))
        student_model.predict_batch = Mock(return_value=(["intent1", "intent2"], [0.8, 0.9]))
        
        teacher_model = Mock()
        teacher_model.predict = Mock(return_value="teacher_intent")
        teacher_model.predict_batch = Mock(return_value=["teacher_intent1", "teacher_intent2"])
        
        confidence_estimator = Mock()
        confidence_estimator.estimate_confidence = Mock(return_value=0.85)
        confidence_estimator.estimate_batch_confidence = Mock(return_value=[0.8, 0.9])
        
        gating_mechanism = Mock()
        gating_mechanism.should_escalate = Mock(return_value=False)
        gating_mechanism.should_escalate_batch = Mock(return_value=[False, True])
        gating_mechanism.get_statistics = Mock(return_value={"escalation_rate": 0.2})
        
        buffer = Mock()
        buffer.add_sample = Mock()
        buffer.get_statistics = Mock(return_value={"size": 100})
        
        metrics_collector = Mock()
        metrics_collector.record_prediction = Mock()
        metrics_collector.get_statistics = Mock(return_value={"accuracy": 0.85})
        
        # Create pipeline
        pipeline = AdaptiveInferencePipeline(
            config=config,
            student_model=student_model,
            teacher_model=teacher_model,
            confidence_estimator=confidence_estimator,
            gating_mechanism=gating_mechanism,
            buffer=buffer,
            metrics_collector=metrics_collector
        )
        
        # Test single prediction
        request = PredictionRequest(text="Transfer money", request_id="req_1")
        response = pipeline.predict(request)
        
        assert isinstance(response, PredictionResponse)
        assert response.request_id == "req_1"
        
        # Test batch prediction
        batch_requests = [
            PredictionRequest(text="Check balance", request_id="req_2"),
            PredictionRequest(text="Make payment", request_id="req_3")
        ]
        batch_responses = pipeline.predict_batch(batch_requests)
        
        assert len(batch_responses) == 2
        
        # Test feedback
        pipeline.provide_feedback("req_1", "transfer", "correct")
        
        # Test statistics
        stats = pipeline.get_statistics()
        assert "pipeline_stats" in stats
        
        # Test health check
        health = pipeline.health_check()
        assert health["status"] in ["healthy", "degraded", "unhealthy"]
    
    @pytest.mark.asyncio
    async def test_async_pipeline_workflow(self):
        """Test asynchronous pipeline workflow."""
        config = PipelineConfig(enable_async_processing=True)
        
        # Create async mock components
        student_model = Mock()
        student_model.predict = Mock(return_value=("intent", 0.85))
        
        teacher_model = Mock()
        teacher_model.predict_async = AsyncMock(return_value="async_teacher_intent")
        
        confidence_estimator = Mock()
        confidence_estimator.estimate_confidence = Mock(return_value=0.85)
        
        gating_mechanism = Mock()
        gating_mechanism.should_escalate = Mock(return_value=True)  # Force escalation
        gating_mechanism.get_statistics = Mock(return_value={})
        
        buffer = Mock()
        buffer.add_sample = Mock()
        buffer.get_statistics = Mock(return_value={})
        
        metrics_collector = Mock()
        metrics_collector.record_prediction = Mock()
        metrics_collector.get_statistics = Mock(return_value={})
        
        pipeline = AdaptiveInferencePipeline(
            config=config,
            student_model=student_model,
            teacher_model=teacher_model,
            confidence_estimator=confidence_estimator,
            gating_mechanism=gating_mechanism,
            buffer=buffer,
            metrics_collector=metrics_collector
        )
        
        # Test async prediction with teacher escalation
        request = PredictionRequest(text="Unclear request", request_id="req_async")
        response = await pipeline.predict_async(request)
        
        assert isinstance(response, PredictionResponse)
        assert response.escalated_to_teacher is True
        teacher_model.predict_async.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__])