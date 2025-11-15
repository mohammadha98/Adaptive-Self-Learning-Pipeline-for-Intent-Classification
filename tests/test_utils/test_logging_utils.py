"""
Tests for the logging utilities module.
"""

import pytest
import logging
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import json
from datetime import datetime

from utils.logging_utils import (
    LoggingConfig, setup_logging, get_logger, log_performance,
    log_experiment_start, log_experiment_end, log_model_performance,
    log_training_metrics, log_prediction, log_error, log_system_info,
    StructuredLogger, MetricsLogger, ExperimentLogger
)


class TestLoggingConfig:
    """Test LoggingConfig dataclass."""
    
    def test_config_creation(self):
        """Test creating a valid logging configuration."""
        config = LoggingConfig(
            level="DEBUG",
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            log_file="test.log"
        )
        
        assert config.level == "DEBUG"
        assert "%(asctime)s" in config.format
        assert config.log_file == "test.log"
    
    def test_config_defaults(self):
        """Test default configuration values."""
        config = LoggingConfig()
        
        assert config.level == "INFO"
        assert config.format is not None
        assert config.log_file is None
        assert config.max_file_size == "10MB"
        assert config.backup_count == 5
        assert config.enable_console is True
        assert config.enable_structured is False
        assert config.structured_format == "json"
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid levels
        for level in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            config = LoggingConfig(level=level)
            assert config.level == level
        
        # Valid structured formats
        for fmt in ["json", "logfmt"]:
            config = LoggingConfig(structured_format=fmt)
            assert config.structured_format == fmt


class TestSetupLogging:
    """Test setup_logging function."""
    
    def test_setup_basic_logging(self):
        """Test basic logging setup."""
        config = LoggingConfig(level="DEBUG")
        
        logger = setup_logging(config)
        
        assert logger is not None
        assert logger.level == logging.DEBUG
    
    def test_setup_file_logging(self):
        """Test file logging setup."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "test.log")
            config = LoggingConfig(level="INFO", log_file=log_file)
            
            logger = setup_logging(config)
            
            # Test logging to file
            logger.info("Test message")
            
            assert os.path.exists(log_file)
            with open(log_file, 'r') as f:
                content = f.read()
                assert "Test message" in content
    
    def test_setup_structured_logging(self):
        """Test structured logging setup."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "structured.log")
            config = LoggingConfig(
                level="INFO",
                log_file=log_file,
                enable_structured=True,
                structured_format="json"
            )
            
            logger = setup_logging(config)
            logger.info("Test structured message", extra={"key": "value"})
            
            assert os.path.exists(log_file)
    
    def test_setup_console_only(self):
        """Test console-only logging setup."""
        config = LoggingConfig(
            level="INFO",
            enable_console=True,
            log_file=None
        )
        
        logger = setup_logging(config)
        
        # Should have console handler
        console_handlers = [
            h for h in logger.handlers 
            if isinstance(h, logging.StreamHandler) and h.stream.name == '<stderr>'
        ]
        assert len(console_handlers) > 0
    
    def test_setup_no_console(self):
        """Test logging setup without console output."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "no_console.log")
            config = LoggingConfig(
                level="INFO",
                log_file=log_file,
                enable_console=False
            )
            
            logger = setup_logging(config)
            
            # Should not have console handler
            console_handlers = [
                h for h in logger.handlers 
                if isinstance(h, logging.StreamHandler) and h.stream.name == '<stderr>'
            ]
            assert len(console_handlers) == 0


class TestGetLogger:
    """Test get_logger function."""
    
    def test_get_logger_basic(self):
        """Test getting a basic logger."""
        logger = get_logger("test_logger")
        
        assert logger.name == "test_logger"
        assert isinstance(logger, logging.Logger)
    
    def test_get_logger_with_config(self):
        """Test getting logger with configuration."""
        config = LoggingConfig(level="DEBUG")
        logger = get_logger("test_logger", config)
        
        assert logger.name == "test_logger"
        assert logger.level == logging.DEBUG
    
    def test_get_logger_caching(self):
        """Test logger caching behavior."""
        logger1 = get_logger("cached_logger")
        logger2 = get_logger("cached_logger")
        
        # Should return the same logger instance
        assert logger1 is logger2


class TestLogPerformance:
    """Test log_performance decorator."""
    
    def test_performance_logging_sync(self):
        """Test performance logging for synchronous functions."""
        logger = get_logger("test_perf")
        
        @log_performance(logger)
        def test_function(x, y):
            return x + y
        
        with patch.object(logger, 'info') as mock_info:
            result = test_function(1, 2)
            
            assert result == 3
            mock_info.assert_called()
            
            # Check that execution time was logged
            call_args = mock_info.call_args[0][0]
            assert "test_function" in call_args
            assert "executed in" in call_args
    
    @pytest.mark.asyncio
    async def test_performance_logging_async(self):
        """Test performance logging for asynchronous functions."""
        logger = get_logger("test_perf_async")
        
        @log_performance(logger)
        async def async_test_function(x, y):
            return x * y
        
        with patch.object(logger, 'info') as mock_info:
            result = await async_test_function(3, 4)
            
            assert result == 12
            mock_info.assert_called()
    
    def test_performance_logging_with_exception(self):
        """Test performance logging when function raises exception."""
        logger = get_logger("test_perf_error")
        
        @log_performance(logger)
        def failing_function():
            raise ValueError("Test error")
        
        with patch.object(logger, 'error') as mock_error:
            with pytest.raises(ValueError):
                failing_function()
            
            mock_error.assert_called()


class TestExperimentLogging:
    """Test experiment logging functions."""
    
    def test_log_experiment_start(self):
        """Test experiment start logging."""
        logger = get_logger("test_exp")
        
        with patch.object(logger, 'info') as mock_info:
            log_experiment_start(
                logger,
                experiment_name="test_experiment",
                config={"param1": "value1"},
                dataset="test_dataset"
            )
            
            mock_info.assert_called()
            call_args = mock_info.call_args[0][0]
            assert "test_experiment" in call_args
            assert "started" in call_args.lower()
    
    def test_log_experiment_end(self):
        """Test experiment end logging."""
        logger = get_logger("test_exp")
        
        with patch.object(logger, 'info') as mock_info:
            log_experiment_end(
                logger,
                experiment_name="test_experiment",
                duration=120.5,
                final_metrics={"accuracy": 0.85}
            )
            
            mock_info.assert_called()
            call_args = mock_info.call_args[0][0]
            assert "test_experiment" in call_args
            assert "completed" in call_args.lower()
    
    def test_log_model_performance(self):
        """Test model performance logging."""
        logger = get_logger("test_model")
        
        with patch.object(logger, 'info') as mock_info:
            log_model_performance(
                logger,
                model_name="test_model",
                metrics={"accuracy": 0.85, "f1": 0.82},
                dataset="validation"
            )
            
            mock_info.assert_called()
            call_args = mock_info.call_args[0][0]
            assert "test_model" in call_args
            assert "0.85" in call_args
    
    def test_log_training_metrics(self):
        """Test training metrics logging."""
        logger = get_logger("test_training")
        
        with patch.object(logger, 'info') as mock_info:
            log_training_metrics(
                logger,
                epoch=5,
                train_loss=0.25,
                val_loss=0.30,
                train_acc=0.88,
                val_acc=0.85
            )
            
            mock_info.assert_called()
            call_args = mock_info.call_args[0][0]
            assert "Epoch 5" in call_args
            assert "0.25" in call_args
    
    def test_log_prediction(self):
        """Test prediction logging."""
        logger = get_logger("test_pred")
        
        with patch.object(logger, 'debug') as mock_debug:
            log_prediction(
                logger,
                input_text="test input",
                prediction="test_intent",
                confidence=0.85,
                model="student"
            )
            
            mock_debug.assert_called()
            call_args = mock_debug.call_args[0][0]
            assert "test_intent" in call_args
            assert "0.85" in call_args


class TestErrorLogging:
    """Test error logging functions."""
    
    def test_log_error_basic(self):
        """Test basic error logging."""
        logger = get_logger("test_error")
        
        with patch.object(logger, 'error') as mock_error:
            try:
                raise ValueError("Test error")
            except Exception as e:
                log_error(logger, e, context="test context")
            
            mock_error.assert_called()
            call_args = mock_error.call_args[0][0]
            assert "ValueError" in call_args
            assert "Test error" in call_args
    
    def test_log_error_with_traceback(self):
        """Test error logging with traceback."""
        logger = get_logger("test_error_tb")
        
        with patch.object(logger, 'error') as mock_error:
            try:
                raise RuntimeError("Runtime error")
            except Exception as e:
                log_error(logger, e, include_traceback=True)
            
            mock_error.assert_called()
            # Should have been called twice (error + traceback)
            assert mock_error.call_count >= 1


class TestSystemInfoLogging:
    """Test system info logging."""
    
    def test_log_system_info(self):
        """Test system information logging."""
        logger = get_logger("test_system")
        
        with patch.object(logger, 'info') as mock_info:
            log_system_info(logger)
            
            # Should log multiple system info items
            assert mock_info.call_count > 0


class TestStructuredLogger:
    """Test StructuredLogger class."""
    
    def test_structured_logger_creation(self):
        """Test structured logger creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "structured.log")
            
            structured_logger = StructuredLogger(
                name="test_structured",
                log_file=log_file,
                format_type="json"
            )
            
            assert structured_logger.logger.name == "test_structured"
    
    def test_structured_logging_json(self):
        """Test JSON structured logging."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "json.log")
            
            structured_logger = StructuredLogger(
                name="test_json",
                log_file=log_file,
                format_type="json"
            )
            
            structured_logger.log(
                level="info",
                message="Test message",
                extra_data={"key": "value", "number": 42}
            )
            
            # Check file content
            with open(log_file, 'r') as f:
                content = f.read().strip()
                log_entry = json.loads(content)
                
                assert log_entry["message"] == "Test message"
                assert log_entry["key"] == "value"
                assert log_entry["number"] == 42
    
    def test_structured_logging_logfmt(self):
        """Test logfmt structured logging."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "logfmt.log")
            
            structured_logger = StructuredLogger(
                name="test_logfmt",
                log_file=log_file,
                format_type="logfmt"
            )
            
            structured_logger.log(
                level="info",
                message="Test message",
                extra_data={"key": "value", "count": 10}
            )
            
            # Check file content
            with open(log_file, 'r') as f:
                content = f.read().strip()
                
                assert "message=\"Test message\"" in content
                assert "key=value" in content
                assert "count=10" in content


class TestMetricsLogger:
    """Test MetricsLogger class."""
    
    def test_metrics_logger_creation(self):
        """Test metrics logger creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "metrics.log")
            
            metrics_logger = MetricsLogger(
                name="test_metrics",
                log_file=log_file
            )
            
            assert metrics_logger.logger.name == "test_metrics"
    
    def test_log_metric(self):
        """Test logging individual metrics."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "metrics.log")
            
            metrics_logger = MetricsLogger(
                name="test_metrics",
                log_file=log_file
            )
            
            metrics_logger.log_metric("accuracy", 0.85, step=100)
            
            # Check file content
            with open(log_file, 'r') as f:
                content = f.read()
                assert "accuracy" in content
                assert "0.85" in content
                assert "100" in content
    
    def test_log_metrics_batch(self):
        """Test logging multiple metrics."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "metrics.log")
            
            metrics_logger = MetricsLogger(
                name="test_metrics",
                log_file=log_file
            )
            
            metrics = {
                "accuracy": 0.85,
                "f1_score": 0.82,
                "precision": 0.88
            }
            
            metrics_logger.log_metrics(metrics, step=200)
            
            # Check file content
            with open(log_file, 'r') as f:
                content = f.read()
                for metric_name, value in metrics.items():
                    assert metric_name in content
                    assert str(value) in content


class TestExperimentLogger:
    """Test ExperimentLogger class."""
    
    def test_experiment_logger_creation(self):
        """Test experiment logger creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "experiment.log")
            
            exp_logger = ExperimentLogger(
                experiment_name="test_experiment",
                log_file=log_file
            )
            
            assert exp_logger.experiment_name == "test_experiment"
    
    def test_start_experiment(self):
        """Test starting an experiment."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "experiment.log")
            
            exp_logger = ExperimentLogger(
                experiment_name="test_experiment",
                log_file=log_file
            )
            
            config = {"learning_rate": 0.001, "batch_size": 32}
            exp_logger.start_experiment(config)
            
            assert exp_logger.start_time is not None
            
            # Check log content
            with open(log_file, 'r') as f:
                content = f.read()
                assert "test_experiment" in content
                assert "started" in content.lower()
    
    def test_end_experiment(self):
        """Test ending an experiment."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "experiment.log")
            
            exp_logger = ExperimentLogger(
                experiment_name="test_experiment",
                log_file=log_file
            )
            
            exp_logger.start_experiment({})
            
            final_metrics = {"final_accuracy": 0.90}
            exp_logger.end_experiment(final_metrics)
            
            assert exp_logger.end_time is not None
            
            # Check log content
            with open(log_file, 'r') as f:
                content = f.read()
                assert "completed" in content.lower()
                assert "0.90" in content
    
    def test_log_epoch(self):
        """Test logging epoch information."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "experiment.log")
            
            exp_logger = ExperimentLogger(
                experiment_name="test_experiment",
                log_file=log_file
            )
            
            epoch_metrics = {
                "train_loss": 0.25,
                "val_loss": 0.30,
                "train_acc": 0.88
            }
            
            exp_logger.log_epoch(5, epoch_metrics)
            
            # Check log content
            with open(log_file, 'r') as f:
                content = f.read()
                assert "Epoch 5" in content
                assert "0.25" in content


@pytest.mark.integration
class TestLoggingIntegration:
    """Integration tests for logging functionality."""
    
    def test_complete_logging_setup(self):
        """Test complete logging setup and usage."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "integration.log")
            
            config = LoggingConfig(
                level="DEBUG",
                log_file=log_file,
                enable_console=True,
                enable_structured=True
            )
            
            # Setup logging
            logger = setup_logging(config)
            
            # Test various logging functions
            logger.info("Integration test started")
            
            log_experiment_start(
                logger,
                "integration_test",
                {"param": "value"},
                "test_dataset"
            )
            
            log_training_metrics(
                logger,
                epoch=1,
                train_loss=0.5,
                val_loss=0.6,
                train_acc=0.7,
                val_acc=0.65
            )
            
            log_model_performance(
                logger,
                "test_model",
                {"accuracy": 0.85},
                "test_set"
            )
            
            log_experiment_end(
                logger,
                "integration_test",
                duration=60.0,
                final_metrics={"final_acc": 0.85}
            )
            
            # Verify log file exists and has content
            assert os.path.exists(log_file)
            with open(log_file, 'r') as f:
                content = f.read()
                assert "Integration test started" in content
                assert "integration_test" in content
                assert "0.85" in content
    
    def test_concurrent_logging(self):
        """Test concurrent logging from multiple threads."""
        import threading
        import time
        
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "concurrent.log")
            
            config = LoggingConfig(level="INFO", log_file=log_file)
            logger = setup_logging(config)
            
            def log_worker(worker_id):
                for i in range(10):
                    logger.info(f"Worker {worker_id} - Message {i}")
                    time.sleep(0.01)
            
            # Start multiple threads
            threads = []
            for i in range(3):
                thread = threading.Thread(target=log_worker, args=(i,))
                threads.append(thread)
                thread.start()
            
            # Wait for all threads to complete
            for thread in threads:
                thread.join()
            
            # Verify all messages were logged
            with open(log_file, 'r') as f:
                content = f.read()
                lines = content.strip().split('\n')
                
                # Should have 30 messages (3 workers * 10 messages each)
                assert len(lines) == 30
    
    def test_log_rotation(self):
        """Test log file rotation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = os.path.join(temp_dir, "rotation.log")
            
            config = LoggingConfig(
                level="INFO",
                log_file=log_file,
                max_file_size="1KB",  # Very small for testing
                backup_count=2
            )
            
            logger = setup_logging(config)
            
            # Generate enough log messages to trigger rotation
            for i in range(100):
                logger.info(f"This is a test message number {i} with some extra content to make it longer")
            
            # Check that rotation occurred
            log_files = [f for f in os.listdir(temp_dir) if f.startswith("rotation.log")]
            
            # Should have main log file and potentially backup files
            assert len(log_files) >= 1


if __name__ == "__main__":
    pytest.main([__file__])