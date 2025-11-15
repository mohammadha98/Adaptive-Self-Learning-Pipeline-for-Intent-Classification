"""
Logging Utilities for Adaptive Self-Learning Framework.

This module provides structured logging capabilities with support for
different log levels, formatters, and output destinations.
"""

import logging
import logging.handlers
import sys
import json
import time
from typing import Dict, Any, Optional, Union
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
import traceback


@dataclass
class LogConfig:
    """Configuration for logging setup."""
    # Basic settings
    log_level: str = "INFO"
    log_format: str = "detailed"  # "simple", "detailed", "json"
    
    # File logging
    enable_file_logging: bool = True
    log_file_path: str = "./logs/adaptive_framework.log"
    max_file_size_mb: int = 100
    backup_count: int = 5
    
    # Console logging
    enable_console_logging: bool = True
    console_level: str = "INFO"
    
    # Structured logging
    enable_structured_logging: bool = True
    include_timestamp: bool = True
    include_module: bool = True
    include_function: bool = True
    include_line_number: bool = True
    
    # Performance logging
    enable_performance_logging: bool = True
    performance_threshold_ms: float = 1000.0
    
    # Error tracking
    enable_error_tracking: bool = True
    include_stack_trace: bool = True
    
    # Component-specific logging
    component_log_levels: Dict[str, str] = None
    
    def __post_init__(self):
        if self.component_log_levels is None:
            self.component_log_levels = {
                "student_model": "INFO",
                "teacher_model": "INFO",
                "confidence_estimator": "INFO",
                "training": "INFO",
                "inference": "INFO",
                "data": "DEBUG"
            }


class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured logging."""
    
    def __init__(self, include_extra_fields: bool = True):
        super().__init__()
        self.include_extra_fields = include_extra_fields
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured JSON."""
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        
        # Add location information
        if hasattr(record, 'pathname'):
            log_entry["file"] = Path(record.pathname).name
            log_entry["function"] = record.funcName
            log_entry["line"] = record.lineno
        
        # Add extra fields
        if self.include_extra_fields:
            extra_fields = {}
            for key, value in record.__dict__.items():
                if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                              'filename', 'module', 'lineno', 'funcName', 'created',
                              'msecs', 'relativeCreated', 'thread', 'threadName',
                              'processName', 'process', 'getMessage', 'exc_info',
                              'exc_text', 'stack_info']:
                    extra_fields[key] = value
            
            if extra_fields:
                log_entry["extra"] = extra_fields
        
        # Add exception information
        if record.exc_info:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info)
            }
        
        return json.dumps(log_entry, default=str)


class DetailedFormatter(logging.Formatter):
    """Detailed formatter with color support."""
    
    # Color codes for different log levels
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }
    
    def __init__(self, use_colors: bool = True):
        super().__init__()
        self.use_colors = use_colors and sys.stderr.isatty()
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record with detailed information."""
        # Create timestamp
        timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        
        # Create location info
        location = f"{Path(record.pathname).name}:{record.funcName}:{record.lineno}"
        
        # Format message
        message = record.getMessage()
        
        # Add color if enabled
        if self.use_colors:
            color = self.COLORS.get(record.levelname, '')
            reset = self.COLORS['RESET']
            level_colored = f"{color}{record.levelname:8}{reset}"
        else:
            level_colored = f"{record.levelname:8}"
        
        # Construct log line
        log_line = f"{timestamp} | {level_colored} | {record.name:20} | {location:30} | {message}"
        
        # Add exception information
        if record.exc_info:
            log_line += "\n" + self.formatException(record.exc_info)
        
        return log_line


class PerformanceLogger:
    """Logger for performance metrics and timing."""
    
    def __init__(self, logger: logging.Logger, threshold_ms: float = 1000.0):
        self.logger = logger
        self.threshold_ms = threshold_ms
    
    def log_execution_time(
        self,
        operation_name: str,
        execution_time_ms: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log execution time for an operation."""
        metadata = metadata or {}
        
        log_data = {
            "operation": operation_name,
            "execution_time_ms": execution_time_ms,
            "performance_category": self._categorize_performance(execution_time_ms),
            **metadata
        }
        
        if execution_time_ms > self.threshold_ms:
            self.logger.warning(
                f"Slow operation detected: {operation_name} took {execution_time_ms:.2f}ms",
                extra=log_data
            )
        else:
            self.logger.debug(
                f"Operation completed: {operation_name} took {execution_time_ms:.2f}ms",
                extra=log_data
            )
    
    def _categorize_performance(self, execution_time_ms: float) -> str:
        """Categorize performance based on execution time."""
        if execution_time_ms < 100:
            return "fast"
        elif execution_time_ms < 500:
            return "normal"
        elif execution_time_ms < 1000:
            return "slow"
        else:
            return "very_slow"


class ComponentLogger:
    """Logger wrapper for specific components."""
    
    def __init__(self, component_name: str, base_logger: logging.Logger):
        self.component_name = component_name
        self.base_logger = base_logger
        self.performance_logger = PerformanceLogger(base_logger)
    
    def _log_with_component(self, level: int, message: str, **kwargs):
        """Log message with component information."""
        extra = kwargs.get('extra', {})
        extra['component'] = self.component_name
        kwargs['extra'] = extra
        
        self.base_logger.log(level, message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self._log_with_component(logging.DEBUG, message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self._log_with_component(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self._log_with_component(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self._log_with_component(logging.ERROR, message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self._log_with_component(logging.CRITICAL, message, **kwargs)
    
    def log_prediction(
        self,
        text: str,
        predicted_intent: str,
        confidence: float,
        model_used: str,
        processing_time_ms: float
    ):
        """Log prediction with structured data."""
        self.info(
            f"Prediction: {predicted_intent} (confidence: {confidence:.3f})",
            extra={
                "prediction_data": {
                    "text": text[:100] + "..." if len(text) > 100 else text,
                    "predicted_intent": predicted_intent,
                    "confidence": confidence,
                    "model_used": model_used,
                    "processing_time_ms": processing_time_ms
                }
            }
        )
    
    def log_training_step(
        self,
        epoch: int,
        step: int,
        loss: float,
        accuracy: Optional[float] = None,
        learning_rate: Optional[float] = None
    ):
        """Log training step with metrics."""
        self.info(
            f"Training step {step} (epoch {epoch}): loss={loss:.4f}",
            extra={
                "training_data": {
                    "epoch": epoch,
                    "step": step,
                    "loss": loss,
                    "accuracy": accuracy,
                    "learning_rate": learning_rate
                }
            }
        )
    
    def log_escalation(
        self,
        text: str,
        student_confidence: float,
        escalation_reason: str,
        teacher_result: Optional[Dict[str, Any]] = None
    ):
        """Log teacher escalation event."""
        self.info(
            f"Teacher escalation: {escalation_reason} (student confidence: {student_confidence:.3f})",
            extra={
                "escalation_data": {
                    "text": text[:100] + "..." if len(text) > 100 else text,
                    "student_confidence": student_confidence,
                    "escalation_reason": escalation_reason,
                    "teacher_result": teacher_result
                }
            }
        )
    
    def log_performance_metrics(self, metrics: Dict[str, float]):
        """Log performance metrics."""
        self.info(
            f"Performance metrics: {metrics}",
            extra={"performance_metrics": metrics}
        )
    
    def time_operation(self, operation_name: str):
        """Context manager for timing operations."""
        return TimedOperation(self.performance_logger, operation_name)


class TimedOperation:
    """Context manager for timing operations."""
    
    def __init__(self, performance_logger: PerformanceLogger, operation_name: str):
        self.performance_logger = performance_logger
        self.operation_name = operation_name
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.start_time is not None:
            execution_time_ms = (time.time() - self.start_time) * 1000
            
            metadata = {}
            if exc_type is not None:
                metadata["error"] = {
                    "type": exc_type.__name__,
                    "message": str(exc_val)
                }
            
            self.performance_logger.log_execution_time(
                self.operation_name,
                execution_time_ms,
                metadata
            )


def setup_logging(config: LogConfig) -> logging.Logger:
    """
    Setup logging configuration for the framework.
    
    Args:
        config: Logging configuration
        
    Returns:
        Configured root logger
    """
    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.log_level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Setup console handler
    if config.enable_console_logging:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, config.console_level.upper()))
        
        if config.log_format == "json":
            console_formatter = StructuredFormatter()
        elif config.log_format == "detailed":
            console_formatter = DetailedFormatter(use_colors=True)
        else:
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        
        console_handler.setFormatter(console_formatter)
        root_logger.addHandler(console_handler)
    
    # Setup file handler
    if config.enable_file_logging:
        # Create log directory
        log_path = Path(config.log_file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create rotating file handler
        file_handler = logging.handlers.RotatingFileHandler(
            filename=config.log_file_path,
            maxBytes=config.max_file_size_mb * 1024 * 1024,
            backupCount=config.backup_count
        )
        file_handler.setLevel(getattr(logging, config.log_level.upper()))
        
        # Always use structured format for file logging
        file_formatter = StructuredFormatter()
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
    
    # Setup component-specific loggers
    for component, level in config.component_log_levels.items():
        component_logger = logging.getLogger(f"adaptive_framework.{component}")
        component_logger.setLevel(getattr(logging, level.upper()))
    
    # Log configuration
    root_logger.info("Logging system initialized", extra={"log_config": asdict(config)})
    
    return root_logger


def get_component_logger(component_name: str) -> ComponentLogger:
    """
    Get a component-specific logger.
    
    Args:
        component_name: Name of the component
        
    Returns:
        ComponentLogger instance
    """
    base_logger = logging.getLogger(f"adaptive_framework.{component_name}")
    return ComponentLogger(component_name, base_logger)


def log_exception(logger: logging.Logger, exception: Exception, context: Optional[Dict[str, Any]] = None):
    """
    Log exception with context information.
    
    Args:
        logger: Logger instance
        exception: Exception to log
        context: Additional context information
    """
    context = context or {}
    
    logger.error(
        f"Exception occurred: {type(exception).__name__}: {exception}",
        exc_info=True,
        extra={"exception_context": context}
    )


def configure_third_party_loggers():
    """Configure logging levels for third-party libraries."""
    # Reduce noise from third-party libraries
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)


# Decorators for automatic logging
def log_function_call(logger: Optional[logging.Logger] = None):
    """Decorator to automatically log function calls."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            func_logger = logger or logging.getLogger(func.__module__)
            
            with TimedOperation(PerformanceLogger(func_logger), func.__name__):
                try:
                    result = func(*args, **kwargs)
                    func_logger.debug(f"Function {func.__name__} completed successfully")
                    return result
                except Exception as e:
                    func_logger.error(f"Function {func.__name__} failed: {e}", exc_info=True)
                    raise
        
        return wrapper
    return decorator


def log_method_call(logger: Optional[logging.Logger] = None):
    """Decorator to automatically log method calls."""
    def decorator(method):
        def wrapper(self, *args, **kwargs):
            method_logger = logger or logging.getLogger(self.__class__.__module__)
            
            with TimedOperation(PerformanceLogger(method_logger), f"{self.__class__.__name__}.{method.__name__}"):
                try:
                    result = method(self, *args, **kwargs)
                    method_logger.debug(f"Method {self.__class__.__name__}.{method.__name__} completed successfully")
                    return result
                except Exception as e:
                    method_logger.error(f"Method {self.__class__.__name__}.{method.__name__} failed: {e}", exc_info=True)
                    raise
        
        return wrapper
    return decorator


# Example usage and testing
if __name__ == "__main__":
    # Example configuration
    config = LogConfig(
        log_level="DEBUG",
        log_format="detailed",
        enable_file_logging=True,
        log_file_path="./logs/test.log"
    )
    
    # Setup logging
    setup_logging(config)
    configure_third_party_loggers()
    
    # Get component logger
    logger = get_component_logger("test_component")
    
    # Test different log types
    logger.info("Test info message")
    logger.warning("Test warning message")
    
    # Test structured logging
    logger.log_prediction(
        text="Hello, how can I help you?",
        predicted_intent="greeting",
        confidence=0.95,
        model_used="student",
        processing_time_ms=150.0
    )
    
    # Test timed operation
    with logger.time_operation("test_operation"):
        time.sleep(0.1)  # Simulate work
    
    print("Logging test completed")