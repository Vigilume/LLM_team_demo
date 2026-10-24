"""Structured JSON logging and elapsed-time instrumentation."""
from __future__ import annotations

import inspect
import logging
import os
import time
import traceback
from functools import wraps
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import structlog

F = TypeVar("F", bound=Callable[..., Any])
_configured = False


def configure_logging() -> Path:
    """Configure JSON logs for the application and return the active log file."""
    global _configured
    app_dir = Path(__file__).resolve().parent
    configured_path = Path(os.getenv("LOG_FILE", "logs/app.jsonl")).expanduser()
    log_path = configured_path if configured_path.is_absolute() else app_dir / configured_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if _configured:
        return log_path

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(sort_keys=True),
        ],
        foreign_pre_chain=shared_processors,
    )

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024))),
        backupCount=int(os.getenv("LOG_BACKUP_COUNT", "5")),
        encoding="utf-8",
    )
    stream_handler = logging.StreamHandler()
    for handler in (file_handler, stream_handler):
        handler.setLevel(level)
        handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        handler.close()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)
    root_logger.setLevel(level)

    # Route server and framework records through the same JSON file formatter.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        framework_logger = logging.getLogger(name)
        framework_logger.handlers.clear()
        framework_logger.propagate = True
        framework_logger.setLevel(level)

    structlog.configure(
        processors=shared_processors + [structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    _configured = True
    structlog.get_logger(__name__).info(
        "logging.configured",
        log_file=str(log_path),
        log_level=level_name,
        rotation_bytes=int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024))),
        backup_count=int(os.getenv("LOG_BACKUP_COUNT", "5")),
    )
    return log_path


def log_execution(function: F) -> F:
    """Log start, elapsed time, and failure state without logging arguments."""
    logger = structlog.get_logger(function.__module__)
    function_name = function.__qualname__
    signature = inspect.signature(function)
    safe_context_keys = {"project_id", "job_id", "event_id", "kind", "limit", "offset"}

    def safe_context(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        try:
            bound = signature.bind_partial(*args, **kwargs)
        except TypeError:
            return {}
        return {
            key: value
            for key, value in bound.arguments.items()
            if key in safe_context_keys
            and isinstance(value, (str, int, float, bool))
        }

    def started(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        start_ns = time.perf_counter_ns()
        context = safe_context(args, kwargs)
        logger.info("function.started", function=function_name, **context)
        return start_ns, context

    def completed(start_ns: int, context: dict[str, Any]) -> None:
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000
        logger.info(
            "function.completed",
            function=function_name,
            duration_ms=round(elapsed_ms, 3),
            **context,
        )

    def failed(start_ns: int, context: dict[str, Any], error: BaseException) -> None:
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000
        logger.error(
            "function.failed",
            function=function_name,
            duration_ms=round(elapsed_ms, 3),
            error_type=type(error).__name__,
            stack_trace="".join(traceback.format_tb(error.__traceback__)),
            **context,
        )

    if inspect.isasyncgenfunction(function):
        @wraps(function)
        async def async_generator_wrapper(*args: Any, **kwargs: Any):
            start_ns, context = started(args, kwargs)
            try:
                async for item in function(*args, **kwargs):
                    yield item
            except BaseException as error:
                failed(start_ns, context, error)
                raise
            else:
                completed(start_ns, context)

        return cast(F, async_generator_wrapper)

    if inspect.iscoroutinefunction(function):
        @wraps(function)
        async def async_wrapper(*args: Any, **kwargs: Any):
            start_ns, context = started(args, kwargs)
            try:
                result = await function(*args, **kwargs)
            except BaseException as error:
                failed(start_ns, context, error)
                raise
            completed(start_ns, context)
            return result

        return cast(F, async_wrapper)

    if inspect.isgeneratorfunction(function):
        @wraps(function)
        def generator_wrapper(*args: Any, **kwargs: Any):
            start_ns, context = started(args, kwargs)
            try:
                yield from function(*args, **kwargs)
            except BaseException as error:
                failed(start_ns, context, error)
                raise
            else:
                completed(start_ns, context)

        return cast(F, generator_wrapper)

    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any):
        start_ns, context = started(args, kwargs)
        try:
            result = function(*args, **kwargs)
        except BaseException as error:
            failed(start_ns, context, error)
            raise
        completed(start_ns, context)
        return result

    return cast(F, wrapper)
