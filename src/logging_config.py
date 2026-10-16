"""
logging_config.py
------------------
Central logging setup for the whole project.

Configures the ROOT logger once with a console handler and a rotating
file handler (logs/app.log). Every module in the project calls
`logging.getLogger(__name__)` and relies on propagation to the root
logger, so calling `setup_logging()` once at process startup (from
app.py, or from the src.train / src.predict command-line entry points)
is enough to make every module's log lines show up in both the console
and the log file with consistent timestamps.

Library modules (src/cleaning.py, src/pipeline.py, src/predict.py, ...)
must NOT call `logging.basicConfig()` themselves: doing so at import time
attached a bare console handler to the root logger before
`setup_logging()` ran, which used to make `setup_logging()` a no-op --
logs/app.log was never created and LOG_LEVEL was ignored.

Log file rotates at 5 MB, keeping 5 backups, so logs/ doesn't grow
unbounded in a long-running deployment.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Optional, Union

from src import config

LOG_FILENAME = "app.log"

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# Marker attribute so we can recognise (and never duplicate) the handlers
# this module installs, even if other code added its own root handlers.
_HANDLER_MARKER = "_deepshield_handler"

# Third-party loggers that are extremely chatty at INFO/DEBUG level.
_NOISY_LOGGERS = ("urllib3", "matplotlib", "PIL", "h5py", "absl")


def _resolve_level(level: Optional[Union[int, str]]) -> int:
    if level is None:
        level = config.LOG_LEVEL
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level).strip().upper())
    return resolved if isinstance(resolved, int) else logging.INFO


def get_log_file_path() -> str:
    return os.path.join(config.LOGS_DIR, LOG_FILENAME)


def setup_logging(level: Optional[Union[int, str]] = None) -> None:
    """
    Configures the root logger with console + rotating file handlers.

    Args:
        level: logging level (int or name such as "DEBUG"). Defaults to
            the LOG_LEVEL setting from .env / the environment (INFO).

    Safe to call more than once (e.g. if the app module is reloaded) --
    handlers installed by a previous call are detected and not added
    again, so log lines never get duplicated.
    """
    root_logger = logging.getLogger()
    resolved_level = _resolve_level(level)
    root_logger.setLevel(resolved_level)

    if any(getattr(h, _HANDLER_MARKER, False) for h in root_logger.handlers):
        return

    formatter = logging.Formatter(_LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    setattr(console_handler, _HANDLER_MARKER, True)
    root_logger.addHandler(console_handler)

    log_file = get_log_file_path()
    try:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8",
            delay=True,
        )
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARKER, True)
        root_logger.addHandler(file_handler)
        file_logging_msg = f"Writing rotating logs to {log_file}"
    except OSError as exc:  # read-only folder, permissions, ...
        file_logging_msg = f"File logging disabled ({exc}); console logging only"

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(resolved_level, logging.WARNING))

    logging.getLogger(__name__).info(
        f"Logging initialized (level={logging.getLevelName(resolved_level)}). {file_logging_msg}"
    )
