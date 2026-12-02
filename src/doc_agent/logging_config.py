import logging
import sys


class _ApplicationHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)


def configure_logging(level: str) -> None:
    """Configure application logging without changing unrelated library loggers."""
    name = level.strip().upper()
    levels = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    if name not in levels:
        raise ValueError("DOC_AGENT_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL")
    logger = logging.getLogger("doc_agent")
    for handler in list(logger.handlers):
        if isinstance(handler, _ApplicationHandler):
            logger.removeHandler(handler)
            handler.close()
    handler = _ApplicationHandler()
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(levels[name])
