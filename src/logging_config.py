import logging
import sys


def setup_logging(level=logging.INFO):
    """
    Configure root logger to emit logs to the terminal.

    Default level is INFO to avoid flooding the terminal with DEBUG output.
    Call with level=logging.DEBUG when you need verbose debug output.
    """
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"

    root = logging.getLogger()
    # add a single StreamHandler if none exists (prevents duplicate handlers)
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(fmt))
        root.addHandler(handler)

    # set level on root logger to show all messages at or above `level`
    root.setLevel(level)

    # also ensure existing handlers respect the level
    for h in root.handlers:
        h.setLevel(level)

    # reduce noisy third-party logs but keep them visible at WARNING+
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("ollama").setLevel(logging.WARNING)

    return root