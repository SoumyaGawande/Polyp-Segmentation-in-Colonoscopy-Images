"""Tiny logging helper: console + optional file, same format everywhere."""
import logging as _logging
import sys
from pathlib import Path


def get_logger(name: str = "polypguard", log_file=None, level=_logging.INFO) -> _logging.Logger:
    log = _logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(level)
    fmt = _logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    h = _logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    log.addHandler(h)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = _logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log
