"""Shared directory allocation for standalone renderer test scripts."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import hrid  # noqa: E402


def failure_dir(parent, prefix):
    parent = Path(tempfile.gettempdir() if parent is None else parent)
    parent.mkdir(parents=True, exist_ok=True)
    return hrid.directory(parent, prefix)
