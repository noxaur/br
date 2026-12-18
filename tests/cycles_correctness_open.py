#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""List the open Cycles differences with their measurements: tests/cycles_correctness.py EXE --strict.

It exits 1 while any finding is open, so a worker returns the measured table:
  ./br run --fixture cycles_correctness_open --device NAME --backend cpu|cuda|metal
"""
import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], *sys.argv[1:], "--strict"]
runpy.run_path(str(Path(__file__).with_name("cycles_correctness.py")), run_name="__main__")
