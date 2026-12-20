#!/usr/bin/env python3
"""STEREO//SCAN launcher - double-click to start the control center (same as: python app.py)."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.argv = [str(Path(__file__).with_name("app.py"))] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
