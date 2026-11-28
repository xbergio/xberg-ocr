#!/usr/bin/env python3
"""Convenience entrypoint for ParseBench-2 in-process nebula-ocr runner."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "parsebench"))
from nebula_parsebench_runner import main

if __name__ == "__main__":
    main()
