"""Compatibility entry point for pp.device_runtime."""

from pathlib import Path

from pp.device_runtime import *  # ruff: ignore[undefined-local-with-import-star]
from pp.device_runtime import main

if __name__ == "__main__":
    main(Path(__file__).parent)
