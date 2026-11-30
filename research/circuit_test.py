"""Detector circuit test runner (validate, smoke, freeze, run, chain). See research/circuit_runner/cli.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from circuit_runner.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
