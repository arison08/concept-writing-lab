"""Shared multi-experiment execution layer. Usage: research/shared_exec/README.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared_exec.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
