"""Visual-hypothesis experiment runner (validate, replay, measure, heads, fit, evaluate, smoke).
See research/visual_runner/README.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visual_runner.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
