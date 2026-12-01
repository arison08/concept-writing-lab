"""SE-gain mediation runner. Usage: research/se_gain_protocols/surround_se_gains.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from se_gain_runner.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
