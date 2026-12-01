"""Frequency-tagging analyzer for the two-grating phase study (toys, support, stimulus, analyze, freeze-proposal).
See research/phase_tagging/README.md. Read-only on phase-engine runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_tagging.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
