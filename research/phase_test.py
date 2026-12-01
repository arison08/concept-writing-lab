"""Two-grating relative-phase engine (validate, replay, measure, score, freeze, smoke).
See research/phase_engine/README.md and research/phase_protocols/two_grating_phase.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_engine.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
