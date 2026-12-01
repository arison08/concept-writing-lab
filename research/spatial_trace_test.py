"""Spatial tracing and reciprocal activation patching. Usage: research/spatial_trace_protocols/input53_surround_trace.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spatial_trace_runner.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
