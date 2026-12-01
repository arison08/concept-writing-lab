"""Phase grids from a phase-engine protocol or from a run's manifest, without reading any shard.

Uses phase_engine.stimuli.conditions (imported, never modified), so the grid is exactly what the engine renders:
phi_A = 2*pi*phase_A/8 and phi_B = 2*pi*phase_B/8 with phase_B = (period_A / period_B) * phase_A + rel.
"""
import json
import math
import sys
import tomllib
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from phase_engine.stimuli import conditions  # noqa: E402


def load_toml(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def stimulus_and_phases(proto, phase_set, smoke):
    """The same overrides as phase_engine.runner.stimulus / phase_set."""
    stim = dict(proto["stimulus"])
    phases = dict(proto["phases"][phase_set])
    if smoke:
        sm = proto["smoke"]
        if "contrasts" in sm:
            stim["contrasts"] = sm["contrasts"]
        for k in ("phase_a8", "rel8"):
            if k in sm:
                phases[k] = sm[k]
    return stim, phases


def to_rad(phase8):
    return 2 * math.pi * float(phase8) / 8


def grids(stim, phases):
    """{(pair, contrast): [(phi_A, phi_B), ...]} plus the condition ids behind each point."""
    out = {}
    for c in conditions(stim, phases):
        key = (c["params"]["pair"], c["params"]["contrast"])
        out.setdefault(key, []).append((to_rad(c["a"]["phase8"]), to_rad(c["b"]["phase8"])))
    return out


def from_protocol(path, phase_set, smoke=False):
    proto = load_toml(path)
    stim, phases = stimulus_and_phases(proto, phase_set, smoke)
    return proto, stim, phases, grids(stim, phases)


def from_run(run_dir):
    man = json.loads((Path(run_dir) / "manifest.json").read_text())
    return man, grids(man["stimulus"], man["phases"])


def pair_specs(stim):
    return {p["name"]: p for p in stim["pairs"]}
