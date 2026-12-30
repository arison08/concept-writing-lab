# Discovery Engine V2 replication

Aryan Sinha · Matched study · December 2026

[Read the paper](https://arison08.github.io/concept-writing-lab/manuscript.pdf) or [download the archive](https://arison08.github.io/concept-writing-lab/discovery-v2.zip). Extract it into a fresh directory. Open a terminal in the directory containing SHA256SUMS. The archive includes the frozen engine, run guard, all 320 saved units, the two published aggregate reports and the 640-row table. It covers the synthetic study in Tables 1–2. V3, detector and Continuum results have separate protocols.

## Check the published tables offline

On Linux with Python 3.12, run

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B check_tables.py
```

The first command checks file integrity against the included manifest. The second recomputes the performance thresholds, checks cells and performs all 20 paired comparisons for both outcomes, including multiplicity correction. Expect 39 and 52 passes, with 34 and 51 shortcut flags. It reads the archived diagnostic labels. To regenerate those labels and the selections, use the next procedure.

## Regenerate the full experiment

Use Linux with /proc, Python 3.12 and five CPU workers. Allow several hours and at least 4 GB for workers plus operating system overhead. Only dependency installation needs network access. No GPU, model or external dataset is needed. Use a separate fresh extraction for each replication. The engine uses the original tags m1 and m1t as part of the random seed, so changing them changes the experiment. The new output directory reviewer_v2 is distinct from the read-only archive units/. Run from this directory only.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash reproduce.sh
```

The script refuses existing results. The first two guarded stages regenerate the entire main study (224 trajectories). The next two cover transfer (96). Both checkpoints belong to a single trajectory. The final check compares the regenerated selections, decisions and numerical scores with the originals, ignoring machine-dependent timing. Floating-point and library differences can change search trajectories. Preserve divergent runs for inspection. Exit 75 or 76 indicates a competing writer. Keep the lock directory intact.

Only the matched module and its dependencies are in scope. Historical V1 analysis, detector integration and optional model utilities are outside this reproduction. The original engine identifier excludes tests. Source files are unchanged.

## Exact commands in reproduce.sh


```bash
#!/usr/bin/env bash
set -euo pipefail
test ! -e reviewer_v2 || { echo "Use a fresh extraction." >&2; exit 1; }
sha256sum --quiet -c SHA256SUMS
.venv/bin/python -B -c 'from research.discovery_engine_v2.codeid import code_hash; assert code_hash()=="b7dcd96678ef981d"'
.venv/bin/python research/run_lock.py --out reviewer_v2 --log reviewer_v2_run.log --tag m1 -- .venv/bin/python -B -m research.discovery_engine_v2.studies.matched --out reviewer_v2 --tag m1 --stage run --jobs 5
.venv/bin/python research/run_lock.py --out reviewer_v2 --log reviewer_v2_report.log --tag m1 -- .venv/bin/python -B -m research.discovery_engine_v2.studies.matched --out reviewer_v2 --tag m1 --stage report --jobs 5
.venv/bin/python research/run_lock.py --out reviewer_v2 --log reviewer_v2_transfer.log --tag m1t -- .venv/bin/python -B -m research.discovery_engine_v2.studies.matched --out reviewer_v2 --tag m1t --stage transfer --jobs 5
.venv/bin/python research/run_lock.py --out reviewer_v2 --log reviewer_v2_transfer_report.log --tag m1t -- .venv/bin/python -B -m research.discovery_engine_v2.studies.matched --out reviewer_v2 --tag m1t --stage transfer_report --jobs 5
.venv/bin/python -B compare.py reviewer_v2
```
