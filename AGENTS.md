# Research handoff

Claude owns research implementation and smoke tests. Codex reviews experimental designs, analyzes results and saved evidence, and gives Aryan one self-contained Claude prompt for each requested follow-up test. Keep the research harness out of this workflow. Codex should leave implementation to Claude unless Aryan explicitly asks to change this division of work.

Start from [notes/OVERVIEW.md](notes/OVERVIEW.md) for the one-page picture. Follow [notes/FOCUS.md](notes/FOCUS.md): propose or build a study only if it advances the current milestone, and name that milestone in its protocol. Then read [notes/DASHBOARD.md](notes/DASHBOARD.md) for the current thread and next decisions, and read [notes/STATUS.md](notes/STATUS.md) before discussing or continuing results. Follow [notes/REPRODUCIBILITY.md](notes/REPRODUCIBILITY.md) for splits, datasets, and environment details.

- Detector, activation tracing, and tracking tasks use [skills/wsp-detector-research/SKILL.md](skills/wsp-detector-research/SKILL.md).
- MinAtar replication tasks use [skills/wsp-research-breakout/SKILL.md](skills/wsp-research-breakout/SKILL.md).

Aryan normally launches research experiments himself. Give him exact commands and interpret the resulting artifacts unless he explicitly asks you to launch a run. Commands intended for fish should contain executable lines only. Inspect existing jobs and outputs before suggesting a rerun. Preserve historical results with fresh tags. Update the status page and link the evidence when a result changes the current interpretation. Follow the handoff checklist in [notes/RESEARCH_LOG.md](notes/RESEARCH_LOG.md#handoff-checklist) to keep the dashboard and log current.
