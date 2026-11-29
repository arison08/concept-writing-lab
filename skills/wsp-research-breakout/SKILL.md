---
name: wsp-research-breakout
description: Resume MinAtar Breakout weight-space programming replication, audit archived Claude and Astra policy replies, and reproduce scores from the local harness in wsp-replication.
---

# Continue Breakout replication

Read [the replication report and commands](../../breakout_replication/README.md) and [the status page](../../notes/STATUS.md). The local harness, exact prompt, archived replies, and compact checkpoints are under breakout_replication.

- Keep weight generation to one fresh reply with the original prompt, no tools, and no rollout feedback. Treat a failed stream as an incomplete run. Save new attempts separately and record the model and effort.
- Apply only the last edits block to the zero-initialized 600 → 32 → 32 → 6 tanh network. Audit tool calls, parser errors, and checkpoint shapes.
- Compare on MinAtar 1.0.15, 1,000 episodes on seeds 0–999, softmax sampling, sticky actions 0.1, and a 10,000-step cap.
- Use the local replay of the released Astra weights for comparisons on these seeds. Report the blog’s score as a published reference. Episode-level uncertainty covers a fixed policy. Effort comparisons require independent generations.
- Preserve the published prompt's MinAtar GPL terms and the upstream artifact license.
