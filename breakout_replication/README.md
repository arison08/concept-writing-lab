# MinAtar Breakout replication

This reproduces the Breakout scoring from the local Claude Opus 5.5 run and runs an independent GPT-6 Astra trial using the original Experiment 5 prompt. That prompt asks for one text reply assigning weights to a zero-initialized 600 → 32 → 32 → 6 tanh network. The fresh trial received the game source and network specification in `message.txt`, and no policy scores or rollouts. [Weight-Space Programming, Experiment 5](https://rikiyat.github.io/blog/weight-space-programming/)

## Evaluation

All local scores use the evaluator archived in `wsp/` with MinAtar 1.0.15 and NumPy 2.5.5. The evaluator runs 1,000 episodes with seeds 0–999, samples actions from the softmax, repeats the previous action with probability 0.1, and caps episodes at 10,000 steps.

| Policy | Mean | Standard error | Nonzero parameters |
|---|---:|---:|---:|
| Fresh GPT-6 Astra, xhigh | 473.345 | 6.465 | 1,859 |
| Fresh GPT-6 Astra, high | 134.265 | 4.110 | 1,132 |
| Saved Claude Opus 5.5, xhigh | 123.412 | 3.897 | 849 |
| Saved published GPT-6 Astra, xhigh | 502.880 | 7.747 | 815 |

The high-effort trial produced one final answer and recorded no tool calls. All 70 assignments applied without errors. The policy reached the 10,000-step cap in 26 episodes and scored a maximum of 606. See `fresh_audit.json`, `fresh_apply.json`, and `fresh_score.json`.

The xhigh retry also produced one final answer with zero recorded tool calls. All 176 assignments applied without errors. The policy reached the step cap in 581 episodes and scored a maximum of 688. Its reply, audit, checkpoint, and score are in `xhigh_retry/`.

The original text replies reconstructed both saved checkpoints exactly. The local Astra replay matches the previous local evaluation. The blog reports 517.4 for that checkpoint and best PPO scores of 15.8 at 100M steps and 25.3 at 500M steps. The authors' episode seeds are unavailable in the public logs. The PPO figures are published references. [Experiment 5 results](https://rikiyat.github.io/blog/weight-space-programming/)

From this directory, use Python 3.12 and install the MinAtar dependencies once.

```bash
python3.12 -m venv ../.venv-minatar
../.venv-minatar/bin/python -m pip install -r claude/requirements.txt
```

Verify the saved replies and replay the fresh xhigh checkpoint.

```bash
../.venv-minatar/bin/python -m wsp.edits claude/answer.md --check claude/hand.npz
../.venv-minatar/bin/python -m wsp.edits reference/exp5_write_from_scratch/runs/breakout/reply/answer.md \
  --check reference/exp5_write_from_scratch/networks/breakout/hand.npz
OPENBLAS_NUM_THREADS=1 ../.venv-minatar/bin/python -m wsp.minatar_eval \
  --game breakout --net xhigh_retry/fresh_astra.npz --seed 0 --episodes 1000 --workers 8
```

Run the same evaluation command with `--net claude/hand.npz`, `--net fresh_astra.npz`, or `--net reference/exp5_write_from_scratch/networks/breakout/hand.npz` for the other rows.

## Trial configuration

Fresh trials used Codex CLI 0.172.0, the original neutral model instructions, and a byte-identical copy of the original user prompt. Each ran in an ephemeral session with user config, hooks, web search, shell tools, delegation, skill discovery, and the Code Mode host disabled. The installed CLI supplied its default context limits.

The first GPT-6 Astra xhigh trial exhausted its stream reconnect attempts before producing a complete reply. Its logs are in `xhigh_incomplete/`. The high-effort trial and the subsequent xhigh retry both completed after transport reconnects. The xhigh retry used the published runner's context settings of 872,000 tokens and a 1,000,000-token automatic compaction threshold. Each reported fresh score represents one generation.

`message.txt` includes the unchanged MinAtar Breakout source with its author header under GPL-3.0. See `LICENSE-MinAtar`.
