"""Score a 600-32-32-6 tanh policy on MinAtar 1.0.15 exactly as Exp 5 describes:
mean score over N episodes, actions sampled from softmax(logits), sticky actions 0.1,
episodes cut at 10,000 steps.

usage: score.py <game> <reply.md | net.npz> [--episodes 1000] [--procs 12] [--seed 0]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import edits  # noqa: E402

os.environ.setdefault("OMP_NUM_THREADS", "1")

# game channel name -> prompt channel (0 player,1 danger,2 reward,3 projectile,4 trail,5 gauge)
CHANNEL_MAP = {
    "breakout": {"paddle": 0, "brick": 2, "ball": 3, "trail": 4},
}
MAX_STEPS = 10_000
NET = None
GAME = None


def obs_index(env):
    m = CHANNEL_MAP[GAME]
    chans = env.env.channels
    return [(chans[name], dst) for name, dst in m.items()]


def run_episode(seed):
    from minatar import Environment

    rng = np.random.default_rng(seed)
    env = Environment(GAME, sticky_action_prob=0.1)
    env.random.seed(seed)
    env.env.random.seed(seed + 1_000_003)
    env.reset()
    env.last_action = 0
    pairs = obs_index(env)
    W1, b1, W2, b2, W3, b3 = (NET[k].astype(np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    x = np.zeros((10, 10, 6))
    total, steps = 0.0, 0
    done = False
    while not done and steps < MAX_STEPS:
        s = env.state()
        x[:] = 0
        for src, dst in pairs:
            x[:, :, dst] = np.maximum(x[:, :, dst], s[:, :, src])
        h1 = np.tanh(x.reshape(-1) @ W1 + b1)
        h2 = np.tanh(h1 @ W2 + b2)
        z = h2 @ W3 + b3
        p = np.exp(z - z.max())
        p /= p.sum()
        a = int(rng.choice(6, p=p))
        r, done = env.act(a)
        total += r
        steps += 1
    return total, steps


def _init(net, game):
    global NET, GAME
    NET, GAME = net, game


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("src")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.src.endswith(".npz"):
        net, rep = edits.from_npz(a.src), {"source": "npz"}
    else:
        net, rep = edits.apply(open(a.src).read())
    print("read:", json.dumps({k: v for k, v in rep.items() if k != "errors"}), file=sys.stderr)
    for e in rep.get("errors", []):
        print("  skipped:", e, file=sys.stderr)

    seeds = [a.seed * 100_000 + i for i in range(a.episodes)]
    with Pool(a.procs, initializer=_init, initargs=(net, a.game)) as pool:
        res = pool.map(run_episode, seeds, chunksize=1)
    sc = np.array([r[0] for r in res])
    ln = np.array([r[1] for r in res])
    out = {"mean": float(sc.mean()), "se": float(sc.std(ddof=1) / np.sqrt(len(sc))), "episodes": len(sc),
           "max": float(sc.max()), "mean_length": float(ln.mean()),
           "capped_frac": float((ln >= MAX_STEPS).mean())}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
