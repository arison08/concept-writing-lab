"""Score a 600-32-32-6 tanh policy on MinAtar, matching the Weight-Space Programming protocol.

Mean score over N episodes of the official MinAtar 1.0.15 game, actions sampled from the
softmax of the logits, sticky actions 0.1, episodes cut at 10,000 steps.
"""

import argparse
import json
import math
import os
from multiprocessing import Pool

import numpy as np

from wsp.edits import SHAPES, load_npz

# The prompt's 6 channels (player, danger, reward, projectile, trail, gauge) <- game channels.
CHANNEL_MAP = {
    "breakout": [["paddle"], [], ["brick"], ["ball"], ["trail"], []],
    "seaquest": [
        ["sub_front", "sub_back"],
        ["enemy_fish", "enemy_sub", "enemy_bullet"],
        ["enemy_fish", "enemy_sub", "diver"],
        ["friendly_bullet"],
        ["trail", "sub_back"],
        ["oxygen_guage", "diver_guage"],
    ],
    "asterix": [["player"], ["enemy"], ["gold"], [], ["trail"], []],
}
MAX_STEPS = 10_000
STICKY = 0.1


def channel_matrix(game: str, channels: dict[str, int]) -> np.ndarray:
    m = np.zeros((len(channels), 6), dtype=np.float32)
    for out_ch, names in enumerate(CHANNEL_MAP[game]):
        for name in names:
            m[channels[name], out_ch] = 1.0
    return m


def observe(state: np.ndarray, cmat: np.ndarray) -> np.ndarray:
    return ((state.astype(np.float32) @ cmat) > 0).astype(np.float32).reshape(600)


def policy_logits(net: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h1 = np.tanh(x @ net["W1"] + net["b1"])
    h2 = np.tanh(h1 @ net["W2"] + net["b2"])
    return h2 @ net["W3"] + net["b3"]


def sample(logits: np.ndarray, rng: np.random.Generator) -> int:
    z = logits.astype(np.float64) - logits.max()
    p = np.exp(z)
    c = np.cumsum(p)
    return min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), 5)


def _import_environment():
    import logging

    logging.disable(logging.WARNING)  # minatar warns about missing matplotlib on import
    from minatar import Environment

    logging.disable(logging.NOTSET)
    return Environment


def run_episode(game: str, net: dict, seed: int) -> tuple[float, int]:
    env = _import_environment()(game, sticky_action_prob=STICKY)
    env.seed(seed)
    cmat = channel_matrix(game, env.env.channels)
    rng = np.random.default_rng(seed + 1_000_003)
    env.reset()
    total, steps, done = 0.0, 0, False
    while not done and steps < MAX_STEPS:
        a = sample(policy_logits(net, observe(env.state(), cmat)), rng)
        r, done = env.act(a)
        total += r
        steps += 1
    return total, steps


def _worker(args):
    game, net, seeds = args
    return [run_episode(game, net, s) for s in seeds]


def evaluate(game: str, net: dict, episodes: int, seed: int, workers: int) -> dict:
    seeds = [seed + i for i in range(episodes)]
    chunks = [seeds[i::workers] for i in range(workers)]
    with Pool(workers) as pool:
        results = [r for part in pool.map(_worker, [(game, net, c) for c in chunks])
                   for r in part]
    scores = np.array([r[0] for r in results])
    lengths = np.array([r[1] for r in results])
    return {
        "mean": float(scores.mean()),
        "se": float(scores.std(ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0,
        "episodes": len(scores),
        "max": float(scores.max()),
        "mean_length": float(lengths.mean()),
        "truncated": int((lengths >= MAX_STEPS).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", required=True, choices=sorted(CHANNEL_MAP))
    ap.add_argument("--net", required=True, help=".npz network")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", help="append the result to this JSON file")
    ap.add_argument("--label", help="name for this result in --out")
    args = ap.parse_args()

    net = load_npz(args.net)
    assert all(net[k].shape == s for k, s in SHAPES.items())
    res = evaluate(args.game, net, args.episodes, args.seed, args.workers)
    print(json.dumps({"game": args.game, "net": args.net, **res}, indent=1))
    if args.out:
        data = json.load(open(args.out)) if os.path.exists(args.out) else {}
        data.setdefault(args.game, {})[args.label or os.path.basename(args.net)] = res
        json.dump(data, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
