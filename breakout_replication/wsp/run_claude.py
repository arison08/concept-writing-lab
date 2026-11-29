"""Send one Weight-Space Programming prompt to Claude with no tools, one reply, no feedback.

Mirrors the paper's Codex harness: neutral one-line system prompt, every tool off,
no CLAUDE.md / skills / hooks / MCP (--safe-mode, --strict-mcp-config), fresh session.
Saves events.jsonl (raw stream), answer.md (final reply) and run.json (record + tool audit).
"""

import argparse
import json
import os
import subprocess
import time

NEUTRAL = "Answer the user's request."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", required=True, help="prompt file (e.g. runs/<game>/message.txt)")
    ap.add_argument("--out", required=True, help="output directory for this run")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="xhigh", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out = os.path.abspath(args.out)
    prompt = open(args.prompt).read()
    cmd = [
        "claude", "-p",
        "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
        "--tools", "",
        "--system-prompt", NEUTRAL,
        "--model", args.model,
        "--effort", args.effort,
        "--output-format", "stream-json", "--verbose",
    ]
    env = dict(os.environ)
    env.setdefault("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "128000")
    t0 = time.time()
    lines, retries, thinking = [], 0, 0
    with open(os.path.join(out, "events.jsonl"), "w") as ev_file, \
            open(os.path.join(out, "stderr.log"), "w") as err_file:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err_file, text=True, cwd=out, env=env)
        proc.stdin.write(prompt)
        proc.stdin.close()
        for line in proc.stdout:
            ev_file.write(line)
            ev_file.flush()
            lines.append(line)
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                ev = {}
            if ev.get("subtype") == "api_retry":
                retries += 1
                print(f"\n[{time.time() - t0:6.0f}s] RETRY {ev.get('attempt')}/"
                      f"{ev.get('max_retries')}: status={ev.get('error_status')} "
                      f"error={ev.get('error')} (reasoning restarts from zero)")
            elif ev.get("subtype") == "thinking_tokens":
                thinking = ev.get("estimated_tokens", thinking)
            print(f"\r[{time.time() - t0:6.0f}s] ~{thinking} thinking tokens, "
                  f"{retries} retries", end="", flush=True)
            if time.time() - t0 > args.timeout:
                proc.kill()
                break
        proc.wait()
    print()
    wall = time.time() - t0

    answer, result, tool_uses = "", {}, []
    for line in lines:
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            for block in ev.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    tool_uses.append(block.get("name"))
        if ev.get("type") == "result":
            result = ev
            answer = ev.get("result", "")

    open(os.path.join(out, "answer.md"), "w").write(answer)
    record = {
        "model": args.model,
        "effort": args.effort,
        "wall_time_s": round(wall, 1),
        "returncode": proc.returncode,
        "usage": result.get("usage"),
        "num_turns": result.get("num_turns"),
        "is_error": result.get("is_error"),
        "api_retries": retries,
        "audit": {"tool_free": not tool_uses, "tool_uses": tool_uses},
        "command": cmd,
    }
    json.dump(record, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(json.dumps({k: record[k] for k in ("wall_time_s", "returncode", "is_error", "audit")}))
    print(f"answer: {len(answer)} chars -> {os.path.join(out, 'answer.md')}")


if __name__ == "__main__":
    main()
