"""Run the language-model agent over tasks x memory strategies x seeds.

Results are appended to results/<model>/episodes.jsonl and a full trace of every episode is
saved to results/<model>/traces/. Finished episodes are skipped, so you can stop the run
(Ctrl+C) and start it again with the same command to continue.

    python scripts/run_eval.py --model qwen3:4b-instruct --seeds 1000-1009
    python scripts/run_eval.py --model qwen3:8b --variants none,viewpoint --tasks stale
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lra import TASKS, TabletopEnv  # noqa: E402
from lra.agent import OllamaClient, run_episode  # noqa: E402
from lra.memory import VARIANTS  # noqa: E402


def seed_list(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--seeds", default="1000-1009")
    ap.add_argument("--out", default="results")
    ap.add_argument("--record", action="store_true", help="also save a video of every episode")
    ap.add_argument("--mock", default=None, help=argparse.SUPPRESS)  # testing without Ollama
    a = ap.parse_args()

    variants, tasks, seeds = a.variants.split(","), a.tasks.split(","), seed_list(a.seeds)
    tag = (a.mock and f"mock-{a.mock}") or a.model.replace(":", "_").replace("/", "_")
    out_dir = os.path.join(a.out, tag)
    os.makedirs(os.path.join(out_dir, "traces"), exist_ok=True)
    if a.record:
        os.makedirs(os.path.join(out_dir, "videos"), exist_ok=True)
    env = TabletopEnv(record=a.record)

    jobs = [(s, t, v) for s in seeds for t in tasks for v in variants]  # interleaved: partial runs stay balanced
    todo = [j for j in jobs if not os.path.exists(os.path.join(out_dir, "traces", f"{j[2]}_{j[1]}_{j[0]}.json"))]
    print(f"{len(jobs)} episodes in total, {len(jobs) - len(todo)} already done, {len(todo)} to run.\n")
    t0 = time.time()
    for k, (seed, task, variant) in enumerate(todo, 1):
        if a.mock:
            from tests_mock import make_mock  # noqa: E402
            client = make_mock(a.mock, task, seed)
        else:
            client = OllamaClient(a.model)
        trace = []
        m = run_episode(env, task, seed, client, variant, trace=trace)
        m["model"] = tag
        with open(os.path.join(out_dir, "traces", f"{variant}_{task}_{seed}.json"), "w") as f:
            json.dump({"metrics": m, "instruction": env.spec.instruction, "trace": trace, "env_log": env.log}, f, indent=1)
        with open(os.path.join(out_dir, "episodes.jsonl"), "a") as f:
            f.write(json.dumps(m) + "\n")
        if a.record:
            env.save_gif(os.path.join(out_dir, "videos", f"{variant}_{task}_{seed}.gif"))
        eta = (time.time() - t0) / k * (len(todo) - k) / 60
        print(f"[{k}/{len(todo)}] {variant:9s} {task:7s} seed {seed}: "
              f"{'SUCCESS' if m['success'] else 'fail (' + str(m['reason']) + ')':22s} "
              f"steps {m['steps']:2d}  {m['seconds']:5.0f}s   (about {eta:.0f} min left)", flush=True)
    env.close()
    print("\nDone. Summary: python scripts/summarize.py")


if __name__ == "__main__":
    main()
