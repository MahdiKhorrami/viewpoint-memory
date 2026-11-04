"""Checks the environment: visibility rules, solvability (privileged oracle), speed.
Also saves example videos of the oracle to outputs/.

    python scripts/check_env.py            (default: 25 seeds per task)
    python scripts/check_env.py 100
"""
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lra import TASKS, TabletopEnv  # noqa: E402
from lra.oracle import solve  # noqa: E402
from lra.scene import CONTAINERS  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 25
os.makedirs("outputs", exist_ok=True)
env = TabletopEnv()
problems = Counter()

for task in TASKS:
    ok, steps, t0 = 0, [], time.time()
    for seed in range(N):
        env.reset(task, seed)
        scan = env.scan()
        seen_in = {i: [d for d, v in scan.items() if i in v] for i in env.items}
        for i, dirs in seen_in.items():
            kind = env.items[i].kind
            if i in env.spec.hidden_under and dirs:
                problems[f"{task}: hidden object visible"] += 1
            elif i not in env.spec.hidden_under and i != env.spec.held_start and not dirs:
                problems[f"{task}: {kind} not visible from any direction"] += 1
            elif kind not in CONTAINERS and len(dirs) > 1:
                problems[f"{task}: small object visible from {len(dirs)} directions"] += 1
        m = solve(env)
        ok += m["success"]
        steps.append(m["steps"])
        if not m["success"]:
            problems[f"{task}: oracle failed ({m['reason']})"] += 1
    dt = (time.time() - t0) / N
    print(f"{task:8s} oracle success {ok}/{N} | oracle steps avg {sum(steps) / N:.1f} "
          f"(budget {env.spec.budget}) | {dt:.2f} s per episode")

print("\nProblems:", dict(problems) if problems else "none")
env.close()

print("\nSaving example videos to outputs/ ...")
rec = TabletopEnv(record=True)
for task in TASKS:
    rec.reset(task, 0)
    solve(rec)
    rec.save_gif(f"outputs/oracle_{task}.gif")
    print(f"  outputs/oracle_{task}.gif  ({len(rec.frames)} frames)")
rec.close()
