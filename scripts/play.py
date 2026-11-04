"""Play a task yourself through the same text interface the language model gets.

    python scripts/play.py fetch 0            (task name, seed)
    python scripts/play.py stale 3 --record   (also saves outputs/play_stale_3.gif)

Commands: look <direction> | pick <id> | place <id> | lift <id> | done | quit
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lra import ENV_RULES, TabletopEnv  # noqa: E402

ARG = {"look": "direction", "pick": "object_id", "place": "container_id", "lift": "cover_id"}

task = sys.argv[1] if len(sys.argv) > 1 else "fetch"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
record = "--record" in sys.argv

env = TabletopEnv(record=record)
print(ENV_RULES, "\n")
obs = env.reset(task, seed)
print("TASK:", env.spec.instruction)
print(f"(step budget: {env.spec.budget})\n")
print(obs)
while not env.done:
    try:
        parts = input("\n> ").strip().split()
    except EOFError:
        break
    if not parts:
        continue
    if parts[0] == "quit":
        break
    name = parts[0]
    args = {ARG[name]: parts[1]} if name in ARG and len(parts) > 1 else {}
    print(env.call(name, args))

print("\nResult:", env.metrics())
if record:
    os.makedirs("outputs", exist_ok=True)
    path = f"outputs/play_{task}_{seed}.gif"
    env.save_gif(path)
    print("Saved", path)
env.close()
