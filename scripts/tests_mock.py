"""Fake language models for testing the pipeline without Ollama.

oracle  replays the privileged solver's actions (should succeed every time)
random  random tool calls, wrong argument names and text-only replies (robustness)
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lra import TabletopEnv  # noqa: E402
from lra.oracle import solve  # noqa: E402
from lra.scene import DIRECTIONS  # noqa: E402

_ENV = None


class _Replay:
    model = "mock-oracle"

    def __init__(self, actions):
        self.actions = list(actions)

    def chat(self, messages, tools):
        name, args = self.actions.pop(0) if self.actions else ("done", {})
        return {"message": {"tool_calls": [{"function": {"name": name, "arguments": args}}]},
                "seconds": 0.0, "prompt_tokens": len(messages[-1]["content"]) // 4, "gen_tokens": 15}


class _Random:
    model = "mock-random"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def chat(self, messages, tools):
        r = self.rng.random()
        prompt = messages[-1]["content"]
        if r < 0.1:
            msg = {"content": "I think I should look left."}  # no tool call
        else:
            ids = [w.strip("(),.:") for w in prompt.split() if w[:1] in "oc" and w[1:2].isdigit()]
            choice = self.rng.choice(["look", "look", "pick", "place", "lift", "note"])
            if choice == "look":
                args = {"direction": self.rng.choice(list(DIRECTIONS))}
            elif choice == "place":
                args = {"id": self.rng.choice(["tray", "bin"])}  # wrong argument name on purpose
            elif choice == "note":
                args = {"text": "tray is somewhere"}
            else:
                args = {"object_id" if choice == "pick" else "cover_id": self.rng.choice(ids or ["o1"])}
            msg = {"tool_calls": [{"function": {"name": choice, "arguments": args}}]}
        return {"message": msg, "seconds": 0.0, "prompt_tokens": len(prompt) // 4, "gen_tokens": 15}


def make_mock(kind, task, seed):
    global _ENV
    if kind == "oracle":
        _ENV = _ENV or TabletopEnv()
        _ENV.reset(task, seed)
        solve(_ENV)
        return _Replay([(e["tool"], e["args"]) for e in _ENV.log])
    return _Random(seed)
