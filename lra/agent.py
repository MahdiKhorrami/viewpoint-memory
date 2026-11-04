"""Language-model agent: one tool call per turn, memory supplied by a Memory strategy."""
import json
import time
import urllib.error
import urllib.request

from .env import ENV_RULES
from .memory import DESCRIPTIONS, NOTE_TOOL, VARIANTS
from .tools import TOOLS

EXPECTED_ARG = {"look": "direction", "pick": "object_id", "place": "container_id",
                "lift": "cover_id", "note": "text", "done": None}


def system_prompt(variant):
    return (f"{ENV_RULES}\n\n{DESCRIPTIONS[variant]} Each turn you get the task, your memory and "
            f"the result of your last action. Reply by calling exactly one tool.")


class OllamaClient:
    """Minimal Ollama /api/chat client (standard library only)."""

    def __init__(self, model, url="http://localhost:11434", num_ctx=8192, temperature=0.0, seed=0):
        self.model, self.url = model, url.rstrip("/") + "/api/chat"
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "seed": seed}
        self.think = False

    def _post(self, payload):
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def chat(self, messages, tools):
        payload = {"model": self.model, "messages": messages, "tools": tools, "stream": False,
                   "options": self.options, "keep_alive": "30m"}
        if self.think is not None:
            payload["think"] = self.think
        t0 = time.time()
        try:
            resp = self._post(payload)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if "think" not in body or "think" not in payload:
                raise RuntimeError(f"Ollama HTTP {e.code}: {body[:300]}") from None
            self.think = None  # this model has no thinking switch
            payload.pop("think")
            resp = self._post(payload)
        return {"message": resp.get("message", {}), "seconds": time.time() - t0,
                "prompt_tokens": resp.get("prompt_eval_count", 0), "gen_tokens": resp.get("eval_count", 0)}


def parse_tool_call(message):
    """First tool call as (name, args, fixed), or None. Repairs common argument slips."""
    calls = message.get("tool_calls") or []
    if not calls:
        return None
    fn = calls[0].get("function", {})
    name = str(fn.get("name", "")).strip()
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"value": args}
    if not isinstance(args, dict):
        args = {"value": args}
    fixed = False
    expected = EXPECTED_ARG.get(name, "missing")
    if expected is None:
        args = {}
    elif expected != "missing" and expected not in args and len(args) == 1:
        args, fixed = {expected: next(iter(args.values()))}, True  # e.g. {"id": "o3"} -> object_id
    args = {k: (str(v).strip().lower() if k == "direction" else str(v).strip()) for k, v in args.items()}
    return name, args, fixed


def run_episode(env, task, seed, client, variant, max_no_tool=3, trace=None):
    obs = env.reset(task, seed)
    mem = VARIANTS[variant](env)
    mem.start(obs)
    tools = TOOLS + ([NOTE_TOOL] if variant == "notes" else [])
    system = system_prompt(variant)
    stats = {"llm_turns": 0, "no_tool": 0, "args_fixed": 0, "notes": 0,
             "prompt_tokens": 0, "gen_tokens": 0, "llm_seconds": 0.0}
    max_turns = env.spec.budget * 2
    no_tool_streak, end = 0, None
    t_start = time.time()
    while not env.done:
        if stats["llm_turns"] >= max_turns:
            end = "turn_limit"
            break
        prompt = mem.prompt()
        out = client.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], tools)
        stats["llm_turns"] += 1
        stats["prompt_tokens"] += out["prompt_tokens"]
        stats["gen_tokens"] += out["gen_tokens"]
        stats["llm_seconds"] += out["seconds"]
        call = parse_tool_call(out["message"])
        record = {"turn": stats["llm_turns"], "prompt": prompt, "reply": out["message"].get("content", ""),
                  "call": call and {"name": call[0], "args": call[1]}, "seconds": round(out["seconds"], 2)}
        if call is None:
            stats["no_tool"] += 1
            no_tool_streak += 1
            mem.extra("note to self", "", "No tool was called. You must call exactly one tool.")
            record["result"] = None
            if trace is not None:
                trace.append(record)
            if no_tool_streak >= max_no_tool:
                end = "no_tool_call"
                break
            continue
        no_tool_streak = 0
        name, args, fixed = call
        stats["args_fixed"] += fixed
        if name == "note" and variant == "notes":
            mem.add_note(args.get("text", ""))
            stats["notes"] += 1
            mem.extra(f"after step {env.steps}", f"note({args.get('text', '')[:60]})", "Saved.")
            record["result"] = "Saved."
        else:
            held_before = env.held
            result = env.call(name, args)
            mem.observe(env.steps, name, args, result, held_before)
            record["result"] = result
        if trace is not None:
            trace.append(record)
    m = env.metrics()
    if end:
        m["reason"] = end
    m.update(stats, variant=variant, model=getattr(client, "model", "mock"),
             seconds=round(time.time() - t_start, 1), llm_seconds=round(stats["llm_seconds"], 1))
    return m
