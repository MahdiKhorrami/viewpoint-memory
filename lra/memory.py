"""Memory strategies: what the language model is shown about the past on each turn.

Every strategy gets the same task text, step counter and gripper state; only the memory
section differs. This is the variable the experiment compares.

  none       only the result of the last action (lower bound)
  recent     the last 4 actions and results (a sliding window over time)
  full       the complete history of actions and results (ever-growing context)
  viewpoint  a structured memory indexed by camera direction, with the step when each
             direction was last seen (filled in automatically from what the agent saw)
  notes      only the last result, plus free-text notes the model chose to save with a
             `note` tool (memory managed by the model itself)
"""
from .scene import DIRECTIONS
from .tools import _tool

NOTE_TOOL = _tool("note", "Save a short note for yourself. Your notes are shown to you on every later turn.",
                  {"text": {"type": "string"}}, ["text"])

DESCRIPTIONS = {
    "none": "You keep no memory between turns: you only see the result of your last action.",
    "recent": "You only see your last 4 actions and their results.",
    "full": "You see everything that has happened so far.",
    "viewpoint": "You keep a memory of what you last saw in each camera direction, with the step when you saw it.",
    "notes": "You only see the result of your last action, plus the notes you saved with the note tool.",
}


def action_str(name, args):
    val = next(iter(args.values()), "") if args else ""
    return f"{name}({val})"


class Memory:
    def __init__(self, env):
        self.env = env
        self.history = []  # (label, action, result)

    def start(self, obs):
        self.history.append(("start", "", obs))

    def observe(self, step, name, args, result, held_before):
        self.history.append((f"step {step}", action_str(name, args), result))

    def extra(self, label, action, result):
        """Entries that are not environment actions (e.g. a missing tool call)."""
        self.history.append((label, action, result))

    @staticmethod
    def _line(entry):
        label, action, result = entry
        return f"  {label}: {action} -> {result}" if action else f"  {label}: {result}"

    def _last(self):
        return "Result of your last action:\n" + self._line(self.history[-1])

    def section(self):
        raise NotImplementedError

    def prompt(self):
        env = self.env
        grip = f"holding {env.held} ({env.items[env.held].desc})" if env.held else "empty"
        # The parts that change every turn come last, so Ollama can reuse its cache for the rest.
        return (f"Task: {env.spec.instruction}\n\n{self.section()}\n\n"
                f"Now: steps used {env.steps} of {env.spec.budget}. Gripper: {grip}. "
                f"Camera faces: {env.direction}.\nCall exactly one tool for your next action.")


class NoMemory(Memory):
    def section(self):
        return self._last()


class RecentMemory(Memory):
    k = 4

    def section(self):
        return f"Your last {self.k} actions and what happened:\n" + "\n".join(
            self._line(e) for e in self.history[-self.k:])


class FullMemory(Memory):
    def section(self):
        return "Everything that has happened so far:\n" + "\n".join(self._line(e) for e in self.history)


class ViewpointMemory(Memory):
    def __init__(self, env):
        super().__init__(env)
        self.views = {d: None for d in DIRECTIONS}  # direction -> [step, [(id, name), ...]]

    def _record_view(self, step):
        d, view = self.env.last_view
        self.views[d] = [step, list(view)]

    def start(self, obs):
        super().start(obs)
        self._record_view(0)

    def observe(self, step, name, args, result, held_before):
        super().observe(step, name, args, result, held_before)
        env = self.env
        if name in ("look", "lift") and env.view_step == step:  # the action produced a new view
            self._record_view(step)
        elif name == "pick" and env.held and env.held != held_before:
            for v in self.views.values():  # the agent knows it has taken the object
                if v:
                    v[1] = [(i, n) for i, n in v[1] if i != env.held]
        elif name == "place" and held_before and not env.held:
            v = self.views[env.direction]
            names = [(i, n) for i, n in (v[1] if v else []) if i != held_before]
            self.views[env.direction] = [step, names + [(held_before, env._name(held_before, {}))]]

    def section(self):
        lines = ["What you saw in each camera direction (and at which step):"]
        for d, v in self.views.items():
            if v is None:
                lines.append(f"  {d}: not looked at yet")
            else:
                seen = ", ".join(n for _, n in v[1]) or "nothing"
                lines.append(f"  {d} (step {v[0]}): {seen}")
        return "\n".join(lines) + "\n\n" + self._last()


class NotesMemory(Memory):
    max_notes = 8

    def __init__(self, env):
        super().__init__(env)
        self.notes = []

    def add_note(self, text):
        self.notes.append(str(text).strip()[:300])
        self.notes = self.notes[-self.max_notes:]

    def section(self):
        notes = "\n".join(f"  {i + 1}. {n}" for i, n in enumerate(self.notes)) or "  (no notes yet)"
        return f"Your notes:\n{notes}\n\n" + self._last()


VARIANTS = {"none": NoMemory, "recent": RecentMemory, "full": FullMemory,
            "viewpoint": ViewpointMemory, "notes": NotesMemory}
