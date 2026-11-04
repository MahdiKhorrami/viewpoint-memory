"""Tool definitions in the JSON-schema format Ollama (and most LLM APIs) expect."""
from .scene import DIRECTIONS


def _tool(name, description, props=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props or {}, "required": required or []}}}


TOOLS = [
    _tool("look", "Turn the camera to a direction and list everything visible there.",
          {"direction": {"type": "string", "enum": list(DIRECTIONS)}}, ["direction"]),
    _tool("pick", "Pick up a visible object by its id, e.g. 'o3'. Your gripper must be empty.",
          {"object_id": {"type": "string"}}, ["object_id"]),
    _tool("place", "Put the object you are holding into a visible container, e.g. 'tray' or 'bin'.",
          {"container_id": {"type": "string"}}, ["container_id"]),
    _tool("lift", "Lift a visible grey cover by its id, e.g. 'c1', to see what is under it.",
          {"cover_id": {"type": "string"}}, ["cover_id"]),
    _tool("done", "End the episode. Call this only if the task is finished or cannot be finished."),
]
