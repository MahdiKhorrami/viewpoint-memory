"""
Smoke test for the PhD project setup (Windows / Mac / Linux).

Checks two things and prints numbers we use to plan the experiments:
  1. MuJoCo: renders a wide table from three camera angles and reports
     which objects each view can see  -> saves views.png
  2. Ollama: sends one tool-calling request to a local model and measures speed

Usage:
  pip install mujoco numpy pillow
  ollama pull qwen3:4b
  python smoke_test.py               (or: python smoke_test.py <model-name>)
"""
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import mujoco
from PIL import Image

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:4b"
OLLAMA_URL = "http://localhost:11434/api/chat"

XML = """
<mujoco>
  <visual><global offwidth="320" offheight="240"/></visual>
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba=".9 .9 .9 1"/>
    <geom name="table" type="box" pos="0 0 0.4" size="1.2 0.6 0.02" rgba=".6 .4 .3 1"/>
    <body name="red_cube" pos="-0.9 0.2 0.45"><freejoint/><geom type="box" size=".03 .03 .03" rgba="1 0 0 1"/></body>
    <body name="blue_cube" pos="0.9 -0.2 0.45"><freejoint/><geom type="box" size=".03 .03 .03" rgba="0 0 1 1"/></body>
    <body name="bowl" pos="0 0.3 0.43"><geom type="cylinder" size=".08 .02" rgba="0 .7 0 1"/></body>
    <body name="head" pos="0 -0.9 1.1">
      <joint name="pan" type="hinge" axis="0 0 1" range="-90 90"/>
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <camera name="head_cam" mode="fixed" fovy="45" euler="55 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""
VIEWS = {"left": 0.8, "center": 0.0, "right": -0.8}  # camera pan angle in radians


def test_mujoco():
    print("\n[1/2] MuJoCo", mujoco.__version__)
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 240, 320)
    pan_adr = model.joint("pan").qposadr[0]
    frames, t0 = [], time.time()
    for name, pan in VIEWS.items():
        data.qpos[pan_adr] = pan
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="head_cam")
        frames.append(renderer.render().copy())
        renderer.enable_segmentation_rendering()
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        seen = sorted({model.body(model.geom_bodyid[g]).name for g in np.unique(seg[..., 0]) if g >= 0} - {"world"})
        print(f"  look {name:<6} -> sees {seen}")
    dt = (time.time() - t0) / len(VIEWS)
    Image.fromarray(np.concatenate(frames, axis=1)).save("views.png")
    print(f"  OK: {dt * 1000:.0f} ms per view (RGB + visibility). Saved views.png")
    print("  Expected: left sees red_cube, center sees bowl, right sees blue_cube")


def ollama_chat(payload):
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def test_ollama():
    print(f"\n[2/2] Ollama model: {MODEL}")
    tools = [{"type": "function", "function": {
        "name": "look",
        "description": "Turn the robot's head camera and return the objects visible in that direction.",
        "parameters": {"type": "object",
                       "properties": {"direction": {"type": "string", "enum": list(VIEWS)}},
                       "required": ["direction"]}}}]
    messages = [
        {"role": "system", "content": "You control a robot. The camera currently sees only the center of the table. Use tools; do not guess."},
        {"role": "user", "content": "Find the red cube. It is not in the center view."},
    ]
    payload = {"model": MODEL, "messages": messages, "tools": tools, "stream": False,
               "think": False, "options": {"temperature": 0}}
    for attempt in ("cold (includes loading the model)", "warm"):
        t0 = time.time()
        try:
            try:
                resp = ollama_chat(payload)
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                if "think" in body and payload.pop("think", None) is not None:
                    resp = ollama_chat(payload)  # model has no thinking switch: retry without it
                else:
                    print(f"  FAILED: Ollama returned HTTP {e.code}: {body[:200]}")
                    print(f"  If it says the model is not found, run: ollama pull {MODEL}")
                    return
        except urllib.error.URLError:
            print("  FAILED: Ollama is not running. Start the Ollama app, then rerun.")
            return
        wall = time.time() - t0
        calls = resp.get("message", {}).get("tool_calls") or []
        p_n, p_t = resp.get("prompt_eval_count", 0), resp.get("prompt_eval_duration", 1) / 1e9
        g_n, g_t = resp.get("eval_count", 0), resp.get("eval_duration", 1) / 1e9
        print(f"  {attempt}: {wall:.1f}s total | prompt {p_n} tok at {p_n / max(p_t, 1e-9):.1f} tok/s"
              f" | output {g_n} tok at {g_n / max(g_t, 1e-9):.1f} tok/s")
        if calls:
            fn = calls[0]["function"]
            print(f"  tool call: {fn['name']}({fn.get('arguments')})  (expected: look left or right)")
        else:
            print("  no tool call returned. Text:", resp.get("message", {}).get("content", "")[:200])


if __name__ == "__main__":
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}, "
          f"{os.cpu_count()} CPU threads")
    test_mujoco()
    test_ollama()
    print("\nPlease send me everything printed above, plus views.png.")
