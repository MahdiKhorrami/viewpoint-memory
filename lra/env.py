"""Tabletop environment with five camera directions and tool-style actions.

Simplifications (state them in the README):
  * Perception is read from the simulator: an object counts as "seen" if enough of its
    pixels are visible in the head camera (segmentation render), so occlusion is real.
  * Low-level control is scripted: a floating gripper moves along fixed paths and
    attaches the object kinematically. The study is about the high-level planner.
"""
import math

import mujoco
import numpy as np

from .scene import (CONTAINERS, COVER_H, DIRECTIONS, GRIPPER_HOME, TABLE_TOP, TRAVEL_Z,
                    build_xml, polar, region_of)
from .tasks import TASKS, Layout

ENV_RULES = (
    "You control a one-armed robot standing at the centre of a round table. Its camera faces one "
    "of five directions at a time: far_left, left, center, right, far_right. You only see what is "
    "in the direction the camera currently faces. You can hold one object at a time. You can pick, "
    "place or lift only things that are visible in the current direction. Grey covers can hide "
    "objects; lifting a cover sets it aside and shows what was under it."
)

SLOTS = [(0, 0), (0.04, 0.04), (-0.04, -0.04), (0.04, -0.04), (-0.04, 0.04), (0, 0.045), (0, -0.045)]


TABLE_COLORS_OOD = [(0.85, 0.78, 0.62), (0.30, 0.33, 0.40), (0.33, 0.20, 0.13),
                    (0.55, 0.55, 0.50), (0.60, 0.42, 0.42)]


class TabletopEnv:
    """fast=True skips the scripted arm motions (objects jump into place). Use it for data
    generation and evaluation; the outcome of every action is the same as in normal mode."""

    def __init__(self, width=320, height=240, min_pixels=12, record=False, frame_every=40,
                 fast=False, obs_size=(96, 72)):
        self.width, self.height, self.min_pixels = width, height, min_pixels
        self.record, self.frame_every, self.fast = record, frame_every, fast
        self.obs_size = obs_size  # (width, height) of the frames a learned policy sees
        self.model = None
        self._renderers = []

    # ------------------------------------------------------------------ setup
    def reset(self, task, seed, visual="id"):
        """visual: "id" (training conditions); "ood_light" (new table/floor colours and
        lighting); "ood_clutter" (3 extra distractors with unseen colours and shapes);
        "ood" (both)."""
        assert visual in ("id", "ood", "ood_light", "ood_clutter"), visual
        self.close()
        self.rng = np.random.default_rng(seed)
        self.spec = TASKS[task](self.rng, ood=visual in ("ood", "ood_clutter"))
        self.task_name, self.seed, self.visual = task, seed, visual
        self.items = {it.id: it for it in self.spec.items}
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.spec.items))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.renderer = mujoco.Renderer(m, self.height, self.width)
        self._renderers = [self.renderer]
        self._obs_renderer = None
        if visual in ("ood", "ood_light"):
            self._apply_ood_visuals(np.random.default_rng(seed + 7_000_003))
        if self.record:
            self.overview = mujoco.Renderer(m, 360, 480)
            self._renderers.append(self.overview)
        self.frames, self.caption, self.result_text = [], "", ""
        self._pan_adr = m.jnt_qposadr[m.joint("pan").id]
        self._pan_dof = m.jnt_dofadr[m.joint("pan").id]
        self._free = {}  # item id -> (qpos adr, dof adr) for movable items
        for iid in self.items:
            b = m.body(iid)
            if b.jntnum[0] > 0:
                j = b.jntadr[0]
                self._free[iid] = (m.jnt_qposadr[j], m.jnt_dofadr[j])
        body_to_item = {m.body(iid).id: iid for iid in self.items}
        self._geom_item = [body_to_item.get(int(b), None) for b in m.geom_bodyid]

        self.direction = "center"
        self.held, self.held_offset, self.held_quat = None, None, None
        self.parked = set()
        self.ever_seen = set()
        self.stale_fired = False
        self.steps, self.done, self.reason = 0, False, None
        self.counts = {"look": 0, "pick": 0, "place": 0, "lift": 0, "done": 0, "invalid": 0,
                       "stale_revisit": 0}
        self.stale_from = None
        self.log = []
        self._set_pan(DIRECTIONS["center"])
        self.data.mocap_pos[0] = GRIPPER_HOME
        mujoco.mj_forward(m, self.data)
        if self.spec.held_start:
            self._attach(self.spec.held_start)
        self._settle(300)
        vis = self.visible()
        self.ever_seen |= set(vis)
        self.result_text = f"The camera faces center. {self._describe(vis)} {self._holding()}"
        if self.record:
            self._capture(hold=12)
        return self.result_text

    def close(self):
        for r in self._renderers:
            r.close()
        self._renderers = []

    def _apply_ood_visuals(self, rng):
        m = self.model
        base = np.array(TABLE_COLORS_OOD[rng.integers(len(TABLE_COLORS_OOD))])
        m.geom_rgba[m.geom("table").id, :3] = np.clip(base * rng.uniform(0.9, 1.1, 3), 0, 1)
        m.mat_rgba[m.material("floor").id, :3] = rng.uniform(0.35, 1.0, 3)
        m.vis.headlight.diffuse[:] = 0.5 * rng.uniform(0.55, 1.35)
        m.vis.headlight.ambient[:] = 0.35 * rng.uniform(0.6, 1.3)
        m.light_diffuse[0] = np.clip(0.6 * rng.uniform(0.5, 1.4) * rng.uniform(0.85, 1.15, 3), 0, 1)
        d = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), -1.0])
        m.light_dir[0] = d / np.linalg.norm(d)

    def obs_frame(self):
        """Low-resolution RGB frame from the head camera: the input of a learned policy."""
        if self._obs_renderer is None:
            w, h = self.obs_size
            self._obs_renderer = mujoco.Renderer(self.model, h, w)
            self._renderers.append(self._obs_renderer)
        mujoco.mj_forward(self.model, self.data)
        self._obs_renderer.update_scene(self.data, camera="head_cam")
        return self._obs_renderer.render().copy()

    def active_goals(self):
        """Goals still open, as [(object, container)]. In `stale` the order matters."""
        rem = [(o, c) for o, c in self.spec.goals if not self.in_container(o, c)]
        return rem[:1] if self.task_name == "stale" else rem

    # ------------------------------------------------------------------ public tool API
    def call(self, name, args=None):
        """Run one tool call. Returns the text the agent sees."""
        args = args or {}
        if self.done:
            return "The episode is over."
        fn = {"look": self._look, "pick": self._pick, "place": self._place,
              "lift": self._lift, "done": self._done}.get(name)
        self.steps += 1
        if fn is None:
            self.counts["invalid"] += 1
            text = f"Unknown action '{name}'. Use look, pick, place, lift or done."
        else:
            try:
                text = fn(**args)
            except TypeError:  # wrong / missing arguments
                self.counts["invalid"] += 1
                expected = {"look": "direction", "pick": "object_id", "place": "container_id",
                            "lift": "cover_id", "done": "no arguments"}[name]
                text = f"Invalid arguments for {name}. Expected: {expected}."
        if not self.done and self.success():
            self.done, self.reason = True, "success"
            text += " Task complete."
        elif not self.done and self.steps >= self.spec.budget:
            self.done, self.reason = True, "budget"
            text += " Step budget used up."
        self.log.append({"step": self.steps, "tool": name, "args": args, "result": text})
        self.result_text = text
        if self.record:
            self._capture(hold=12)
        return text

    def metrics(self):
        goal_objs = {o for o, _ in self.spec.goals}
        wrong = sum(1 for o in self.items if o not in goal_objs and any(
            self.items[c].kind in CONTAINERS and self.in_container(o, c) for c in self.items))
        return {"task": self.task_name, "seed": self.seed, "success": self.reason == "success",
                "reason": self.reason, "steps": self.steps, **self.counts, "wrong_placed": wrong}

    # ------------------------------------------------------------------ actions
    def _look(self, direction):
        if direction not in DIRECTIONS:
            self.counts["invalid"] += 1
            return f"Unknown direction '{direction}'. Use one of: {', '.join(DIRECTIONS)}."
        self.counts["look"] += 1
        self.caption = f"look({direction})"
        same = direction == self.direction
        self._maybe_move_stale_target(direction)
        if self.stale_fired and direction == self.stale_from:
            self.counts["stale_revisit"] += 1  # looked where the moved object used to be
        self._turn_head(direction)
        vis = self.visible()
        self.ever_seen |= set(vis)
        lead = f"The camera already faces {direction}." if same else f"The camera now faces {direction}."
        return f"{lead} {self._describe(vis)} {self._holding()}"

    def _pick(self, object_id):
        it = self.items.get(object_id)
        if it is None or object_id not in self.visible():
            return self._invalid(f"Cannot pick {object_id}: it is not visible in the current direction.")
        if it.kind in CONTAINERS or it.kind == "cover":
            hint = " Use lift for covers." if it.kind == "cover" else ""
            return self._invalid(f"Cannot pick {object_id}: it is not something you can pick up.{hint}")
        if self.held:
            return self._invalid(f"Cannot pick {object_id}: you are already holding {self.held}. Place it first.")
        self.counts["pick"] += 1
        self.caption = f"pick({object_id})"
        p = self.pos(object_id)
        self._move((p[0], p[1], TRAVEL_Z))
        self._move(p)
        self._attach(object_id)
        self._move((p[0], p[1], TRAVEL_Z))
        self._move(GRIPPER_HOME)
        return f"Picked up {object_id} ({it.desc})."

    def _place(self, container_id):
        if not self.held:
            return self._invalid("Cannot place: you are not holding anything.")
        it = self.items.get(container_id)
        if it is None or container_id not in self.visible():
            return self._invalid(f"Cannot place into {container_id}: it is not visible in the current direction.")
        if it.kind not in CONTAINERS:
            return self._invalid(f"Cannot place into {container_id}: it is not a container.")
        self.counts["place"] += 1
        self.caption = f"place({container_id})"
        obj = self.held
        cx, cy = it.xy
        scale = CONTAINERS[it.kind][0] / 0.085
        n_inside = sum(self.in_container(o, container_id) for o in self.items if o != obj)
        ox, oy = SLOTS[n_inside % len(SLOTS)]
        tx, ty = cx + ox * scale, cy + oy * scale
        self._move((tx, ty, TRAVEL_Z))
        self._move((tx, ty, TABLE_TOP + 0.045))
        self._release()
        self._settle(150)
        self._move((tx, ty, TRAVEL_Z))
        self._move(GRIPPER_HOME)
        return f"Placed {obj} ({self.items[obj].desc}) in the {it.desc}."

    def _lift(self, cover_id):
        it = self.items.get(cover_id)
        if it is None or cover_id not in self.visible():
            return self._invalid(f"Cannot lift {cover_id}: it is not visible in the current direction.")
        if it.kind != "cover":
            return self._invalid(f"Cannot lift {cover_id}: only grey covers can be lifted. Use pick for objects.")
        if self.held:
            return self._invalid(f"Cannot lift {cover_id}: you are holding {self.held}. Place it first.")
        self.counts["lift"] += 1
        self.caption = f"lift({cover_id})"
        before = set(self.visible())
        p = self.pos(cover_id)
        top = (p[0], p[1], TABLE_TOP + COVER_H + 0.01)
        self._move((p[0], p[1], TRAVEL_Z))
        self._move(top)
        self._attach(cover_id)
        self._move((p[0], p[1], 1.25))          # above the camera's view
        self._release()
        self._teleport(cover_id, (2.5 + 0.3 * len(self.parked), 3.0, 0.01))  # park far away
        self.parked.add(cover_id)
        self._move(GRIPPER_HOME)
        vis = self.visible()
        self.ever_seen |= set(vis)
        revealed = [i for i in vis if i not in before]
        under = ", ".join(self._name(i, vis) for i in revealed) or "nothing"
        self.last_view, self.view_step = (self.direction, self._view_list(vis)), self.steps
        return f"Lifted {cover_id} and set it aside. Under it: {under}."

    def _done(self):
        self.counts["done"] += 1
        self.done = True
        self.reason = "success" if self.success() else "gave_up"
        return "Episode ended by the agent."

    def _invalid(self, text):
        self.counts["invalid"] += 1
        return text

    # ------------------------------------------------------------------ the stale-memory event
    def _maybe_move_stale_target(self, new_direction):
        t = self.spec.stale_target
        if not t or self.stale_fired or t not in self.ever_seen or self.held == t:
            return
        if new_direction == region_of(self.pos(t)[:2]):
            return
        old = region_of(self.pos(t)[:2])
        self.stale_from = old
        options = [r for r in DIRECTIONS if r not in (old, new_direction)]
        lay = Layout(self.rng)
        lay.placed = [(self.pos(i)[:2], 0.13 if self.items[i].kind in CONTAINERS else 0.07)
                      for i in self.items if i != t and i not in self.parked]
        x, y = lay.spot(options, "cube")  # tries the allowed directions in random order
        self._teleport(t, (x, y, TABLE_TOP + 0.0205))
        self._settle(100)
        self.stale_fired = True

    # ------------------------------------------------------------------ state queries
    def pos(self, item_id):
        if item_id in self._free:
            a = self._free[item_id][0]
            return self.data.qpos[a:a + 3].copy()
        x, y = self.items[item_id].xy
        return np.array([x, y, TABLE_TOP])

    def region(self, item_id):
        return region_of(self.pos(item_id)[:2])

    def in_container(self, obj, container_id):
        if obj == self.held or self.items[obj].kind in CONTAINERS or self.items[obj].kind == "cover":
            return False
        inner, wall_h, _ = CONTAINERS[self.items[container_id].kind]
        p = self.pos(obj)
        cx, cy = self.items[container_id].xy
        return (abs(p[0] - cx) < inner - 0.01 and abs(p[1] - cy) < inner - 0.01
                and TABLE_TOP < p[2] < TABLE_TOP + wall_h + 0.03)

    def success(self):
        return all(self.in_container(o, c) for o, c in self.spec.goals)

    def visible(self, direction=None):
        """Items visible from a direction (default: current). Returns {id: pixel count}."""
        m, d = self.model, self.data
        if direction is not None:
            saved = d.qpos[self._pan_adr]
            self._set_pan(DIRECTIONS[direction])
        mujoco.mj_forward(m, d)
        r = self.renderer
        r.update_scene(d, camera="head_cam")
        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        if direction is not None:
            d.qpos[self._pan_adr] = saved
            mujoco.mj_forward(m, d)
        ids = seg[..., 0][seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]
        counts = np.bincount(ids.ravel(), minlength=m.ngeom)
        px = {}
        for g in np.nonzero(counts)[0]:
            iid = self._geom_item[g]
            if iid is not None and iid not in self.parked and iid != self.held:
                px[iid] = px.get(iid, 0) + int(counts[g])
        return {i: n for i, n in px.items() if n >= self.min_pixels}

    def scan(self):
        """Debug/oracle helper: what each direction would show (does not count as a step)."""
        return {dr: sorted(self.visible(dr)) for dr in DIRECTIONS}

    # ------------------------------------------------------------------ text helpers
    def _name(self, iid, vis):
        it = self.items[iid]
        where = ""
        for c in self.items:
            if self.items[c].kind in CONTAINERS and c != iid and self.in_container(iid, c):
                where = f", in the {self.items[c].desc}"
        return f"{iid} ({it.desc}{where})"

    def _view_list(self, vis):
        order = sorted(vis, key=lambda i: -math.degrees(math.atan2(-self.pos(i)[0], self.pos(i)[1])))
        return [(i, self._name(i, vis)) for i in order]

    def _describe(self, vis):
        self.last_view, self.view_step = (self.direction, self._view_list(vis)), self.steps
        if not vis:
            return "You see nothing on this part of the table."
        return "You see: " + ", ".join(name for _, name in self.last_view[1]) + "."

    def _holding(self):
        return f"You are holding {self.held} ({self.items[self.held].desc})." if self.held else "Your gripper is empty."

    # ------------------------------------------------------------------ low-level control
    def _set_pan(self, deg):
        self.data.qpos[self._pan_adr] = math.radians(deg)
        self.data.qvel[self._pan_dof] = 0.0

    def _turn_head(self, direction):
        target = DIRECTIONS[direction]
        if self.record:
            start = math.degrees(self.data.qpos[self._pan_adr])
            for k in range(1, 9):
                self._set_pan(start + (target - start) * k / 8)
                for _ in range(self.frame_every):
                    self._sim_step(capture=False)
                self._capture()
        self._set_pan(target)
        self.direction = direction
        mujoco.mj_forward(self.model, self.data)

    def _attach(self, iid):
        a = self._free[iid][0]
        self.held = iid
        self.held_offset = self.data.qpos[a:a + 3] - self.data.mocap_pos[0]
        if self.spec.held_start == iid and self.steps == 0:
            self.held_offset = np.array([0.0, 0.0, 0.0])
        self.held_quat = self.data.qpos[a + 3:a + 7].copy()

    def _release(self):
        self.held = None

    def _teleport(self, iid, xyz):
        a, v = self._free[iid]
        self.data.qpos[a:a + 3] = xyz
        self.data.qpos[a + 3:a + 7] = (1, 0, 0, 0)
        self.data.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def _sim_step(self, capture=True):
        d = self.data
        self._set_pan(math.degrees(d.qpos[self._pan_adr]))  # keep the head still
        if self.held:
            a, v = self._free[self.held]
            d.qpos[a:a + 3] = d.mocap_pos[0] + self.held_offset
            d.qpos[a + 3:a + 7] = self.held_quat
            d.qvel[v:v + 6] = 0
        mujoco.mj_step(self.model, d)
        self._tick = getattr(self, "_tick", 0) + 1
        if capture and self.record and self._tick % self.frame_every == 0:
            self._capture()

    def _move(self, target, speed=1.0):
        start = self.data.mocap_pos[0].copy()
        target = np.asarray(target, dtype=float)
        if self.fast:
            self.data.mocap_pos[0] = target
            self._sim_step()
            return
        n = max(int(np.linalg.norm(target - start) / speed / self.model.opt.timestep), 20)
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)  # smooth start/stop
            self.data.mocap_pos[0] = start + (target - start) * s
            self._sim_step()

    def _settle(self, n):
        for _ in range(min(n, 40) if self.fast else n):
            self._sim_step()

    # ------------------------------------------------------------------ recording
    def _capture(self, hold=1):
        """One video frame: overview camera on the left, head camera + text on the right."""
        import textwrap
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.load_default(size=13)
        except TypeError:  # older Pillow
            font = ImageFont.load_default()
        canvas = Image.new("RGB", (720, 360), (24, 24, 24))
        self.overview.update_scene(self.data, camera="overview")
        canvas.paste(Image.fromarray(self.overview.render()), (0, 0))
        self.renderer.update_scene(self.data, camera="head_cam")
        canvas.paste(Image.fromarray(self.renderer.render()).resize((240, 180)), (480, 0))
        draw = ImageDraw.Draw(canvas)
        y = 186
        lines = [f"head camera: {self.direction}", ""]
        lines += textwrap.wrap(f"Task: {self.spec.instruction}", 36) + [""]
        lines += [f"Step {self.steps}: {self.caption}"]
        lines += textwrap.wrap(self.result_text, 36)
        for line in lines[:12]:
            draw.text((488, y), line, fill=(235, 235, 235), font=font)
            y += 14
        for _ in range(hold):
            self.frames.append(canvas)

    def save_gif(self, path, ms_per_frame=80):
        if self.frames:
            self.frames[0].save(path, save_all=True, append_images=self.frames[1:],
                                duration=ms_per_frame, loop=0, optimize=True)
