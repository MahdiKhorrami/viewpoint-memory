"""The four tasks. Each builder samples a random layout from a seed and returns a TaskSpec.

fetch   - the target starts out of view; find it and the tray.
hidden  - the target is under one of three grey covers; lift covers to find it.
collect - three blue cubes spread over different directions (plus a blue cylinder as a
          distractor); put all cubes in the bin. Tests remembering what is done/left.
stale   - the robot starts holding a purple cube and sees the red cube straight ahead.
          After it first looks away, the red cube is moved somewhere else (silently).
          Tests whether the agent notices that its memory is out of date.
"""
from dataclasses import dataclass, field
import math

from .scene import DIRECTIONS, FOOTPRINT, Item, polar

REGIONS = list(DIRECTIONS)
DISTRACTOR_COLORS = ["blue", "yellow", "orange", "purple", "cyan", "pink", "red"]
OOD_COLORS = ["magenta", "lime", "brown", "navy"]   # never seen in training
OOD_EXTRA_DISTRACTORS = 3                          # denser clutter in the OOD split


@dataclass
class TaskSpec:
    name: str
    instruction: str
    items: list
    budget: int                      # max tool calls
    goals: list                      # [(object_id, container_id), ...] that must all hold
    hidden_under: dict = field(default_factory=dict)   # object_id -> cover_id
    held_start: str = None           # object id held at the start
    stale_target: str = None         # object that moves after the agent first looks away


class Layout:
    """Rejection-samples non-overlapping table positions inside a chosen direction."""

    def __init__(self, rng):
        self.rng = rng
        self.placed = []  # (xy, footprint)

    def spot(self, regions, kind, r_range=None, jitter=7.0):
        """Free spot in one direction (str) or in any of several (list, tried in random order)."""
        if isinstance(regions, str):
            regions = [regions]
        for region in [regions[i] for i in self.rng.permutation(len(regions))]:
            xy = self._spot(region, kind, r_range, jitter)
            if xy is not None:
                return xy
        raise RuntimeError(f"no free spot for {kind} in {regions}")

    def _spot(self, region, kind, r_range, jitter):
        fp = FOOTPRINT[kind]
        if kind in ("tray", "bin"):  # big items stay near the middle of their direction
            r_range, jitter = r_range or (0.60, 0.72), min(jitter, 3.0)
        elif r_range is None:
            r_range = (0.55, 0.85)
        for _ in range(500):
            xy = polar(self.rng.uniform(*r_range), DIRECTIONS[region] + self.rng.uniform(-jitter, jitter))
            if all(math.dist(xy, p) >= fp + q + 0.02 for p, q in self.placed):
                self.placed.append((xy, fp))
                return xy
        return None


class Ids:
    """Neutral, shuffled ids (o1, o2, ...) so names carry no hint about the task."""

    def __init__(self, rng, n=12):
        self.pool = [f"o{i}" for i in rng.permutation(n) + 1]

    # 12 ids are enough for the densest (OOD) layouts: at most 2 + 2 + 3 + 3 objects

    def next(self):
        return self.pool.pop()


def _pick(rng, seq, k=1):
    seq = list(seq)
    out = [seq[i] for i in rng.permutation(len(seq))[:k]]
    return out if k > 1 else out[0]


def _distractors(rng, lay, ids, n, exclude_colors, regions=REGIONS, ood=False):
    pool = DISTRACTOR_COLORS + (OOD_COLORS if ood else [])
    colors = [c for c in pool if c not in exclude_colors]
    n = n + (OOD_EXTRA_DISTRACTORS if ood else 0)
    items = []
    for c in _pick(rng, colors, n) if n > 1 else [_pick(rng, colors)]:
        kinds = ["cube", "cylinder", "box"] if ood else ["cube", "cylinder"]
        kind = kinds[int(rng.integers(len(kinds)))] if ood else ("cube" if rng.random() < 0.6 else "cylinder")
        items.append(Item(ids.next(), kind, c, lay.spot(list(regions), kind)))
    return items


def fetch(rng, ood=False):
    lay, ids = Layout(rng), Ids(rng)
    t_region = _pick(rng, [r for r in REGIONS if r != "center"])
    target = Item(ids.next(), "cube", "red", lay.spot(t_region, "cube"))
    tray = Item("tray", "tray", "green", lay.spot([r for r in REGIONS if r != t_region], "tray"))
    items = [target, tray] + _distractors(rng, lay, ids, 3, {"red"}, ood=ood)
    return TaskSpec("fetch", "Put the red cube in the green tray.", items, budget=15,
                    goals=[(target.id, "tray")])


def hidden(rng, ood=False):
    lay, ids = Layout(rng), Ids(rng)
    cover_regions = _pick(rng, REGIONS, 3)
    covers = [Item(f"c{i + 1}", "cover", "grey", lay.spot(r, "cover", r_range=(0.60, 0.80), jitter=3.0))
              for i, r in enumerate(cover_regions)]
    order = rng.permutation(3)
    target = Item(ids.next(), "cube", "yellow", covers[order[0]].xy)
    decoy_color = _pick(rng, ["orange", "purple", "cyan", "pink"])
    decoy = Item(ids.next(), "cube", decoy_color, covers[order[1]].xy)
    tray = Item("tray", "tray", "green", lay.spot(REGIONS, "tray"))
    items = covers + [target, decoy, tray] + _distractors(rng, lay, ids, 2, {"yellow", decoy_color}, ood=ood)
    return TaskSpec("hidden", "Put the yellow cube in the green tray.", items, budget=20,
                    goals=[(target.id, "tray")],
                    hidden_under={target.id: covers[order[0]].id, decoy.id: covers[order[1]].id})


def collect(rng, ood=False):
    lay, ids = Layout(rng), Ids(rng)
    cubes = [Item(ids.next(), "cube", "blue", lay.spot(r, "cube")) for r in _pick(rng, REGIONS, 3)]
    bin_ = Item("bin", "bin", "white", lay.spot(REGIONS, "bin"))
    blue_cyl = Item(ids.next(), "cylinder", "blue", lay.spot(REGIONS, "cylinder"))
    items = cubes + [bin_, blue_cyl] + _distractors(rng, lay, ids, 2, {"blue"}, ood=ood)
    return TaskSpec("collect", "Put all the blue cubes in the white bin.", items, budget=30,
                    goals=[(c.id, "bin") for c in cubes])


def stale(rng, ood=False):
    lay, ids = Layout(rng), Ids(rng)
    held = Item(ids.next(), "cube", "purple", (0.0, -0.25))  # starts in the gripper
    target = Item(ids.next(), "cube", "red", lay.spot("center", "cube"))
    tray = Item("tray", "tray", "green", lay.spot([r for r in REGIONS if r != "center"], "tray"))
    items = [held, target, tray] + _distractors(rng, lay, ids, 2, {"red", "purple"}, ood=ood)
    return TaskSpec("stale", "Put the purple cube in the green tray, then put the red cube in the green tray.",
                    items, budget=20, goals=[(held.id, "tray"), (target.id, "tray")],
                    held_start=held.id, stale_target=target.id)


TASKS = {"fetch": fetch, "hidden": hidden, "collect": collect, "stale": stale}
