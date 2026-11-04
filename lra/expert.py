"""Discrete action space for learned policies, and the expert they imitate.

The expert has PERFECT MEMORY and PERFECT PERCEPTION of what it has actually seen, but no
privileged knowledge: it never uses the location of anything it has not looked at. It is
the "ideal memory" reference that memory-limited policies try to match.
"""
from .scene import DIRECTIONS

DIRS = list(DIRECTIONS)
ACTIONS = [f"look_{d}" for d in DIRS] + ["pick", "place", "lift"]
N_ACTIONS = len(ACTIONS)


def _angdist(a, b):
    return abs(DIRECTIONS[a] - DIRECTIONS[b])


def execute(env, a):
    """Run discrete action index `a` in the environment. pick/place/lift act on the
    relevant visible object; if there is none the action is invalid (and costs a step)."""
    a = int(a)
    if a < len(DIRS):
        return env.call("look", {"direction": DIRS[a]})
    goals = env.active_goals()
    if ACTIONS[a] == "pick":
        vis = env.visible()
        cand = [o for o, _ in goals if o in vis]
        return env.call("pick", {"object_id": cand[0] if cand else "none"})
    if ACTIONS[a] == "place":
        cont = goals[0][1] if goals else "tray"
        return env.call("place", {"container_id": cont})
    vis = env.visible()
    covers = [i for i in vis if env.items[i].kind == "cover"]
    return env.call("lift", {"cover_id": covers[0] if covers else "none"})


class Expert:
    def __init__(self, env):
        self.env = env
        self.views = []  # (step, direction, frozenset(visible ids))

    def observe(self):
        """Call after reset and after every action."""
        env = self.env
        self.views.append((env.steps, env.direction, frozenset(env.visible())))

    def _last_seen(self, item):
        """Direction where `item` was last seen, unless a later look at that direction no
        longer showed it (then the memory is known to be outdated)."""
        for k in range(len(self.views) - 1, -1, -1):
            _, d, ids = self.views[k]
            if item in ids:
                if any(d2 == d and item not in ids2 for _, d2, ids2 in self.views[k + 1:]):
                    return None
                return d
        return None

    def _look(self, d):
        return DIRS.index(d)

    def _nearest(self, options):
        cur = self.env.direction
        return min(options, key=lambda d: (_angdist(cur, d), DIRS.index(d)))

    def _explore(self):
        cur = self.env.direction
        viewed = {d for _, d, _ in self.views}
        unexplored = [d for d in DIRS if d not in viewed]
        if unexplored:
            return self._look(self._nearest(unexplored))
        last = {d: max(s for s, dd, _ in self.views if dd == d) for d in DIRS}
        others = sorted((d for d in DIRS if d != cur), key=lambda d: (last[d], _angdist(cur, d)))
        return self._look(others[0])

    def act(self):
        env = self.env
        cur, vis = env.direction, self.views[-1][2]
        goals = env.active_goals()
        objs = [o for o, _ in goals]
        cont = goals[0][1] if goals else None
        if env.held:
            if cont in vis:
                return ACTIONS.index("place")
            d = self._last_seen(cont)
            return self._look(d) if d and d != cur else self._explore()
        if any(o in vis for o in objs):
            return ACTIONS.index("pick")
        known = [d for d in (self._last_seen(o) for o in objs) if d and d != cur]
        if known:
            return self._look(self._nearest(known))
        covers = [i for i, it in env.items.items() if it.kind == "cover" and i not in env.parked]
        if any(c in vis for c in covers):
            return ACTIONS.index("lift")
        cdirs = [d for d in (self._last_seen(c) for c in covers) if d and d != cur]
        if cdirs:
            return self._look(self._nearest(cdirs))
        return self._explore()
