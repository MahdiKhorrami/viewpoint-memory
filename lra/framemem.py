"""Visual-memory WRITE POLICIES: which K past frames a policy keeps (the study's variable).

Every policy always sees the current frame. Each past frame carries the same metadata for
every strategy (camera direction, age in steps), so the only thing that differs is WHICH
frames are kept under the same budget K.

  none       no past frames (memoryless baseline)
  recent     the K most recent frames: ActiveArena's best write rule ("one frame per
             action chunk", first-in-first-out), the time-indexed baseline
  uniform    K frames spread evenly over the whole episode (time-indexed, long range)
  viewpoint  one slot per camera direction, overwritten whenever that direction is seen
             again. The current direction's slot is skipped (the current frame already
             shows it), and the K most recently refreshed other directions are kept. The
             viewpoint-indexed memory proposed in the Physical AI Lab's thesis topic.
  event      frames where the gripper state changed (pick/place), plus the first frame;
             the K most recent. Analogue of ActiveArena's event-triggered ("motion") writing
  coverage   greedily keeps the K frames that together show the most distinct (predicted)
             objects, in the spirit of 3D-Mem's co-visibility memory snapshots
  full       every past frame (upper bound, no budget)
"""
import numpy as np

STRATEGIES = ["none", "recent", "uniform", "viewpoint", "event", "coverage", "full"]


def select(strategy, t, K, dirs, preds=None, held=None):
    """Indices (into past frames 0..t-1) of the frames to keep, oldest first.

    dirs:  camera direction index of every frame; dirs[t] (if present) is the current one
    preds: boolean perception predictions per past frame [t, n_labels] (coverage only)
    held:  gripper state per frame (event only)
    """
    if t == 0 or strategy == "none" or K == 0:
        return []
    past = list(range(t))
    if strategy == "full":
        return past
    if strategy == "recent":
        return past[-K:]
    if strategy == "uniform":
        if t <= K:
            return past
        return sorted({int(round(x)) for x in np.linspace(0, t - 1, K)})
    if strategy == "viewpoint":
        cur = int(dirs[t]) if len(dirs) > t else None
        latest = {}
        for i in past:
            latest[int(dirs[i])] = i           # later frames overwrite earlier ones
        latest.pop(cur, None)                  # the current frame covers this direction
        return sorted(sorted(latest.values())[-K:])
    if strategy == "event":
        events = [0] + [i for i in range(1, t) if held[i] != held[i - 1]]
        return events[-K:]
    if strategy == "coverage":
        chosen, covered = [], np.zeros(preds.shape[1], dtype=bool)
        cand = past[::-1]                      # ties go to the most recent frame
        while len(chosen) < min(K, t):
            gains = [(int((preds[i] & ~covered).sum()), i) for i in cand if i not in chosen]
            g, best = max(gains, key=lambda x: x[0])
            if g == 0:                         # nothing new to cover: fill with recent frames
                rest = [i for i in cand if i not in chosen]
                chosen += rest[:min(K, t) - len(chosen)]
                break
            chosen.append(best)
            covered |= preds[best]
        return sorted(chosen)
    raise ValueError(strategy)
