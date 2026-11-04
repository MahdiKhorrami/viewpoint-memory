# Index by space or by time? Visual memory for active-perception robot policies

A robot whose camera sees only part of its workspace has to remember what it saw elsewhere.
Current memory-augmented VLA policies keep past frames **by time**: ActiveArena, for example,
writes one frame per action chunk and keeps the most recent 6–12 (Li et al., 2026). The
Physical AI Lab at RWTH Aachen has proposed indexing memory **by viewpoint** instead. This
repository is a small, controlled testbed for that question:

> **With the same budget of K remembered frames, which frames should an active-perception
> policy keep — the most recent ones, frames spread over time, one frame per viewpoint, or the
> frames showing the most objects? And which choice holds up when the scene changes or the
> visuals shift out of distribution?**

Everything except the memory write policy is held fixed: the same demonstrations, the same
frozen visual encoder, the same policy architecture, and the same metadata (camera direction
and age) on every remembered frame.

**Short answer from the full run:** keep one frame per viewpoint. With two remembered frames,
viewpoint-indexed memory succeeds in 98 % of held-out episodes, against 89–92 % for time-,
event- and content-indexed memory. It matches time-indexed memory with half the frames. Under
a lighting/colour shift, all memory designs fail together, because perception breaks first.

## Why this question

- **ActiveArena** (Li et al., 2026, arXiv:2609.24124) compares memory *write rules* for active
  perception. Uniform-in-time writing ("chunk") clearly beats event-triggered writing (62.97 vs
  28.11 % ID). Every policy still loses about 15 points out of distribution, and the authors
  name better multimodal memory as future work. Memory there is indexed only by time.
- **MemER** (Sridhar et al., ICLR 2026) lets a high-level policy choose keyframes. It names as a
  limitation that frames can be added but never deleted. A viewpoint-indexed memory has a natural
  deletion rule: a new view of a direction overwrites the old one.
- **SPARKS** in EgoMI (Yu et al., 2025) picks keyframes by viewpoint novelty and recency.
  **3D-Mem** (Yang et al., CVPR 2025) keeps "memory snapshots" that cover co-visible objects.
  Neither is compared against time-indexed memory under an equal frame budget, or against a
  changing scene.

## Hypotheses

- **H1 (coverage):** for K smaller than the number of viewpoints, viewpoint-indexed memory beats
  time-indexed memory on tasks that need to recall several places (fetch, collect).
- **H2 (staleness):** when an object moves after it was seen (`stale` task), overwriting by
  viewpoint beats keeping frames by time or by content, which can retain outdated evidence.
- **H3 (robustness):** the ID→OOD drop depends on the write policy (exploratory).

## Setup

**Environment** (MuJoCo, `lra/`): a robot at the centre of a round table, with a head camera
facing one of five directions. Each small object is visible from exactly one direction.
Actions: `look(direction)`, `pick`, `place`, `lift`, where pick/place/lift act on the relevant
visible object and grasping is scripted. Four task families:

| task | what it requires |
|---|---|
| `fetch` | find a target that starts out of view, then find the tray |
| `hidden` | the target is under one of three grey covers |
| `collect` | three targets in different directions, plus a same-colour decoy |
| `stale` | the target is seen, then silently moved once the robot looks away |

**Evaluation splits**, following ActiveArena's ID/OOD protocol, with the OOD shift also split
into its two factors:
- `id`: the training conditions.
- `ood_light`: new table and floor colours and randomised lighting.
- `ood_clutter`: three extra distractors, with colours (navy, lime, magenta, brown) and a shape
  (flat box) never seen in training.
- `ood`: both shifts together.

**Expert:** has perfect memory and perfect perception of *what it has seen*, and no privileged
knowledge (`lra/expert.py`). It solves 100 % of episodes in both splits.

**Learning** (`lra/learn.py`, PyTorch):
1. Demonstrations come from the expert, with 15 % random actions injected (DART-style noise).
   Labels are always the expert's actions.
2. A small CNN frame encoder is trained on multi-label perception (colour/shape of objects,
   containers, covers), then frozen.
3. A transformer memory policy is trained by behaviour cloning, over
   `[task + gripper state, current frame, K memory frames]`. Each frame token is the frozen
   embedding plus camera direction and age.
4. Closed-loop evaluation runs on held-out layouts in both splits, with 3 training seeds per
   condition.

**Write policies compared** (`lra/framemem.py`):

| name | keeps |
|---|---|
| `none` | no past frames |
| `recent` | the K latest frames (ActiveArena's best rule, time-indexed) |
| `uniform` | K frames spread evenly over the episode (time-indexed, long range) |
| `event` | frames where the gripper state changed (ActiveArena's event-triggered writing) |
| `viewpoint` | the latest frame of each other direction, overwritten on revisit; the K most recently refreshed |
| `coverage` | the K frames that together show the most distinct objects (3D-Mem-style) |
| `full` | every past frame (upper bound) |

## Run it

```
python -m pip install -r requirements.txt
python scripts/study.py --quick        # 10-minute smoke test of the whole pipeline
python scripts/study.py                # full study: 51 trained policies, about 8.5 hours on a 12-thread laptop CPU
```

Results go to `study/full/report/`: `summary.md`, `success_vs_budget.png`,
`success_by_task.png`, and videos of the same `stale` episode under two write policies. The
summary also has a perception check of the frozen encoder on every split, which separates
perception failures from memory failures. Every stage resumes where it stopped.

## Results

Full run: 51 trained policies (7 write policies x budgets K = 1, 2, 4 x 3 training seeds),
each evaluated on 100 held-out layouts per split. Numbers are success rates in %, given as the
mean ± std over the 3 training seeds.

![success vs memory budget](docs/success_vs_budget.png)

**In-distribution success by memory budget**

| write policy | K=1 | K=2 | K=4 |
|---|---|---|---|
| expert (perfect memory) | 100 | 100 | 100 |
| none (current frame only) | 66 ± 2 | 66 ± 2 | 66 ± 2 |
| recent (time-indexed, ActiveArena-style) | 76 ± 5 | 89 ± 1 | 99 ± 0 |
| uniform (time-indexed, long range) | 82 ± 2 | 92 ± 1 | 98 ± 1 |
| event (gripper events) | 91 ± 3 | 91 ± 0 | 93 ± 2 |
| **viewpoint** | **89 ± 1** | **98 ± 2** | **100 ± 0** |
| coverage (3D-Mem-style) | 77 ± 2 | 92 ± 2 | 98 ± 0 |
| full (all past frames) | 73 ± 4 | 73 ± 4 | 73 ± 4 |

**Findings**

1. **Viewpoint-indexed memory is the most frame-efficient.** With two remembered frames it
   reaches 98 % in distribution, against 89–92 % for time-, event- and content-indexed memory.
   It matches time-indexed memory with half the frames: viewpoint K=1 ≈ recent K=2 (89 vs 89 %),
   and viewpoint K=2 ≈ recent K=4 (98 vs 99 %). Offline action accuracy gives the same ranking
   at every budget (K=2: viewpoint 0.98, coverage 0.95, recent 0.94, event 0.93, uniform 0.91).
2. **The gain is largest when several places must be remembered.** On `collect` at K=2,
   viewpoint reaches 99 %, against 79–85 % for the other write policies.
3. **Near-expert efficiency.** At K=2 viewpoint memory needs 8.4 steps and 4.6 looks per
   episode, against 8.1 and 4.3 for the perfect-memory expert. The other write policies need
   9.5–9.9 steps, and no memory needs 13.1.
4. **Outdated memories.** At K=2 every budgeted memory solves `stale` (97–100 %). But the
   long-range time- and event-indexed memories go back to the moved object's old spot more than
   twice as often (0.48–0.51 looks per episode) as viewpoint memory and the expert (0.20 each).
5. **Event-triggered writing does not scale with capacity.** It is strong with one frame (91 %)
   but gains almost nothing from more slots (93 % at K=4), where it falls behind every other
   write policy. ActiveArena likewise found event-triggered writing worse than uniform writing.
6. **More frames is not better.** The policy that sees every past frame reaches only 73 %, below
   every budgeted memory. Its offline accuracy (0.85) equals the memoryless policy's: under the
   same training budget it did not learn to use its history. Choosing a few frames acts as a
   useful inductive bias.
7. **Out of distribution, perception is the bottleneck.** New clutter costs 1–8 points. New
   lighting and colours cut the from-scratch encoder's F1 on task objects from 0.99 to 0.69,
   and every policy falls to 9–15 % success, whatever its memory. Under the combined shift, the
   differences between write policies are within seed noise. Memory design only pays off out of
   distribution once perception is robust, for example with a pretrained encoder.

| split (K=2) | none | recent | uniform | event | viewpoint | coverage | full |
|---|---|---|---|---|---|---|---|
| ID | 66 | 89 | 92 | 91 | **98** | 92 | 73 |
| new clutter | 71 | 87 | 88 | 86 | **90** | 89 | 75 |
| new lighting/colours | 10 | 12 | 15 | 15 | 11 | 15 | 9 |
| both | 18 | 20 | 29 | 25 | 24 | 25 | 17 |

| perception (frozen encoder) | ID | new clutter | new lighting/colours | both |
|---|---|---|---|---|
| F1, task objects | 0.99 | 0.87 | 0.69 | 0.60 |

The same held-out episode with two remembered frames under time-indexed and viewpoint memory.
It was picked automatically as one where viewpoint memory succeeds and recent memory fails:

| recent (time-indexed), K=2 | viewpoint, K=2 |
|---|---|
| ![recent](docs/recent_K2.gif) | ![viewpoint](docs/viewpoint_K2.gif) |

**Caveat on the design:** the robot has five discrete camera directions, which makes viewpoint
indexing exact. With continuous head motion, viewpoints would have to be binned or clustered
(e.g. by camera pose), which is the next thing to test.

## Limitations

Simulation only. Actions are tool-level (look/pick/place/lift) with scripted grasping, so the
study isolates *where to look and what to remember*, not low-level control. The encoder is a
small CNN, not a pretrained VLM. The natural next step is to test the same write policies inside
a VLA on ActiveArena and on real robots.

## Also included: language-model planners with text memory

`scripts/run_eval.py` runs a zero-shot language-model planner (via Ollama) on the same tasks.
It uses five text-memory variants, including a viewpoint-indexed one and model-written notes.
See `lra/agent.py` and `lra/memory.py`.

## References

- Li et al. ActiveArena: Benchmarking and Understanding Active Perception in Robotic Manipulation. arXiv:2609.24124, 2026.
- Sridhar, Pan, Sharma, Finn. Scaling up Memory for Robotic Control via Experience Retrieval (MemER). ICLR 2026.
- Yu et al. EgoMI: Learning Active Vision and Whole-Body Manipulation from Egocentric Human Demonstrations. arXiv:2511.00153, 2025.
- Yang et al. 3D-Mem: 3D Scene Memory for Embodied Exploration and Reasoning. CVPR 2025.
- Laskey et al. DART: Noise Injection for Robust Imitation Learning. CoRL 2017.
