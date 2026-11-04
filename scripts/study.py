"""The visual-memory study, end to end. Every stage skips work that is already done, so you
can stop it and run the same command again to continue.

    python scripts/study.py --quick        # ~10 min smoke test of the whole pipeline
    python scripts/study.py                # the full study (about 1-3 hours on a laptop CPU)
    python scripts/study.py --stage report # only rebuild tables and figures

Stages: data -> encoder -> probe -> policies -> eval -> report -> videos
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

FULL = dict(n_train=1500, eps=0.15, enc_epochs=12, pol_epochs=15, Ks=[1, 2, 4], seeds=[0, 1, 2], n_eval=25, n_probe=20)
QUICK = dict(n_train=40, eps=0.15, enc_epochs=2, pol_epochs=3, Ks=[2], seeds=[0], n_eval=3, n_probe=2)
MEDIUM = dict(n_train=300, eps=0.15, enc_epochs=12, pol_epochs=12, Ks=[2], seeds=[0], n_eval=10, n_probe=10)
PRESETS = {"quick": QUICK, "medium": MEDIUM, "full": FULL}
MEMORY = ["recent", "uniform", "event", "viewpoint", "coverage"]  # budgeted write policies
SPLITS = {"id": 100000, "ood": 200000, "ood_light": 300000, "ood_clutter": 400000}  # eval seed offsets
OBS = (96, 72)


def conditions(cfg):
    conds = [("none", 0, s) for s in cfg["seeds"]] + [("full", 0, s) for s in cfg["seeds"]]
    conds += [(m, K, s) for m in MEMORY for K in cfg["Ks"] for s in cfg["seeds"]]
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="same as --preset quick")
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--stage", default="all", help="data|encoder|probe|policies|eval|report|videos|all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    a = ap.parse_args()
    preset = "quick" if a.quick else a.preset
    cfg = PRESETS[preset]
    root = a.out or os.path.join("study", preset)
    paths = {k: os.path.join(root, k) for k in ("data", "models", "eval", "report")}
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    log_f = open(os.path.join(root, "log.txt"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    stages = ["data", "encoder", "probe", "policies", "eval", "report", "videos"] if a.stage == "all" else [a.stage]
    import numpy as np
    import torch
    from lra import learn
    from lra.tasks import TASKS
    torch.set_num_threads(os.cpu_count() or 4)
    data_path = os.path.join(paths["data"], "train.npz")
    enc_path = os.path.join(paths["models"], "encoder.pt")
    stats_path = os.path.join(paths["models"], "emb_stats.pt")
    eval_path = os.path.join(paths["eval"], "eval.jsonl")
    log(f"config: {json.dumps(cfg)} | workers {a.workers} | output {root}")

    if "data" in stages and not os.path.exists(data_path):
        log("STAGE data: expert demonstrations (in-distribution visuals)")
        learn.generate(data_path, list(TASKS), cfg["n_train"], seed0=0, eps=cfg["eps"], obs_size=OBS,
                       workers=a.workers, log=log)

    d = None
    if ("encoder" in stages and not os.path.exists(stats_path)) or \
            ("policies" in stages and not os.path.exists(os.path.join(paths["models"], "embeddings.pt"))):
        d = learn.load_data(data_path)

    if "encoder" in stages and not os.path.exists(stats_path):
        log("STAGE encoder: frame encoder (multi-label perception), then frozen")
        model = learn.train_encoder(d, enc_path, epochs=cfg["enc_epochs"], log=log)
        E, _ = learn.encode_all(model, d["frames"])
        torch.save({"mean": E.mean(0), "std": E.std(0) + 1e-5}, stats_path)

    probe_path = os.path.join(paths["models"], "encoder_probe.json")
    if "probe" in stages and not os.path.exists(probe_path):
        log("STAGE probe: perception accuracy of the frozen encoder on every split")
        model = learn.FrameEncoder(hw=(OBS[1], OBS[0]))
        model.load_state_dict(torch.load(enc_path))
        res = {}
        seen = np.load(data_path)["labels"].any(0)  # score only object classes that exist in training
        for split, off in SPLITS.items():
            pp = os.path.join(paths["data"], f"probe_{split}.npz")
            if not os.path.exists(pp):
                learn.generate(pp, list(TASKS), cfg["n_probe"], seed0=off + 50000, eps=0.0, visual=split,
                               obs_size=OBS, workers=a.workers, log=lambda m: None)
            pd = learn.load_data(pp)
            fr, lb = torch.from_numpy(pd["frames"]), torch.from_numpy(pd["labels"].astype(np.float32))
            res[split] = learn.encoder_accuracy(model, fr, lb)
            res[split]["f1_seen"] = learn.encoder_accuracy(model, fr, lb, mask=torch.from_numpy(seen))["f1"]
            log(f"  {split:12s} F1 (task objects) {res[split]['f1_task']:.3f} | F1 (seen classes) "
                f"{res[split]['f1_seen']:.3f} | all labels right {res[split]['exact']:.3f}")
        with open(probe_path, "w") as f:
            json.dump(res, f, indent=1)

    if "policies" in stages:
        log("STAGE policies: one memory policy per (write policy, K, training seed)")
        model = learn.FrameEncoder(hw=(OBS[1], OBS[0]))
        model.load_state_dict(torch.load(enc_path))
        emb_path = os.path.join(paths["models"], "embeddings.pt")
        if not os.path.exists(emb_path):
            E, preds = learn.encode_all(model, d["frames"])
            st = torch.load(stats_path)
            torch.save({"E": (E - st["mean"]) / st["std"], "preds": torch.from_numpy(preds)}, emb_path)
        jobs = [(s_, K, seed, os.path.join(paths["models"], f"policy_{s_}_K{K}_s{seed}.pt"))
                for s_, K, seed in sorted(conditions(cfg), key=lambda c: c[0] != "full")]  # longest first
        jobs = [j for j in jobs if not os.path.exists(j[3])]
        log(f"  {len(jobs)} policies to train")
        if jobs:
            learn.train_policies_parallel(jobs, data_path, emb_path, cfg["pol_epochs"], a.workers, log=log)

    if "eval" in stages and not os.path.exists(eval_path):
        log("STAGE eval: closed-loop rollouts on held-out layouts, ID and OOD")
        jobs = [(t, off + i, split) for split, off in SPLITS.items() for t in TASKS for i in range(cfg["n_eval"])]
        conds = [("expert", 0, 0)] + conditions(cfg)
        learn.evaluate(conds, paths["models"], jobs, eval_path, obs_size=OBS, workers=a.workers, log=log)

    if "report" in stages and os.path.exists(eval_path):
        log("STAGE report")
        report(eval_path, paths["report"], cfg, log)

    if "videos" in stages and os.path.exists(eval_path):
        log("STAGE videos: the same episode under recent vs viewpoint memory")
        videos(paths, cfg, log)
    log("done")


# ---------------------------------------------------------------------------- report
def _load(eval_path):
    with open(eval_path) as f:
        return [json.loads(line) for line in f]


def report(eval_path, out, cfg, log):
    import numpy as np
    rows = _load(eval_path)
    tasks = ["fetch", "hidden", "collect", "stale"]

    def agg(filt):
        """mean success over episodes, and std over training seeds."""
        by_seed = defaultdict(list)
        for r in rows:
            if filt(r):
                by_seed[r["train_seed"]].append(r["success"])
        if not by_seed:
            return None, None, 0
        per_seed = [np.mean(v) for v in by_seed.values()]
        return float(np.mean(per_seed)), float(np.std(per_seed)), sum(len(v) for v in by_seed.values())

    def cell(strategy, K, split, task=None):
        m, s, n = agg(lambda r: r["strategy"] == strategy and r["K"] == K and r["split"] == split
                      and (task is None or r["task"] == task))
        return "-" if m is None else (f"{100 * m:.0f} ± {100 * s:.0f}" if len(cfg["seeds"]) > 1 else f"{100 * m:.0f}")

    lines = ["# Visual memory study: results", "",
             f"Success rate in % (mean over {len(cfg['seeds'])} training seeds ± std; "
             f"{cfg['n_eval']} held-out layouts per task and split).", ""]
    Ks = cfg["Ks"]
    for split in ("id", "ood"):
        lines += [f"## {split.upper()}: success by memory budget K (all four tasks)", "",
                  "| write policy | " + " | ".join(f"K={K}" for K in Ks) + " |", "|---" * (len(Ks) + 1) + "|"]
        lines.append("| expert (perfect memory) | " + " | ".join(cell("expert", 0, split) for _ in Ks) + " |")
        lines.append("| none (current frame only) | " + " | ".join(cell("none", 0, split) for _ in Ks) + " |")
        for m in MEMORY:
            lines.append(f"| {m} | " + " | ".join(cell(m, K, split) for K in Ks) + " |")
        lines.append("| full (all frames) | " + " | ".join(cell("full", 0, split) for _ in Ks) + " |")
        lines.append("")
    Kmid = 2 if 2 in Ks else Ks[0]
    for split in ("id", "ood"):
        lines += [f"## {split.upper()}: success by task at K={Kmid}", "",
                  "| write policy | " + " | ".join(tasks) + " |", "|---" * (len(tasks) + 1) + "|"]
        for name, K in [("none", 0)] + [(m, Kmid) for m in MEMORY] + [("full", 0)]:
            lines.append(f"| {name} | " + " | ".join(cell(name, K, split, t) for t in tasks) + " |")
        lines.append("")
    lines += [f"## Where does the OOD drop come from? Success by split at K={Kmid}", "",
              "| write policy | ID | new lighting/colours | new clutter | both (OOD) |", "|---|---|---|---|---|"]
    for name, K in [("expert", 0), ("none", 0)] + [(m, Kmid) for m in MEMORY] + [("full", 0)]:
        lines.append(f"| {name} | " + " | ".join(cell(name, K, sp) for sp in ("id", "ood_light", "ood_clutter", "ood")) + " |")
    lines.append("")
    lines += [f"## Behaviour at K={Kmid} (ID, averages per episode)", "",
              "| write policy | steps | looks | invalid actions | looks at the moved object's old spot (stale) |",
              "|---|---|---|---|---|"]
    for name, K in [("expert", 0), ("none", 0)] + [(m, Kmid) for m in MEMORY] + [("full", 0)]:
        sel = [r for r in rows if r["strategy"] == name and r["K"] == K and r["split"] == "id"]
        st = [r["stale_revisit"] for r in sel if r["task"] == "stale"]
        if sel:
            lines.append(f"| {name} | {np.mean([r['steps'] for r in sel]):.1f} | {np.mean([r['look'] for r in sel]):.1f} | "
                         f"{np.mean([r['invalid'] for r in sel]):.1f} | {np.mean(st) if st else float('nan'):.2f} |")
    probe = os.path.join(os.path.dirname(out), "models", "encoder_probe.json")
    if os.path.exists(probe):
        with open(probe) as f:
            pr = json.load(f)
        lines += ["", "## Perception: frozen encoder on each split (expert episodes)", "",
                  "| split | F1, task objects | F1, object classes seen in training | all labels right |",
                  "|---|---|---|---|"]
        lines += [f"| {k} | {v['f1_task']:.2f} | {v['f1_seen']:.2f} | {v['exact']:.2f} |" for k, v in pr.items()]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text)
    print(text)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("  (pip install matplotlib for figures)")
        return
    colors = {"recent": "#1f77b4", "uniform": "#ff7f0e", "event": "#8c564b", "viewpoint": "#2ca02c", "coverage": "#9467bd"}
    titles = {"id": "in-distribution", "ood_clutter": "new clutter", "ood_light": "new lighting/colours",
              "ood": "out-of-distribution (both)"}
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8), sharey=True)
    for ax, split in zip(axes, titles):
        for m in MEMORY:
            ms = [agg(lambda r, K=K: r["strategy"] == m and r["K"] == K and r["split"] == split) for K in Ks]
            ax.errorbar(Ks, [100 * x[0] for x in ms], yerr=[100 * x[1] for x in ms], label=m,
                        color=colors[m], marker="o", capsize=3)
        for name, ls in (("none", ":"), ("full", "--")):
            v = agg(lambda r, n=name: r["strategy"] == n and r["split"] == split)[0]
            if v is not None:
                ax.axhline(100 * v, color="grey", ls=ls, label=f"{name}")
        ax.set_title(titles[split])
        ax.set_xlabel("memory budget K (past frames kept)")
        ax.set_xticks(Ks)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success rate (%)")
    axes[-1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "success_vs_budget.png"), dpi=160)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    names = ["none"] + MEMORY + ["full"]
    w = 0.8 / len(names)
    for ax, split in zip(axes, ("id", "ood")):
        for j, name in enumerate(names):
            K = Kmid if name in MEMORY else 0
            vals = [agg(lambda r, t=t: r["strategy"] == name and r["K"] == K and r["split"] == split and r["task"] == t) for t in tasks]
            ax.bar(np.arange(len(tasks)) + (j - len(names) / 2 + 0.5) * w, [100 * (v[0] or 0) for v in vals], w,
                   yerr=[100 * (v[1] or 0) for v in vals], label=name, color=colors.get(name, "#bbbbbb" if name == "none" else "#555555"),
                   capsize=2)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks)
        ax.set_title(("in-distribution" if split == "id" else "out-of-distribution") + f", K={Kmid}")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("success rate (%)")
    axes[1].legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "success_by_task.png"), dpi=160)
    log(f"  wrote {out}/summary.md, success_vs_budget.png, success_by_task.png")


def videos(paths, cfg, log):
    import numpy as np
    import torch
    from lra import learn
    from lra.env import TabletopEnv
    from lra.expert import execute
    K = 2 if 2 in cfg["Ks"] else cfg["Ks"][0]
    enc = learn.FrameEncoder(hw=(OBS[1], OBS[0]))
    enc.load_state_dict(torch.load(os.path.join(paths["models"], "encoder.pt")))
    enc.eval()
    st = torch.load(os.path.join(paths["models"], "emb_stats.pt"))
    rows = _load(os.path.join(paths["eval"], "eval.jsonl"))

    def outcome(strategy, success):
        return {(r["task"], r["seed"]) for r in rows if r["strategy"] == strategy and r["K"] == K
                and r["split"] == "id" and r["train_seed"] == 0 and r["success"] == success}
    # an in-distribution episode where viewpoint memory succeeds and recent memory fails
    both = outcome("viewpoint", True) & outcome("recent", False)
    pick = sorted(both, key=lambda x: (["collect", "fetch", "hidden", "stale"].index(x[0]), x[1]))
    task, seed = pick[0] if pick else ("collect", 100000)
    env = TabletopEnv(record=True, obs_size=OBS)
    for strategy in ("recent", "viewpoint"):
        pol = learn.MemoryPolicy()
        pol.load_state_dict(torch.load(os.path.join(paths["models"], f"policy_{strategy}_K{K}_s0.pt")))
        pol.eval()
        agent = learn.LivePolicy(enc, st["mean"], st["std"], pol, strategy, K)
        env.reset(task, seed, visual="id")
        agent.reset()
        while not env.done:
            execute(env, agent.act(env))
        p = os.path.join(paths["report"], f"{task}_{seed}_{strategy}_K{K}.gif")
        env.save_gif(p)
        log(f"  {p}: {'success' if env.reason == 'success' else 'fail'} in {env.steps} steps")
    env.close()


if __name__ == "__main__":
    main()
