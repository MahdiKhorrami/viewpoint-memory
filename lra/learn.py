"""Learned policies for the memory study: data generation, frame encoder, memory policy,
training and closed-loop evaluation.

Design (kept deliberately simple so the ONLY variable is the memory write policy):
  1. Demonstrations: the perfect-memory expert, with 15% random actions injected (DART-style
     noise, so the data also covers recovery from mistakes). Labels are always the expert's.
  2. Frame encoder: a small CNN trained once to recognise what is in a frame (multi-label:
     colour/shape of free objects, objects inside containers, tray, bin, cover). Frozen
     afterwards, so every memory strategy uses identical perception (like a frozen VLM
     backbone in a VLA).
  3. Memory policy: a small transformer over [global token, current frame, K memory frames].
     Each frame token = frozen embedding + camera direction + age. Trained by behaviour
     cloning, once per (write policy, K, training seed).
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import framemem
from .env import TabletopEnv
from .expert import ACTIONS, DIRS, N_ACTIONS, Expert, execute
from .scene import CONTAINERS
from .tasks import TASKS

TASK_NAMES = list(TASKS)
OBJ_COLORS = ["red", "blue", "yellow", "orange", "purple", "cyan", "pink", "magenta", "lime", "brown", "navy"]
KINDS = ["cube", "cylinder", "box"]
LABELS = ([f"free_{c}_{k}" for c in OBJ_COLORS for k in KINDS] + [f"in_{c}" for c in OBJ_COLORS]
          + ["tray", "bin", "cover"])
N_LABELS = len(LABELS)
HELD = ["none"] + OBJ_COLORS
N_GLOB = len(TASK_NAMES) + len(HELD) + len(DIRS) + 1
TOK_EXTRA = len(DIRS) + 2  # direction one-hot, age, is-current


# ---------------------------------------------------------------------------- data generation
def frame_labels(env, vis):
    y = np.zeros(N_LABELS, dtype=bool)
    for i in vis:
        it = env.items[i]
        if it.kind in CONTAINERS:
            y[LABELS.index(it.kind)] = True
        elif it.kind == "cover":
            y[LABELS.index("cover")] = True
        elif any(env.items[c].kind in CONTAINERS and env.in_container(i, c) for c in env.items):
            y[LABELS.index(f"in_{it.color}")] = True
        else:
            y[LABELS.index(f"free_{it.color}_{it.kind}")] = True
    return y


def held_index(env):
    return HELD.index(env.items[env.held].color) if env.held else 0


def _gen_worker(args):
    jobs, eps, visual, obs_size = args
    torch.set_num_threads(1)
    env = TabletopEnv(fast=True, obs_size=obs_size)
    out = []
    for task, seed in jobs:
        rng = np.random.default_rng(seed + 12345)
        env.reset(task, seed, visual=visual)
        ex = Expert(env)
        ex.observe()
        rec = {k: [] for k in ("frames", "dirs", "held", "stepf", "action", "labels")}
        while not env.done:
            vis = set(env.visible())
            rec["frames"].append(env.obs_frame())
            rec["dirs"].append(DIRS.index(env.direction))
            rec["held"].append(held_index(env))
            rec["stepf"].append(env.steps / env.spec.budget)
            rec["labels"].append(frame_labels(env, vis))
            a = ex.act()
            rec["action"].append(a)
            execute(env, a if rng.random() >= eps else int(rng.integers(N_ACTIONS)))
            ex.observe()
        out.append((task, seed, env.reason == "success", {k: np.array(v) for k, v in rec.items()}))
    env.close()
    return out


def generate(path, tasks, n_per_task, seed0=0, eps=0.15, visual="id", obs_size=(96, 72), workers=4, log=print):
    jobs = [(t, seed0 + s) for s in range(n_per_task) for t in tasks]
    chunks = [jobs[i::workers * 4] for i in range(workers * 4)]
    t0 = time.time()
    results = []
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, res in enumerate(pool.imap_unordered(_gen_worker, [(c, eps, visual, obs_size) for c in chunks]), 1):
                results += res
                log(f"  data: {k}/{len(chunks)} chunks ({time.time() - t0:.0f}s)")
    else:
        for c in chunks:
            results += _gen_worker((c, eps, visual, obs_size))
    results.sort(key=lambda r: (TASK_NAMES.index(r[0]), r[1]))
    cat = {k: np.concatenate([r[3][k] for r in results]) for k in results[0][3]}
    lens = np.array([len(r[3]["action"]) for r in results])
    np.savez_compressed(path, **cat, ep_len=lens, ep_start=np.r_[0, np.cumsum(lens)[:-1]],
                        ep_task=np.array([TASK_NAMES.index(r[0]) for r in results]),
                        ep_seed=np.array([r[1] for r in results]),
                        ep_success=np.array([r[2] for r in results]))
    log(f"  saved {path}: {len(results)} episodes, {len(cat['action'])} frames, "
        f"expert success with noise {np.mean([r[2] for r in results]):.2f}")


def load_data(path, frames=True):
    z = np.load(path)
    d = {k: z[k] for k in z.files if frames or k != "frames"}
    d["task"] = np.repeat(d["ep_task"], d["ep_len"])
    d["ep_of"] = np.repeat(np.arange(len(d["ep_len"])), d["ep_len"])
    d["t_local"] = np.arange(len(d["action"])) - np.repeat(d["ep_start"], d["ep_len"])
    return d


# ---------------------------------------------------------------------------- models
class FrameEncoder(nn.Module):
    def __init__(self, hw=(72, 96), dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.GroupNorm(8, 128), nn.GELU())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, 3, *hw)).numel()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, 256), nn.GELU(), nn.Linear(256, dim))
        self.head = nn.Linear(dim, N_LABELS)

    def embed(self, x):  # x: uint8 [B, H, W, 3]
        x = x.permute(0, 3, 1, 2).float() / 255.0
        return self.fc(self.conv(x))

    def forward(self, x):
        e = self.embed(x)
        return e, self.head(F.gelu(e))


class MemoryPolicy(nn.Module):
    def __init__(self, emb=128, d=128, layers=2, heads=4):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(emb + TOK_EXTRA, d), nn.GELU(), nn.Linear(d, d))
        self.glob = nn.Sequential(nn.Linear(N_GLOB, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_ACTIONS))

    def forward(self, glob, toks, mask):  # mask: True = real token
        x = torch.cat([self.glob(glob)[:, None], self.tok(toks)], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        return self.head(self.enc(x, src_key_padding_mask=pad)[:, 0])


def _onehot(idx, n):
    return F.one_hot(torch.as_tensor(idx, dtype=torch.long), n).float()


def make_inputs(E, dirs, t_local, cur, mem, task, held, stepf):
    """Batch inputs. E: [N, emb] normalised embeddings; cur: [B] frame indices; mem: [B, M]
    frame indices or -1. Works on any frame table (training data or one live episode)."""
    cur = torch.as_tensor(cur, dtype=torch.long)
    mem = torch.as_tensor(mem, dtype=torch.long).reshape(len(cur), -1)
    valid = mem >= 0
    safe = mem.clamp(min=0)
    dirs_t, tl = torch.as_tensor(dirs, dtype=torch.long), torch.as_tensor(t_local, dtype=torch.float32)
    cur_tok = torch.cat([E[cur], _onehot(dirs_t[cur], len(DIRS)), torch.zeros(len(cur), 1), torch.ones(len(cur), 1)], 1)
    age = ((tl[cur][:, None] - tl[safe]) / 10.0)[..., None]
    mem_tok = torch.cat([E[safe], _onehot(dirs_t[safe], len(DIRS)), age, torch.zeros_like(age)], 2)
    mem_tok = mem_tok * valid[..., None]
    toks = torch.cat([cur_tok[:, None], mem_tok], 1)
    mask = torch.cat([torch.ones(len(cur), 1, dtype=torch.bool), valid], 1)
    glob = torch.cat([_onehot(task, len(TASK_NAMES)), _onehot(held, len(HELD)),
                      _onehot(dirs_t[cur], len(DIRS)), torch.as_tensor(stepf, dtype=torch.float32)[:, None]], 1)
    return glob, toks, mask


# ---------------------------------------------------------------------------- training
def _split_episodes(d, val_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d["ep_len"])
    val_eps = set(rng.permutation(n)[: max(1, int(n * val_frac))].tolist())
    is_val = np.array([e in val_eps for e in d["ep_of"]])
    return np.nonzero(~is_val)[0], np.nonzero(is_val)[0]


def photometric_jitter(x):
    """Standard photometric augmentation: brightness, contrast and a mild colour tint.
    (It does not change table colours or add objects, so OOD stays out of distribution.)"""
    b = len(x)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * torch.empty(b, 1, 1, 1).uniform_(0.75, 1.25) + mean        # contrast
    x = x * torch.empty(b, 1, 1, 1).uniform_(0.7, 1.3)                          # brightness
    x = x * torch.empty(b, 1, 1, 3).uniform_(0.92, 1.08)                        # colour tint
    return x.clamp(0, 255)


def train_encoder(d, out_path, epochs=10, batch=256, lr=1e-3, log=print):
    torch.manual_seed(0)
    frames = torch.from_numpy(d["frames"])
    labels = torch.from_numpy(d["labels"].astype(np.float32))
    tr, va = _split_episodes(d)
    model = FrameEncoder(hw=frames.shape[1:3])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(tr) // batch + 1))
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        t0, tot = time.time(), 0.0
        for k in range(0, len(perm), batch):
            idx = perm[k:k + batch]
            x = photometric_jitter(frames[idx].float())
            _, logits = model(x.to(torch.uint8))
            loss = F.binary_cross_entropy_with_logits(logits, labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc = encoder_accuracy(model, frames[va], labels[va])
        log(f"  encoder epoch {ep + 1}/{epochs}: loss {tot / len(tr):.4f}, val exact-match {acc['exact']:.3f}, "
            f"val label F1 {acc['f1']:.3f} ({time.time() - t0:.0f}s)")
    torch.save(model.state_dict(), out_path)
    return model


RELEVANT = [LABELS.index(n) for n in ("free_red_cube", "free_yellow_cube", "free_blue_cube", "free_purple_cube",
                                         "tray", "bin", "cover")] + [LABELS.index(f"in_{c}") for c in OBJ_COLORS]


@torch.no_grad()
def encoder_accuracy(model, frames, labels, mask=None):
    """Label F1 and exact match. `mask` restricts scoring to some labels (e.g. classes seen
    in training); `f1_task` scores only task-relevant labels (targets, containers, covers)."""
    model.eval()
    preds = torch.cat([model(frames[k:k + 512])[1] > 0 for k in range(0, len(frames), 512)])
    y = labels > 0.5
    if mask is not None:
        preds, y = preds[:, mask], y[:, mask]

    def f1(p, t):
        return 2 * (p & t).sum().item() / max(1, p.sum().item() + t.sum().item())
    out = {"exact": (preds == y).all(1).float().mean().item(), "f1": f1(preds, y)}
    if mask is None:
        out["f1_task"] = f1(preds[:, RELEVANT], y[:, RELEVANT])
    return out


@torch.no_grad()
def encode_all(model, frames, batch=512):
    model.eval()
    embs, preds = [], []
    for k in range(0, len(frames), batch):
        e, logits = model(torch.from_numpy(frames[k:k + batch]))
        embs.append(e)
        preds.append(logits > 0)
    return torch.cat(embs), torch.cat(preds).numpy()


def memory_index(d, strategy, K, preds, max_mem):
    """[N, max_mem] indices (global frame index or -1) chosen by the write policy."""
    out = -np.ones((len(d["action"]), max_mem), dtype=np.int64)
    for e, (s, n) in enumerate(zip(d["ep_start"], d["ep_len"])):
        dirs_e, p_e, h_e = d["dirs"][s:s + n], preds[s:s + n], d["held"][s:s + n]
        for t in range(n):
            sel = framemem.select(strategy, t, K, dirs_e, p_e, h_e)[-max_mem:]
            out[s + t, :len(sel)] = np.array(sel, dtype=np.int64) + s
    return out


def train_policy(d, E, preds, strategy, K, seed, out_path, epochs=15, batch=512, lr=3e-4, max_full=30, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    max_mem = max_full if strategy == "full" else max(K, 1)
    mem = memory_index(d, strategy, K, preds, max_mem)
    tr, va = _split_episodes(d, seed=seed)
    y = torch.as_tensor(d["action"], dtype=torch.long)
    model = MemoryPolicy(emb=E.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def batch_loss(idx, train):
        g, toks, mask = make_inputs(E, d["dirs"], d["t_local"], idx, mem[idx], d["task"][idx],
                                    d["held"][idx], d["stepf"][idx])
        logits = model(g, toks, mask)
        return F.cross_entropy(logits, y[idx]), (logits.argmax(1) == y[idx]).float().sum().item()

    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(tr)
        for k in range(0, len(perm), batch):
            loss, _ = batch_loss(perm[k:k + batch], True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl, vc = 0.0, 0.0
            for k in range(0, len(va), 2048):
                l, c = batch_loss(va[k:k + 2048], False)
                vl += l.item() * len(va[k:k + 2048])
                vc += c
        vl /= len(va)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(best_state, out_path)
    log(f"  policy {strategy:9s} K={K} seed={seed}: best val loss {best:.3f}, val action accuracy {vc / len(va):.3f}")
    return best


def _train_worker(args):
    data_path, emb_path, strategy, K, seed, out_path, epochs, threads = args
    torch.set_num_threads(threads)
    d = load_data(data_path, frames=False)
    blob = torch.load(emb_path)
    msgs = []
    train_policy(d, blob["E"], blob["preds"].numpy(), strategy, K, seed, out_path, epochs=epochs, log=msgs.append)
    return msgs


def train_policies_parallel(jobs, data_path, emb_path, epochs, workers, log=print):
    """jobs: [(strategy, K, seed, out_path)]. Small models train faster as several parallel
    processes with few threads each than as one process with many threads."""
    import multiprocessing as mp
    threads = max(1, (os.cpu_count() or 2) // max(1, workers))
    args = [(data_path, emb_path, s, K, seed, p, epochs, threads) for s, K, seed, p in jobs]
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, msgs in enumerate(pool.imap_unordered(_train_worker, args), 1):
            for m in msgs:
                log(f"{m}  [{k}/{len(args)}, {time.time() - t0:.0f}s]")


# ---------------------------------------------------------------------------- closed-loop evaluation
class LivePolicy:
    """Runs a trained policy in the environment, keeping its own frame history."""

    def __init__(self, encoder, emb_mean, emb_std, policy, strategy, K, max_full=30):
        self.encoder, self.policy = encoder, policy
        self.mean, self.std = emb_mean, emb_std
        self.strategy, self.K = strategy, K
        self.max_mem = max_full if strategy == "full" else max(K, 1)

    def reset(self):
        self.E, self.dirs, self.preds, self.held = [], [], [], []

    @torch.no_grad()
    def act(self, env):
        e, logits = self.encoder(torch.from_numpy(env.obs_frame())[None])
        self.E.append(((e - self.mean) / self.std)[0])
        self.dirs.append(DIRS.index(env.direction))
        self.preds.append((logits[0] > 0).numpy())
        self.held.append(held_index(env))
        t = len(self.E) - 1
        sel = framemem.select(self.strategy, t, self.K, self.dirs, np.array(self.preds), self.held)[-self.max_mem:]
        mem = -np.ones((1, self.max_mem), dtype=np.int64)
        mem[0, :len(sel)] = sel
        g, toks, mask = make_inputs(torch.stack(self.E), self.dirs, np.arange(t + 1), [t], mem,
                                    [TASK_NAMES.index(env.task_name)], [held_index(env)],
                                    [env.steps / env.spec.budget])
        return int(self.policy(g, toks, mask).argmax(1).item())


class ExpertPolicy:
    def reset(self):
        self.ex = None

    def act(self, env):
        if self.ex is None:
            self.ex = Expert(env)
            self.ex.observe()
        a = self.ex.act()
        return a

    def after(self):
        self.ex.observe()


def run_policy_episode(env, agent, task, seed, visual):
    env.reset(task, seed, visual=visual)
    agent.reset()
    while not env.done:
        a = agent.act(env)
        execute(env, a)
        if hasattr(agent, "after"):
            agent.after()
    return env.metrics()


def _eval_worker(args):
    conds, model_dir, eval_jobs, obs_size = args
    torch.set_num_threads(1)
    env = TabletopEnv(fast=True, obs_size=obs_size)
    rows = []
    enc_state = torch.load(os.path.join(model_dir, "encoder.pt"))
    stats = torch.load(os.path.join(model_dir, "emb_stats.pt"))
    encoder = FrameEncoder(hw=(obs_size[1], obs_size[0]))
    encoder.load_state_dict(enc_state)
    encoder.eval()
    for strategy, K, seed in conds:
        if strategy == "expert":
            agent = ExpertPolicy()
        else:
            pol = MemoryPolicy()
            pol.load_state_dict(torch.load(os.path.join(model_dir, f"policy_{strategy}_K{K}_s{seed}.pt")))
            pol.eval()
            agent = LivePolicy(encoder, stats["mean"], stats["std"], pol, strategy, K)
        for task, eseed, visual in eval_jobs:
            m = run_policy_episode(env, agent, task, eseed, visual)
            rows.append({"strategy": strategy, "K": K, "train_seed": seed, "split": visual, **m})
    env.close()
    return rows


def evaluate(conds, model_dir, eval_jobs, out_path, obs_size=(96, 72), workers=4, log=print):
    chunks = [[c] for c in conds]
    t0 = time.time()
    rows = []
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for k, res in enumerate(pool.imap_unordered(_eval_worker, [(c, model_dir, eval_jobs, obs_size) for c in chunks]), 1):
                rows += res
                s = res[0]
                sr = np.mean([r["success"] for r in res])
                log(f"  eval {k}/{len(chunks)}: {s['strategy']:9s} K={s['K']} seed={s['train_seed']}: "
                    f"success {sr:.2f} ({time.time() - t0:.0f}s)")
    else:
        for c in chunks:
            rows += _eval_worker((c, model_dir, eval_jobs, obs_size))
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows
