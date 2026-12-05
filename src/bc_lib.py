"""Shared library for the BabyAI grounded-language behaviour-cloning study.

Design notes (all measured, see PLAN.md):
  * obs = {image: (7,7,3) uint8, direction: int, mission: str}
  * success is verifier-triggered: the episode ends when the agent's front cell
    holds an object matching the mission description.  `done` is never required.
  * the expert only ever emits left/right/forward.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict, field

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import minigrid  # noqa: F401  (registers the BabyAI-* ids)

from minigrid.core.actions import Actions
from minigrid.utils.baby_ai_bot import BabyAIBot

ACTION_NAMES = [a.name for a in Actions]
N_ACTIONS = len(ACTION_NAMES)

# image channels are (object_idx, color_idx, state); rescale to ~[0,1]
CH_SCALE = np.array([10.0, 5.0, 2.0], dtype=np.float32)


# --------------------------------------------------------------------------- #
# Expert data
# --------------------------------------------------------------------------- #
def rollout_expert(env, seed: int):
    """One expert episode. Returns (list_of_samples, success)."""
    with contextlib.redirect_stdout(io.StringIO()):
        obs, _ = env.reset(seed=seed)
    bot = BabyAIBot(env)
    samples = []
    last_action = None
    success = False
    while True:
        action = bot.replan(last_action)
        samples.append(
            (obs["image"].copy(), obs["mission"], int(obs["direction"]), int(action))
        )
        last_action = action
        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated:
            success = True
            break
        if truncated:
            break
    return samples, success


def generate_demos(env_id: str, seeds, log_every: int = 1000, verbose: bool = True):
    """Roll out the expert on `seeds`. Returns (samples, per_episode_meta)."""
    env = gym.make(env_id)
    samples, episodes = [], []
    t0 = time.perf_counter()
    for i, s in enumerate(seeds):
        ep, ok = rollout_expert(env, int(s))
        if ok:
            samples.extend(ep)
            episodes.append({"seed": int(s), "mission": ep[0][1], "steps": len(ep)})
        if verbose and log_every and (i + 1) % log_every == 0:
            print(
                f"  {i + 1}/{len(seeds)} episodes, {len(samples)} transitions, "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    env.close()
    return samples, episodes


def save_demos(path: str, samples, episodes, env_id: str):
    images = np.stack([s[0] for s in samples])
    dirs = np.array([s[2] for s in samples], dtype=np.int8)
    acts = np.array([s[3] for s in samples], dtype=np.int8)
    missions = np.array([s[1] for s in samples], dtype=object)
    np.savez_compressed(
        path, images=images, dirs=dirs, acts=acts, missions=missions,
        ep_seeds=np.array([e["seed"] for e in episodes], dtype=np.int64),
        ep_mission=np.array([e["mission"] for e in episodes], dtype=object),
        ep_steps=np.array([e["steps"] for e in episodes], dtype=np.int64),
        env_id=np.array(env_id),
    )


def load_demos(path: str):
    d = np.load(path, allow_pickle=True)
    return dict(
        images=d["images"], dirs=d["dirs"], acts=d["acts"], missions=d["missions"],
        ep_seeds=d["ep_seeds"], ep_mission=d["ep_mission"], ep_steps=d["ep_steps"],
        env_id=str(d["env_id"]),
    )


# --------------------------------------------------------------------------- #
# Vocabulary + tensors
# --------------------------------------------------------------------------- #
def build_vocab(missions) -> dict:
    words = sorted({w for m in missions for w in str(m).split()})
    return {w: i + 1 for i, w in enumerate(words)}  # 0 = <unk>


def encode_missions(missions, vocab) -> np.ndarray:
    """(N, max_len) int64 token ids, right-padded with 0."""
    toks = [[vocab.get(w, 0) for w in str(m).split()] for m in missions]
    L = max(len(t) for t in toks)
    out = np.zeros((len(toks), L), dtype=np.int64)
    for i, t in enumerate(toks):
        out[i, : len(t)] = t
    return out


def preprocess_images(images: np.ndarray) -> torch.Tensor:
    x = images.astype(np.float32) / CH_SCALE
    return torch.from_numpy(x).permute(0, 3, 1, 2)  # NCHW


class TensorData:
    """Flat transition dataset with a frozen train/val split by episode seed."""

    def __init__(self, demos: dict, vocab: dict, ep_idx: np.ndarray):
        self.images = preprocess_images(demos["images"][ep_idx])
        self.dirs = torch.from_numpy(demos["dirs"][ep_idx].astype(np.int64))
        self.acts = torch.from_numpy(demos["acts"][ep_idx].astype(np.int64))
        self.mission_ids = torch.from_numpy(
            encode_missions(demos["missions"][ep_idx], vocab)
        )
        self.mission_str = demos["missions"][ep_idx]
        self.n = len(self.acts)

    def batch(self, idx):
        return (
            self.images[idx],
            self.mission_ids[idx],
            self.dirs[idx],
            self.acts[idx],
        )


def episode_index_range(demos, seeds):
    """Transition indices belonging to the given episode seeds."""
    seed_to_rows = {}
    pos = 0
    for s, n in zip(demos["ep_seeds"], demos["ep_steps"]):
        seed_to_rows[int(s)] = np.arange(pos, pos + n)
        pos += n
    rows = [seed_to_rows[int(s)] for s in seeds if int(s) in seed_to_rows]
    return np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class Model(nn.Module):
    """CNN visual encoder + mean word embeddings + direction one-hot.

    variant="concat":  conv stack -> flatten -> 64 ; [v ; l ; d] -> 128 -> 7
                       (baseline exactly as specified in the brief)
    variant="film":    identical stack, but the conv2/conv3 feature maps are
                       modulated per channel by the mission embedding:
                           h <- (1 + gamma(l)) * h + beta(l),  (gamma,beta)=W l
                       then the same flatten/proj/concat head.
    Only the fusion sites differ between variants.
    """

    def __init__(self, n_words, emb=32, vis=64, hidden=128, n_actions=N_ACTIONS,
                 variant="concat"):
        super().__init__()
        assert variant in ("concat", "film")
        self.variant = variant
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.emb = nn.Embedding(n_words, emb, padding_idx=0)
        if variant == "film":
            self.film2 = nn.Linear(emb, 2 * 32)
            self.film3 = nn.Linear(emb, 2 * 32)
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, vis), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(vis + emb + 4, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def encode_language(self, mission_ids):
        mask = (mission_ids != 0).float().unsqueeze(-1)
        e = self.emb(mission_ids) * mask
        return e.sum(1) / mask.sum(1).clamp(min=1.0)

    def _film(self, layer, h, l):
        g, b = layer(l).chunk(2, dim=-1)
        return (1 + g)[:, :, None, None] * h + b[:, :, None, None]

    def forward(self, images, mission_ids, dirs):
        l = self.encode_language(mission_ids)
        h = torch.relu(self.conv1(images))
        h = self.conv2(h)
        if self.variant == "film":
            h = self._film(self.film2, h, l)
        h = torch.relu(h)
        h = self.conv3(h)
        if self.variant == "film":
            h = self._film(self.film3, h, l)
        v = self.proj(torch.relu(h))
        d = torch.nn.functional.one_hot(dirs, 4).float()
        return self.head(torch.cat([v, l, d], dim=-1))

    @torch.no_grad()
    def act(self, image, mission_ids, direction):
        self.eval()
        device = next(self.parameters()).device
        logits = self(
            preprocess_images(image[None]).to(device),
            torch.from_numpy(mission_ids).to(device),
            torch.tensor([direction]).to(device),
        )
        return int(logits.argmax(-1).item())


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    variant: str = "concat"
    seed: int = 0
    epochs: int = 30
    batch_size: int = 64
    lr: float = 2e-3
    patience: int = 5
    weight_decay: float = 0.0
    optimizer: str = "adam"
    emb: int = 32
    vis: int = 64
    hidden: int = 128

    def to_dict(self):
        return asdict(self)


def _make_loader(td: TensorData, idx, batch_size, shuffle, generator):
    n = len(idx)
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        sel = idx[order[start:start + batch_size]]
        yield td.batch(sel)


@torch.no_grad()
def accuracy(model, td, idx, batch_size=512):
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    for (x, m, d, y) in _make_loader(td, idx, batch_size, False, None):
        x, m, d, y = x.to(device), m.to(device), d.to(device), y.to(device)
        correct += (model(x, m, d).argmax(-1) == y).sum().item()
    return correct / max(1, len(idx))


def train_model(cfg: TrainConfig, train_td, val_td, train_idx, val_idx,
                n_words=None, device="cpu"):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    gen = torch.Generator().manual_seed(cfg.seed)

    if n_words is None:  # fallback: infer from this subset only
        n_words = int(max(train_td.mission_ids.max(), val_td.mission_ids.max())) + 1
    model = Model(n_words, cfg.emb, cfg.vis,
                  cfg.hidden, variant=cfg.variant).to(device)
    assert cfg.optimizer == "adam", f"unsupported optimizer {cfg.optimizer!r}"
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state, best_epoch, bad = -1.0, None, -1, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        tot_loss, tot_n = 0.0, 0
        for (x, m, d, y) in _make_loader(train_td, train_idx, cfg.batch_size, True, gen):
            x, m, d, y = x.to(device), m.to(device), d.to(device), y.to(device)
            opt.zero_grad()
            out = model(x, m, d)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            tot_n += len(y)
        train_loss = tot_loss / max(1, tot_n)
        val_acc = accuracy(model, val_td, val_idx)
        val_loss = _val_loss(model, val_td, val_idx, loss_fn)
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc,
                        "seconds": time.perf_counter() - t0})
        if val_acc > best_acc + 1e-9:
            best_acc, best_epoch, bad = val_acc, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, {"history": history, "best_epoch": best_epoch,
                   "best_val_acc": best_acc, "seconds": time.perf_counter() - t0}


@torch.no_grad()
def _val_loss(model, td, idx, loss_fn):
    model.eval()
    device = next(model.parameters()).device
    tot, n = 0.0, 0
    for (x, m, d, y) in _make_loader(td, idx, 512, False, None):
        x, m, d, y = x.to(device), m.to(device), d.to(device), y.to(device)
        tot += loss_fn(model(x, m, d), y).item() * len(y)
        n += len(y)
    return tot / max(1, n)


def visible_cells(env):
    """Set of integer world cells currently visible to the agent."""
    u = env.unwrapped
    _grid, vis = u.gen_obs_grid()
    f, r = u.dir_vec, u.right_vec
    v = u.agent_view_size
    top_left = u.agent_pos + f * (v - 1) - r * (v // 2)
    seen = set()
    for vi in range(v):
        for vj in range(v):
            if vis[vi, vj]:
                w = top_left - f * vj + r * vi
                seen.add((int(w[0]), int(w[1])))
    return seen


def evaluate_closed_loop(model, env_id, seeds, vocab, max_steps=200, keep_traj=True):
    """Closed-loop rollouts. Returns one record per seed, with diagnostics."""
    env = gym.make(env_id)
    records = []
    for s in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            obs, _ = env.reset(seed=int(s))
        u = env.unwrapped
        mission = obs["mission"]
        ids = encode_missions([mission], vocab)
        target_poss = [tuple(int(x) for x in p) for p in u.instrs.desc.obj_poss]
        traj = []
        done, steps, ret, success, timed_out = False, 0, 0.0, False, False
        target_ever_visible = bool(set(target_poss) & visible_cells(env))
        while not done and steps < max_steps:
            a = model.act(obs["image"], ids, int(obs["direction"]))
            traj.append(a)
            obs, r, term, trunc, _ = env.step(a)
            ret += float(r)
            steps += 1
            if term:
                success = True
                done = True
            elif trunc:
                timed_out = True
                done = True
            elif not target_ever_visible:
                target_ever_visible = bool(set(target_poss) & visible_cells(env))
        fx, fy = (int(v) for v in u.front_pos)
        front = u.grid.get(fx, fy)
        records.append({
            "seed": int(s), "mission": mission, "success": success,
            "steps": steps, "return": ret, "timed_out": timed_out,
            "target_poss": target_poss, "target_ever_visible": target_ever_visible,
            "final_pos": [int(u.agent_pos[0]), int(u.agent_pos[1])],
            "final_dir": int(u.agent_dir),
            "final_front_cell": None if front is None else [front.type, front.color],
            "traj": traj if keep_traj else [],
        })
    env.close()
    return records


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b, c):
    """Exact McNemar test (two-sided) on discordant pairs b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided binomial test with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize(records):
    succ = [r["success"] for r in records]
    ok = [r for r in records if r["success"]]
    return {
        "n": len(records),
        "success": float(np.mean(succ)) if succ else 0.0,
        "success_ci": wilson_ci(sum(succ), len(succ)),
        "mean_return": float(np.mean([r["return"] for r in records])) if records else 0.0,
        "median_success_steps": float(np.median([r["steps"] for r in ok])) if ok else None,
        "mean_steps": float(np.mean([r["steps"] for r in records])) if records else 0.0,
    }


def parse_mission(m):
    """'go to the red ball' -> (article, color, obj)"""
    parts = str(m).split()
    if len(parts) == 5:
        return parts[2], parts[3], parts[4]
    return None, None, None


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def seeds_sha256(seeds):
    """Stable hash of an ordered seed list (used to prove which eval set ran)."""
    payload = ",".join(str(int(s)) for s in seeds).encode()
    return hashlib.sha256(payload).hexdigest()


def paired_bootstrap_ci(diff, n_boot=10_000, seed=0):
    """Percentile bootstrap CI for the mean of a paired difference vector."""
    d = np.asarray(diff, dtype=np.float64)
    if d.size == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
