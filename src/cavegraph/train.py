"""Construção do dataset de grafos e treino do modelo."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import resolve
from .dataset import collate, make_sample, sample_observed_mask
from .download import local_mesh_path
from .environment import encode_env, read_catalog
from .graph_builder import CaveGraph, build_cave_graph
from .io_mesh import load_mesh
from .model import CaveCompletionNet, completion_loss
from .pointcloud import f1_binary, roc_auc
from .synthetic import generate_cave


# --------------------------------------------------------------------------- dataset

def build_dataset(cfg: dict, only: str = "all", overwrite: bool = False) -> None:
    gdir = resolve(cfg, "graphs_dir")
    gcfg = cfg["graph"]
    if only in ("all", "synthetic"):
        n, n_val = cfg["synthetic"]["n_caves"], cfg["synthetic"]["n_val"]
        t0 = time.time()
        for i in range(n):
            out = gdir / "synthetic" / f"syn_{i:04d}.npz"
            if out.exists() and not overwrite:
                continue
            rng = np.random.default_rng(cfg["seed"] * 100003 + i)
            mesh, env = generate_cave(rng)
            split = "val" if i >= n - n_val else "train"
            G = build_cave_graph(mesh, f"syn_{i:04d}", encode_env(env), gcfg, rng,
                                 {"split": split, "source": "synthetic", "env": env})
            G.save(out)
            if (i + 1) % 50 == 0:
                print(f"  sintéticas: {i + 1}/{n} ({time.time() - t0:.0f}s)")
    if only in ("all", "real"):
        raw = resolve(cfg, "raw_dir")
        for row in read_catalog(resolve(cfg, "catalog")):
            out = gdir / "real" / f"{row['id']}.npz"
            if out.exists() and not overwrite:
                continue
            p = local_mesh_path(row, raw)
            if p is None:
                continue
            try:
                t0 = time.time()
                mesh = load_mesh(p)
                rng = np.random.default_rng(cfg["seed"])
                env_row = {k: row.get(k) for k in ("lat", "lon", "elevation_m", "mean_temp_c", "annual_precip_mm",
                                                   "koppen", "lithology", "genesis")}
                G = build_cave_graph(mesh, row["id"], encode_env(row), gcfg, rng,
                                     {"split": row.get("split") or "train", "source": row.get("source", "real"),
                                      "env": env_row, "display_name": row.get("name", row["id"])})
                G.save(out)
                print(f"  {row['id']:<32} {mesh.n_faces:>8} faces -> {G.n} nós, {len(G.edges)} arestas "
                      f"({time.time() - t0:.1f}s)")
            except Exception as e:  # noqa: BLE001
                print(f"  {row['id']:<32} ERRO: {e}")


def load_graphs(cfg: dict) -> dict[str, list[CaveGraph]]:
    gdir = resolve(cfg, "graphs_dir")
    out: dict[str, list[CaveGraph]] = {"train": [], "val": [], "test": []}
    for p in sorted(gdir.glob("*/*.npz")):
        G = CaveGraph.load(p)
        out.setdefault(G.meta.get("split", "train"), []).append(G)
    return out


# --------------------------------------------------------------------------- treino

def _val_samples(graphs, K, seed, use_env, frac=0.5, per_graph=2):
    rng = np.random.default_rng(seed)
    out = []
    for G in graphs:
        adj = G.adjacency_lists()
        for m in range(per_graph):
            mask = sample_observed_mask(G, frac, rng, ["bfs", "eden", "cut"][m % 3], adj)
            out.append(make_sample(G, mask, K, use_env=use_env, adj=adj))
    return out


@torch.no_grad()
def evaluate_loss(model, samples, bs=16) -> dict:
    model.eval()
    agg: dict[str, float] = {}
    probs, labels = [], []
    nb = 0
    for i in range(0, len(samples), bs):
        b = collate(samples[i:i + bs])
        out = model(b)
        _, logs = completion_loss(out, b)
        for k, v in logs.items():
            agg[k] = agg.get(k, 0) + v
        nb += 1
        probs.append(torch.sigmoid(out["frontier"]).numpy())
        labels.append(b["frontier"].numpy())
    res = {k: v / nb for k, v in agg.items()}
    p, y = np.concatenate(probs), np.concatenate(labels)
    if 0 < y.sum() < len(y):
        res["frontier_auc"] = roc_auc(y, p)
    res["frontier_f1"] = f1_binary(y, p > 0.5)
    return res


def train(cfg: dict, use_env: bool | None = None, tag: str | None = None) -> Path:
    tc = cfg["train"]
    use_env = tc["use_env"] if use_env is None else use_env
    tag = tag or ("model" if use_env else "model_noenv")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(int(tc.get("num_threads", 4)))
    rng = np.random.default_rng(cfg["seed"])
    data = load_graphs(cfg)
    train_g, val_g = data["train"], data["val"]
    if not train_g:
        raise RuntimeError("Sem grafos de treino. Rode 'python run.py build' antes.")
    w = np.array([tc["real_weight"] if G.meta.get("source") != "synthetic" else 1.0 for G in train_g])
    w = w / w.sum()
    adj = {id(G): G.adjacency_lists() for G in train_g}
    K = int(tc["slots"])
    # fração observada das amostras de validação (seleção do melhor checkpoint)
    val_s = _val_samples(val_g, K, cfg["seed"] + 1, use_env, frac=float(tc.get("val_observed_frac", 0.5)))
    model = CaveCompletionNet(tc["hidden"], tc["layers"], K, use_env)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    n_real = sum(G.meta.get("source") != "synthetic" for G in train_g)
    steps = math.ceil((len(train_g) - n_real + n_real * tc["real_weight"]) * tc["masks_per_graph"] / tc["batch_graphs"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=steps * tc["epochs"], pct_start=0.1)
    out_dir = resolve(cfg, "outputs_dir") / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{tag}.pt"
    history = []
    best = float("inf")
    lo, hi = tc["observed_frac"]
    print(f"Treino [{tag}]: observado {lo:.0%}–{hi:.0%} (val {tc.get('val_observed_frac', 0.5):.0%}), "
          f"{len(train_g)} grafos ({n_real} reais), val {len(val_g)}, {steps} passos/época, "
          f"{sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parâmetros")
    for ep in range(tc["epochs"]):
        model.train()
        t0 = time.time()
        run: dict[str, float] = {}
        for _ in range(steps):
            idx = rng.choice(len(train_g), tc["batch_graphs"], p=w)
            samples = []
            for i in idx:
                G = train_g[i]
                mask = sample_observed_mask(G, rng.uniform(lo, hi), rng, adj=adj[id(G)])
                samples.append(make_sample(G, mask, K, rng, augment=True, adj=adj[id(G)], use_env=use_env))
            b = collate(samples)
            loss, logs = completion_loss(model(b), b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in logs.items():
                run[k] = run.get(k, 0) + v / steps
        val = evaluate_loss(model, val_s) if val_s else {}
        rec = {"epoch": ep + 1, "train": run, "val": val, "time_s": time.time() - t0}
        history.append(rec)
        vl = val.get("total", run["total"])
        flag = ""
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "hidden": tc["hidden"], "layers": tc["layers"], "slots": K,
                        "use_env": use_env, "epoch": ep + 1, "val": val}, ckpt)
            flag = " *"
        print(f"  ép {ep + 1:3d} | treino {run['total']:.3f} | val {vl:.3f} | AUC fronteira "
              f"{val.get('frontier_auc', float('nan')):.3f} | desloc {val.get('disp', float('nan')):.3f} "
              f"| {rec['time_s']:.0f}s{flag}")
        (out_dir / f"{tag}_history.json").write_text(json.dumps(history, indent=1))
    return ckpt


def load_model(path: str | Path) -> CaveCompletionNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CaveCompletionNet(ck["hidden"], ck["layers"], ck["slots"], ck["use_env"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m
