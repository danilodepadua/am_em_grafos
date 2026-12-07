"""Figuras: mapas de caverna (planta e perfil), visão 3D e curvas de treino."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C_OBS, C_GT, C_PRED = "#6b6b6b", "#5aa9e6", "#e4572e"


def _thin(p, n=12000, rng=None):
    if len(p) <= n:
        return p
    rng = rng or np.random.default_rng(0)
    return p[rng.choice(len(p), n, replace=False)]


def cave_map(path: Path, title: str, obs_pts, gt_pts, pred_pts, obs_nodes=None, pred_nodes=None,
             pred_edges=None, subtitle: str = "") -> None:
    """Mapa no estilo espeleológico: planta (XY), perfil (XZ) e vista 3D."""
    fig = plt.figure(figsize=(16, 5.6))
    rng = np.random.default_rng(0)
    o, g, p = _thin(obs_pts, rng=rng), _thin(gt_pts, rng=rng), _thin(pred_pts, rng=rng)
    for k, (i, j, name) in enumerate([(0, 1, "Planta (X–Y)"), (0, 2, "Perfil (X–Z)")]):
        ax = fig.add_subplot(1, 3, k + 1)
        ax.scatter(g[:, i], g[:, j], s=1.2, c=C_GT, alpha=0.35, label="real (oculto)", lw=0)
        ax.scatter(o[:, i], o[:, j], s=1.2, c=C_OBS, alpha=0.5, label="observado", lw=0)
        ax.scatter(p[:, i], p[:, j], s=1.2, c=C_PRED, alpha=0.45, label="previsto", lw=0)
        if pred_nodes is not None and pred_edges is not None and len(pred_edges):
            for a, b in pred_edges:
                ax.plot([pred_nodes[a, i], pred_nodes[b, i]], [pred_nodes[a, j], pred_nodes[b, j]], c="#8c2d0f", lw=0.25,
                        alpha=0.35)
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)" if j == 1 else "Z (m)")
        ax.grid(alpha=0.2)
        if k == 0:
            ax.legend(markerscale=8, loc="best", fontsize=8)
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    for pts, c, a in ((g, C_GT, 0.25), (o, C_OBS, 0.4), (p, C_PRED, 0.4)):
        q = _thin(pts, 4000, rng)
        if len(q):
            ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=0.8, c=c, alpha=a, lw=0)
    allp = np.concatenate([x for x in (o, g, p) if len(x)])
    mid, rad = allp.mean(0), (allp.max(0) - allp.min(0)).max() / 2
    ax.set_xlim(mid[0] - rad, mid[0] + rad)
    ax.set_ylim(mid[1] - rad, mid[1] + rad)
    ax.set_zlim(mid[2] - rad, mid[2] + rad)
    ax.set_title("Vista 3D")
    fig.suptitle(f"{title}\n{subtitle}", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def graph_figure(path: Path, title: str, G) -> None:
    """Grafo da caverna completo (nós = patches, arestas por tipo) sobre a nuvem de pontos."""
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    q = _thin(G.points, 5000)
    ax.scatter(q[:, 0], q[:, 1], q[:, 2], s=0.5, c="#bbbbbb", alpha=0.3, lw=0)
    colors = {0: "#1b6ca8", 1: "#f29e4c", 2: "#c0392b"}
    for (a, b), t in zip(G.edges, G.edge_type):
        ax.plot(*zip(G.pos[a], G.pos[b]), c=colors[int(t)], lw=0.6, alpha=0.8)
    ax.scatter(G.pos[:, 0], G.pos[:, 1], G.pos[:, 2], s=6, c="k")
    ax.set_title(f"{title}\nazul = TopTri (TT), laranja = proximidade, vermelho = ponte")
    mid, rad = G.points.mean(0), (G.points.max(0) - G.points.min(0)).max() / 2
    ax.set_xlim(mid[0] - rad, mid[0] + rad)
    ax.set_ylim(mid[1] - rad, mid[1] + rad)
    ax.set_zlim(mid[2] - rad, mid[2] + rad)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def training_curves(history_files: list[Path], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for hf in history_files:
        if not hf.exists():
            continue
        h = json.loads(hf.read_text())
        ep = [r["epoch"] for r in h]
        name = hf.stem.replace("_history", "")
        axes[0].plot(ep, [r["train"]["total"] for r in h], label=f"{name} treino")
        axes[0].plot(ep, [r["val"].get("total", np.nan) for r in h], "--", label=f"{name} val")
        axes[1].plot(ep, [r["val"].get("frontier_auc", np.nan) for r in h], label=name)
        axes[2].plot(ep, [r["val"].get("disp", np.nan) for r in h], label=name)
    for ax, t in zip(axes, ["Perda total", "AUC da fronteira (val)", "Erro de deslocamento (val, smooth-L1 em s)"]):
        ax.set_title(t)
        ax.set_xlabel("época")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
