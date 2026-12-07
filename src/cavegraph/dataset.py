"""Amostras de treino: grafo parcial observado -> vizinhos ocultos.

Subgrafo conexo observado com fração ``r`` dos nós, por uma de três
estratégias (sorteada):

* ``bfs``: busca em largura a partir de um nó aleatório;
* ``eden``: crescimento de Eden (expansão por nó de fronteira aleatório);
* ``cut``: semiespaço de um plano, maior componente conexa.

Alvos por nó observado i: vizinhos não observados no grafo completo (até K,
ordenados por distância), com deslocamento relativo (em s) e forma do patch
(normal, desvios-padrão principais). Fronteira: nó com >= 1 vizinho oculto.
Alvo global: log((N_ocultos + 1) / N_observados).

Unidades de ``s``, centrado no centróide observado (invariante a escala e
translação). Aumento de dados: rotação em torno de Z e reflexão; o eixo Z é
preservado.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from scipy import sparse
from scipy.sparse import csgraph

from .graph_builder import EDGE_TYPES, CaveGraph
from .pointcloud import shape_descriptors

NODE_F = 13
EDGE_F = 3 + 1 + EDGE_TYPES + 1
SHAPE_F = 6


# --------------------------------------------------------------------------- máscaras

def sample_observed_mask(G: CaveGraph, frac: float, rng: np.random.Generator, strategy: str | None = None,
                         adj: list[list[int]] | None = None) -> np.ndarray:
    n = G.n
    target = int(np.clip(round(frac * n), 3, n - 1))
    adj = adj or G.adjacency_lists()
    strategy = strategy or str(rng.choice(["bfs", "eden", "cut"], p=[0.4, 0.3, 0.3]))
    mask = np.zeros(n, bool)
    if strategy == "cut":
        a = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(a), np.sin(a), rng.normal(0, 0.3)])
        proj = G.pos @ u
        mask = proj <= np.quantile(proj, frac)
        sub = _largest_cc(G, mask)
        if sub.sum() >= max(3, 0.5 * target):
            return sub
        strategy = "bfs"
        mask[:] = False
    root = int(rng.integers(n))
    if strategy == "bfs":
        q = deque([root])
        mask[root] = True
        count = 1
        while q and count < target:
            u = q.popleft()
            nb = adj[u][:]
            rng.shuffle(nb)
            for v in nb:
                if not mask[v]:
                    mask[v] = True
                    count += 1
                    q.append(v)
                    if count >= target:
                        break
    else:  # eden
        mask[root] = True
        frontier = set(adj[root])
        count = 1
        while frontier and count < target:
            v = list(frontier)[int(rng.integers(len(frontier)))]
            frontier.discard(v)
            if mask[v]:
                continue
            mask[v] = True
            count += 1
            frontier.update(w for w in adj[v] if not mask[w])
    return mask


def _largest_cc(G: CaveGraph, mask: np.ndarray) -> np.ndarray:
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return mask
    remap = -np.ones(G.n, np.int64)
    remap[idx] = np.arange(len(idx))
    e = G.edges[mask[G.edges[:, 0]] & mask[G.edges[:, 1]]]
    m = sparse.coo_matrix((np.ones(len(e)), (remap[e[:, 0]], remap[e[:, 1]])), shape=(len(idx),) * 2)
    _, lab = csgraph.connected_components(m, directed=False)
    big = np.argmax(np.bincount(lab))
    out = np.zeros_like(mask)
    out[idx[lab == big]] = True
    return out


# --------------------------------------------------------------------------- codificação

def encode_graph(pos: np.ndarray, normal: np.ndarray, eig: np.ndarray, area: np.ndarray,
                 edges: np.ndarray, etype: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features de nós/arestas. ``pos``, ``eig`` já em unidades de s e ``area`` em s².

    Retorna x (N, NODE_F), edge_index (2, 2E) e edge_attr (2E, EDGE_F).
    """
    n = len(pos)
    deg = np.bincount(edges.ravel(), minlength=n) if len(edges) else np.zeros(n)
    desc = shape_descriptors(eig ** 2)  # lin, pla, sph, curv
    x = np.concatenate([
        normal, np.abs(normal[:, 2:3]), eig, desc[:, [0, 1, 3]], area[:, None],
        pos[:, 2:3], (deg / 10.0)[:, None]], 1).astype(np.float32)
    if len(edges):
        src = np.concatenate([edges[:, 0], edges[:, 1]])
        dst = np.concatenate([edges[:, 1], edges[:, 0]])
        et = np.concatenate([etype, etype])
    else:
        src = dst = et = np.zeros(0, np.int64)
    d = pos[src] - pos[dst]  # mensagem de src -> dst; deslocamento relativo ao receptor
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    onehot = np.eye(EDGE_TYPES, dtype=np.float32)[et] if len(et) else np.zeros((0, EDGE_TYPES), np.float32)
    ndot = np.einsum("ij,ij->i", normal[src], normal[dst])[:, None] if len(src) else np.zeros((0, 1))
    ea = np.concatenate([d, dist, onehot, ndot], 1).astype(np.float32)
    return x, np.stack([src, dst]).astype(np.int64), ea


def _rotz(theta: float, flip: bool) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if flip:
        R = R @ np.diag([-1.0, 1, 1])
    return R


def make_sample(G: CaveGraph, mask: np.ndarray, K: int, rng: np.random.Generator | None = None,
                augment: bool = False, adj: list[list[int]] | None = None, use_env: bool = True) -> dict:
    obs = np.nonzero(mask)[0]
    remap = -np.ones(G.n, np.int64)
    remap[obs] = np.arange(len(obs))
    s = G.spacing
    pos_all = G.pos / s
    center = pos_all[obs].mean(0)
    R = _rotz(rng.uniform(0, 2 * np.pi), bool(rng.random() < 0.5)) if (augment and rng is not None) else np.eye(3)
    pos_all = (pos_all - center) @ R.T
    nrm_all = G.normal @ R.T
    eig_all = G.eig / s
    e = G.edges[mask[G.edges[:, 0]] & mask[G.edges[:, 1]]]
    x, ei, ea = encode_graph(pos_all[obs], nrm_all[obs], eig_all[obs], G.area[obs] / s ** 2,
                             remap[e], G.edge_type[mask[G.edges[:, 0]] & mask[G.edges[:, 1]]])
    adj = adj or G.adjacency_lists()
    n = len(obs)
    tdisp = np.zeros((n, K, 3), np.float32)
    tshape = np.zeros((n, K, SHAPE_F), np.float32)
    tmask = np.zeros((n, K), np.float32)
    for li, gi in enumerate(obs):
        hid = [j for j in adj[gi] if not mask[j]]
        if not hid:
            continue
        hid = np.array(hid)
        d = pos_all[hid] - pos_all[gi]
        order = np.argsort(np.linalg.norm(d, axis=1))[:K]
        k = len(order)
        tdisp[li, :k] = d[order]
        tshape[li, :k, :3] = nrm_all[hid[order]]
        tshape[li, :k, 3:] = eig_all[hid[order]]
        tmask[li, :k] = 1
    n_hidden = G.n - n
    env = G.env if use_env else np.zeros_like(G.env)
    return {"x": x, "edge_index": ei, "edge_attr": ea, "env": env.astype(np.float32),
            "frontier": (tmask.sum(1) > 0).astype(np.float32), "tdisp": tdisp, "tshape": tshape, "tmask": tmask,
            "gcount": np.float32(np.log((n_hidden + 1) / n)), "obs": obs, "center": center, "R": R,
            "pos": pos_all[obs].astype(np.float32), "name": G.name}


def collate(samples: list[dict]) -> dict:
    xs, eis, eas, batch, envs = [], [], [], [], []
    keys = ["frontier", "tdisp", "tshape", "tmask"]
    cat = {k: [] for k in keys}
    off = 0
    for b, s in enumerate(samples):
        n = len(s["x"])
        xs.append(s["x"])
        eis.append(s["edge_index"] + off)
        eas.append(s["edge_attr"])
        batch.append(np.full(n, b))
        envs.append(s["env"])
        for k in keys:
            cat[k].append(s[k])
        off += n
    out = {"x": torch.from_numpy(np.concatenate(xs)), "edge_index": torch.from_numpy(np.concatenate(eis, 1)),
           "edge_attr": torch.from_numpy(np.concatenate(eas)), "batch": torch.from_numpy(np.concatenate(batch)),
           "env": torch.from_numpy(np.stack(envs)), "gcount": torch.tensor([s["gcount"] for s in samples]),
           "num_graphs": len(samples)}
    for k in keys:
        out[k] = torch.from_numpy(np.concatenate(cat[k]))
    return out
