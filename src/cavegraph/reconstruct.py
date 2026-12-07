"""Reconstrução: completa um grafo parcial de caverna por crescimento iterativo.

Algoritmo (``grow``):

1. codifica o grafo atual (observado + nós já previstos) e roda a rede;
2. candidatos = para cada nó com P(fronteira) > τ_f e cada slot com
   P(existe) > τ_e: posição ``p_i + Δ``, forma prevista, score = P_f · P_e;
3. supressão de não-máximos, em ordem decrescente de score:
   * a < ``merge_radius`` de um nó existente: só aresta pai–nó (fecha laço);
   * perto de outro candidato aceito nesta iteração: idem;
   * caso contrário: novo nó, ligado ao pai (aresta topológica) e a nós a
     menos de ``link_radius`` (proximidade);
4. repete até não haver candidatos, ``max_steps`` ou o orçamento de nós da
   cabeça de contagem.

Grafo → nuvem de pontos: nós observados mantêm seus pontos; nós previstos
geram pontos de uma gaussiana anisotrópica (normal e desvios-padrão previstos).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial import cKDTree

from .dataset import encode_graph
from .graph_builder import CaveGraph
from .pointcloud import sample_gaussian_patch


@dataclass
class GraphState:
    """Grafo em unidades de s, centrado no centróide observado."""
    pos: np.ndarray
    normal: np.ndarray
    eig: np.ndarray
    area: np.ndarray
    edges: list
    etype: list
    origin: np.ndarray          # 0 = observado, 1 = previsto
    score: np.ndarray
    parent: np.ndarray
    step: np.ndarray
    env: np.ndarray
    n_obs: int
    meta: dict = field(default_factory=dict)

    def edge_arrays(self):
        e = np.array(self.edges, dtype=np.int64).reshape(-1, 2)
        return e, np.array(self.etype, dtype=np.int64)


def state_from_graph(G: CaveGraph, mask: np.ndarray) -> tuple[GraphState, np.ndarray]:
    obs = np.nonzero(mask)[0]
    remap = -np.ones(G.n, np.int64)
    remap[obs] = np.arange(len(obs))
    s = G.spacing
    center = (G.pos[obs] / s).mean(0)
    keep = mask[G.edges[:, 0]] & mask[G.edges[:, 1]]
    e = remap[G.edges[keep]]
    n = len(obs)
    st = GraphState(pos=G.pos[obs] / s - center, normal=G.normal[obs].copy(), eig=G.eig[obs] / s,
                    area=G.area[obs] / s ** 2, edges=[tuple(x) for x in e.tolist()],
                    etype=G.edge_type[keep].tolist(), origin=np.zeros(n, np.int64), score=np.ones(n),
                    parent=-np.ones(n, np.int64), step=np.zeros(n, np.int64), env=G.env.copy(), n_obs=n,
                    meta={"center": center, "spacing": s})
    return st, obs


def model_proposer(model, use_env=True):
    @torch.no_grad()
    def propose(st: GraphState, cfg: dict):
        e, et = st.edge_arrays()
        x, ei, ea = encode_graph(st.pos, st.normal, st.eig, st.area, e, et)
        env = st.env if use_env else np.zeros_like(st.env)
        b = {"x": torch.from_numpy(x), "edge_index": torch.from_numpy(ei), "edge_attr": torch.from_numpy(ea),
             "batch": torch.zeros(len(x), dtype=torch.long), "env": torch.from_numpy(env[None].astype(np.float32)),
             "num_graphs": 1}
        out = model(b)
        pf = torch.sigmoid(out["frontier"]).numpy()
        pe = torch.sigmoid(out["exist"]).numpy()
        disp = out["disp"].numpy()
        shape = out["shape"].numpy()
        budget = st.n_obs * float(np.exp(out["count"].item()))  # ~ nº de nós ocultos estimado
        cands = []
        for i in np.nonzero(pf > cfg["frontier_threshold"])[0]:
            for k in range(pe.shape[1]):
                if pe[i, k] > cfg["slot_threshold"]:
                    cands.append((float(pf[i] * pe[i, k]), int(i), st.pos[i] + disp[i, k], shape[i, k, :3],
                                  shape[i, k, 3:]))
        return cands, budget, pf
    return propose


def baseline_proposer():
    """Linha de base geométrica (sem aprendizado): extrapola a partir dos nós
    de borda na direção oposta à média dos vizinhos ("continua a galeria")."""
    def propose(st: GraphState, cfg: dict):
        e, _ = st.edge_arrays()
        n = len(st.pos)
        acc = np.zeros((n, 3))
        cnt = np.zeros(n)
        for a, b in e:
            d = st.pos[b] - st.pos[a]
            d /= max(np.linalg.norm(d), 1e-9)
            acc[a] += d
            acc[b] -= d
            cnt[a] += 1
            cnt[b] += 1
        mean = acc / np.maximum(cnt, 1)[:, None]
        openness = np.linalg.norm(mean, axis=1)
        cands = []
        for i in np.nonzero(openness > 0.45)[0]:
            direction = -mean[i] / openness[i]
            cands.append((float(openness[i]), int(i), st.pos[i] + direction, st.normal[i], st.eig[i]))
        return cands, float(st.n_obs), openness
    return propose


def grow(st: GraphState, propose, cfg: dict, use_budget: bool = True) -> GraphState:
    max_nodes = int(st.n_obs * (1 + cfg["max_growth"]))
    budget_total = max_nodes
    for step in range(1, cfg["max_steps"] + 1):
        cands, budget, _ = propose(st, cfg)
        if step == 1 and use_budget:
            budget_total = int(min(max_nodes, st.n_obs + max(budget, 1.0)))
        if not cands:
            break
        cands.sort(key=lambda c: -c[0])
        tree = cKDTree(st.pos)
        existing = set(st.edges)
        new_pos, new_items = [], []
        for score, i, p, nrm, eig in cands:
            if len(st.pos) + len(new_pos) >= budget_total:
                break
            d, j = tree.query(p)
            if d < cfg["merge_radius"]:
                if j != i and (min(i, j), max(i, j)) not in existing:
                    existing.add((min(i, j), max(i, j)))
                    st.edges.append((min(i, j), max(i, j)))
                    st.etype.append(1)
                continue
            if new_pos:
                dn = np.linalg.norm(np.array(new_pos) - p, axis=1)
                k = int(np.argmin(dn))
                if dn[k] < cfg["merge_radius"]:
                    new_items[k][4].append(i)
                    continue
            new_pos.append(p)
            new_items.append([score, i, nrm, eig, []])
        if not new_pos:
            break
        n0 = len(st.pos)
        P = np.array(new_pos)
        st.pos = np.vstack([st.pos, P])
        st.normal = np.vstack([st.normal, np.array([it[2] / max(np.linalg.norm(it[2]), 1e-9) for it in new_items])])
        st.eig = np.vstack([st.eig, np.clip(np.array([it[3] for it in new_items]), 0.02, None)])
        med_area = float(np.median(st.area[: st.n_obs]))
        st.area = np.concatenate([st.area, np.full(len(P), med_area)])
        st.origin = np.concatenate([st.origin, np.ones(len(P), np.int64)])
        st.score = np.concatenate([st.score, [it[0] for it in new_items]])
        st.parent = np.concatenate([st.parent, [it[1] for it in new_items]])
        st.step = np.concatenate([st.step, np.full(len(P), step)])
        for k, it in enumerate(new_items):
            for par in [it[1]] + it[4]:
                e = (min(par, n0 + k), max(par, n0 + k))
                if e not in existing:
                    existing.add(e)
                    st.edges.append(e)
                    st.etype.append(0)
        tree = cKDTree(st.pos)
        for k in range(len(P)):
            for j in tree.query_ball_point(P[k], cfg["link_radius"]):
                if j != n0 + k:
                    e = (min(j, n0 + k), max(j, n0 + k))
                    if e not in existing:
                        existing.add(e)
                        st.edges.append(e)
                        st.etype.append(1)
        if len(st.pos) >= budget_total:
            break
    return st


def to_world(st: GraphState, pos: np.ndarray | None = None) -> np.ndarray:
    pos = st.pos if pos is None else pos
    return (pos + st.meta["center"]) * st.meta["spacing"]


def state_point_cloud(st: GraphState, G_points: np.ndarray | None, G_labels: np.ndarray | None,
                      obs_idx: np.ndarray | None, n_per_node: int, rng: np.random.Generator):
    """Nuvem de pontos do grafo completado (coordenadas originais).

    Retorna (pontos, origem) com origem 0 = observado, 1 = previsto.
    """
    s = st.meta["spacing"]
    pts, org = [], []
    if G_points is not None:
        keep = np.isin(G_labels, obs_idx)
        pts.append(G_points[keep])
        org.append(np.zeros(keep.sum(), np.int64))
    newi = np.nonzero(st.origin == 1)[0]
    world = to_world(st)
    for i in newi:
        hint = st.pos[i] - st.pos[st.parent[i]] if st.parent[i] >= 0 else None
        p = sample_gaussian_patch(world[i], st.normal[i], st.eig[i] * s, n_per_node, rng, hint)
        pts.append(p)
        org.append(np.ones(len(p), np.int64))
    if not pts:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    return np.concatenate(pts), np.concatenate(org)
