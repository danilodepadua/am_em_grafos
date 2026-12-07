"""Construção do grafo da caverna a partir da malha (TopTri + nuvem de pontos).

Pipeline (ver README, seção "Malha → grafo"):

1. solda de vértices, decimação por vertex clustering e remoção de componentes pequenas;
2. construção da TopTri (TV, VT, TT) e estatísticas topológicas (gênero, bordas...);
3. espaçamento ``s = sqrt(área / N_alvo)`` — a unidade de comprimento do grafo;
4. sementes por Farthest Point Sampling sobre os centróides dos triângulos;
5. segmentação em *patches* por crescimento de região geodésico (Dijkstra
   multi-fonte no grafo dual TT da TopTri);
6. amostragem da nuvem de pontos na superfície; cada ponto herda o patch do
   seu triângulo; PCA por patch => normal, autovalores, descritores de forma;
7. arestas do grafo:
   * tipo 0 (topológica): dois patches compartilham uma aresta de triângulo (relação TT);
   * tipo 1 (proximidade): pontos de patches diferentes a menos de ``prox_radius·s``
     (captura adjacência através de pequenos vazios/ruído de escaneamento);
   * tipo 2 (ponte): liga componentes desconexas pelo par de centróides mais próximo,
     garantindo um grafo conexo.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from .io_mesh import Mesh, decimate_vertex_clustering, remove_small_components, weld
from .pointcloud import farthest_point_sampling, pca_eig, sample_surface, shape_descriptors
from .toptri import TopTri

EDGE_TYPES = 3


@dataclass
class CaveGraph:
    name: str
    pos: np.ndarray          # (N,3) centróides dos patches (unidades métricas originais)
    normal: np.ndarray       # (N,3)
    eig: np.ndarray          # (N,3) desvios-padrão ao longo dos eixos principais (sqrt autovalores)
    area: np.ndarray         # (N,)
    edges: np.ndarray        # (E,2) não-direcionadas, i<j
    edge_type: np.ndarray    # (E,)
    spacing: float
    env: np.ndarray          # (ENV_DIM,)
    points: np.ndarray       # (P,3) nuvem de pontos
    point_normals: np.ndarray
    point_label: np.ndarray  # (P,) patch de cada ponto
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.pos)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, pos=self.pos.astype(np.float32), normal=self.normal.astype(np.float32),
                            eig=self.eig.astype(np.float32), area=self.area.astype(np.float32),
                            edges=self.edges.astype(np.int32), edge_type=self.edge_type.astype(np.int8),
                            spacing=np.float64(self.spacing), env=self.env.astype(np.float32),
                            points=self.points.astype(np.float32), point_normals=self.point_normals.astype(np.float16),
                            point_label=self.point_label.astype(np.int32),
                            name=np.array(self.name), meta=np.array(json.dumps(self.meta)))

    @staticmethod
    def load(path: str | Path) -> "CaveGraph":
        d = np.load(path, allow_pickle=False)
        return CaveGraph(name=str(d["name"]), pos=d["pos"].astype(np.float64), normal=d["normal"].astype(np.float64),
                         eig=d["eig"].astype(np.float64), area=d["area"].astype(np.float64),
                         edges=d["edges"].astype(np.int64), edge_type=d["edge_type"].astype(np.int64),
                         spacing=float(d["spacing"]), env=d["env"], points=d["points"].astype(np.float64),
                         point_normals=d["point_normals"].astype(np.float32),
                         point_label=d["point_label"].astype(np.int64), meta=json.loads(str(d["meta"])))

    def adjacency_lists(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.n)]
        for a, b in self.edges:
            adj[a].append(int(b))
            adj[b].append(int(a))
        return adj


def prepare_mesh(mesh: Mesh, cfg: dict) -> Mesh:
    mesh = weld(mesh)
    mesh = decimate_vertex_clustering(mesh, cfg["max_faces"])
    mesh = remove_small_components(mesh, cfg["min_component_faces"])
    return mesh


def build_cave_graph(mesh: Mesh, name: str, env: np.ndarray, cfg: dict, rng: np.random.Generator,
                     extra_meta: dict | None = None) -> CaveGraph:
    mesh = prepare_mesh(mesh, cfg)
    if mesh.n_faces < 50:
        raise ValueError(f"{name}: malha muito pequena após limpeza ({mesh.n_faces} faces)")
    tt = TopTri(mesh.vertices, mesh.faces)
    topo = tt.stats()
    area_total = topo["surface_area"]
    k = int(cfg["target_nodes"])
    s = float(np.sqrt(area_total / k))

    # 4-5. sementes FPS + patches geodésicos via TopTri
    cent = tt.face_centroids
    seeds = farthest_point_sampling(cent, k, rng)
    label = tt.geodesic_patches(seeds)

    # 6. nuvem de pontos
    n_pts = k * int(cfg["points_per_node"])
    pts, pn, tri = sample_surface(tt.V, tt.T, n_pts, rng)
    plab = label[tri]
    # remove patches vazios (sem pontos) e reindexa
    present = np.unique(plab)
    remap = -np.ones(k, np.int64)
    remap[present] = np.arange(len(present))
    plab = remap[plab]
    label = remap[label]
    nn = len(present)

    cnt = np.bincount(plab, minlength=nn).astype(float)
    pos = np.zeros((nn, 3))
    np.add.at(pos, plab, pts)
    pos /= cnt[:, None]
    d = pts - pos[plab]
    cov = np.zeros((nn, 3, 3))
    np.add.at(cov, plab, d[:, :, None] * d[:, None, :])
    cov /= cnt[:, None, None]
    w, vecs = pca_eig(cov)
    normal = vecs[..., 2].copy()
    # orienta a normal PCA de acordo com a média das normais dos triângulos
    mean_n = np.zeros((nn, 3))
    np.add.at(mean_n, plab, pn)
    flip = np.einsum("ij,ij->i", normal, mean_n) < 0
    normal[flip] *= -1
    eig = np.sqrt(w)
    area = np.zeros(nn)
    lab_ok = label >= 0
    np.add.at(area, label[lab_ok], tt.face_areas[lab_ok])

    # 7. arestas
    t_idx = np.repeat(np.arange(tt.nt), 3)
    t_nb = tt.TT.ravel()
    ok = t_nb >= 0
    la, lb = label[t_idx[ok]], label[t_nb[ok]]
    m = (la != lb) & (la >= 0) & (lb >= 0)
    topo_e = np.unique(np.sort(np.stack([la[m], lb[m]], 1), 1), axis=0) if m.any() else np.zeros((0, 2), np.int64)

    pairs = cKDTree(pts).query_pairs(cfg["prox_radius"] * s, output_type="ndarray")
    if len(pairs):
        pa, pb = plab[pairs[:, 0]], plab[pairs[:, 1]]
        mm = pa != pb
        prox = np.unique(np.sort(np.stack([pa[mm], pb[mm]], 1), 1), axis=0) if mm.any() else np.zeros((0, 2), np.int64)
        if len(prox):
            dist = np.linalg.norm(pos[prox[:, 0]] - pos[prox[:, 1]], axis=1)
            prox = prox[dist < cfg["prox_max_centroid"] * s]
    else:
        prox = np.zeros((0, 2), np.int64)
    edges, etype = _merge_edges(topo_e, prox, nn)
    edges, etype = _bridge_components(pos, edges, etype)

    meta = {"topology": topo, "n_nodes": int(nn), "n_edges": int(len(edges)),
            "n_points": int(len(pts)), "n_faces_used": int(mesh.n_faces)}
    if extra_meta:
        meta.update(extra_meta)
    return CaveGraph(name=name, pos=pos, normal=normal, eig=eig, area=area, edges=edges, edge_type=etype,
                     spacing=s, env=np.asarray(env, np.float32), points=pts, point_normals=pn.astype(np.float32),
                     point_label=plab, meta=meta)


def _merge_edges(topo_e: np.ndarray, prox: np.ndarray, n: int):
    keys = set(map(tuple, topo_e.tolist()))
    extra = [tuple(e) for e in prox.tolist() if tuple(e) not in keys]
    edges = np.array(list(map(tuple, topo_e.tolist())) + extra, dtype=np.int64).reshape(-1, 2)
    etype = np.array([0] * len(topo_e) + [1] * len(extra), dtype=np.int64)
    return edges, etype


def _bridge_components(pos: np.ndarray, edges: np.ndarray, etype: np.ndarray):
    n = len(pos)
    while True:
        g = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)) if len(edges) \
            else sparse.coo_matrix((n, n))
        nc, lab = csgraph.connected_components(g, directed=False)
        if nc <= 1:
            return edges, etype
        # liga a maior componente à mais próxima das demais
        big = np.argmax(np.bincount(lab))
        ia = np.nonzero(lab == big)[0]
        ib = np.nonzero(lab != big)[0]
        dist, j = cKDTree(pos[ib]).query(pos[ia])
        a = ia[int(np.argmin(dist))]
        b = ib[j[int(np.argmin(dist))]]
        edges = np.vstack([edges, np.sort([a, b])[None]])
        etype = np.append(etype, 2)
