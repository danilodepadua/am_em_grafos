"""TopTri — estrutura de dados topológica baseada em triângulos.

Implementação em Python/numpy inspirada na estrutura TopTri descrita em:

* Figueiredo, M., Rodrigues, J. I., Silvestre, I., Veiga-Pires, C. (2014).
  "A Topological Framework for Interactive Queries on 3D Models in the Web".
  The Scientific World Journal. (PMC3997994)
* Rodrigues, J. I., Figueiredo, M. et al. "Geometrical and Topological
  Modelling: A Fast Computation of Spatial 3D TLS Data Selections" (IEEE 7207197).

Relações de incidência/adjacência para consultas topológicas em O(1)/O(k):

* TV (triângulo -> vértices): ``T[t] = (v0, v1, v2)``
* VT (vértice -> triângulos incidentes): CSR em ``vt_offsets``/``vt_index``
* TT (triângulo -> vizinhos pela aresta): ``TT[t, k]`` é o vizinho pela aresta
  k = (T[t,k], T[t,(k+1)%3]); -1 indica borda.
* EV / ET: arestas únicas e seus triângulos (derivadas de TT).

Consultas: k-anéis, componentes conexas, bordas, característica de Euler e
gênero, seleção espacial por crescimento de região via TT a partir de um
triângulo semente.
"""
from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph


class TopTri:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.V = np.asarray(vertices, dtype=np.float64)
        self.T = np.asarray(faces, dtype=np.int64)
        self.nv = len(self.V)
        self.nt = len(self.T)
        self._build_vt()
        self._build_tt()
        self._normals = self._areas = self._centroids = None

    # ------------------------------------------------------------------ construção
    def _build_vt(self) -> None:
        flat = self.T.ravel()
        order = np.argsort(flat, kind="stable")
        self.vt_index = (order // 3).astype(np.int64)
        counts = np.bincount(flat, minlength=self.nv)
        self.vt_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    def _build_tt(self) -> None:
        a = self.T
        b = np.roll(self.T, -1, axis=1)  # aresta k = (T[k], T[k+1])
        lo = np.minimum(a, b).ravel()
        hi = np.maximum(a, b).ravel()
        key = lo * np.int64(self.nv) + hi
        order = np.argsort(key, kind="stable")
        sk = key[order]
        same = np.nonzero(sk[1:] == sk[:-1])[0]
        tt = -np.ones(3 * self.nt, dtype=np.int64)
        h1, h2 = order[same], order[same + 1]
        tt[h1] = h2 // 3
        tt[h2] = h1 // 3
        self.TT = tt.reshape(self.nt, 3)
        # arestas únicas (EV) e multiplicidade (para detectar não-manifold)
        uniq, first, counts = np.unique(sk, return_index=True, return_counts=True)
        self.EV = np.stack([uniq // self.nv, uniq % self.nv], 1)
        self.edge_multiplicity = counts
        self.n_nonmanifold_edges = int((counts > 2).sum())
        self.n_boundary_edges = int((counts == 1).sum())

    # ------------------------------------------------------------------ geometria
    @property
    def face_normals(self) -> np.ndarray:
        if self._normals is None:
            v, t = self.V, self.T
            n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            a = np.linalg.norm(n, axis=1)
            self._areas = 0.5 * a
            self._normals = n / np.maximum(a, 1e-300)[:, None]
        return self._normals

    @property
    def face_areas(self) -> np.ndarray:
        if self._areas is None:
            _ = self.face_normals
        return self._areas

    @property
    def face_centroids(self) -> np.ndarray:
        if self._centroids is None:
            self._centroids = self.V[self.T].mean(axis=1)
        return self._centroids

    def vertex_normals(self) -> np.ndarray:
        n = np.zeros_like(self.V)
        w = self.face_normals * self.face_areas[:, None]
        for k in range(3):
            np.add.at(n, self.T[:, k], w)
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]

    # ------------------------------------------------------------------ relações
    def vt(self, v: int) -> np.ndarray:
        """Triângulos incidentes ao vértice v (relação VT)."""
        return self.vt_index[self.vt_offsets[v]:self.vt_offsets[v + 1]]

    def vv(self, v: int) -> np.ndarray:
        """Vértices adjacentes a v (derivado de VT + TV)."""
        nb = np.unique(self.T[self.vt(v)].ravel())
        return nb[nb != v]

    def tt(self, t: int) -> np.ndarray:
        """Triângulos adjacentes a t (relação TT), sem bordas."""
        n = self.TT[t]
        return n[n >= 0]

    def adjacency(self, weighted: bool = True) -> sparse.csr_matrix:
        """Grafo dual (triângulo-triângulo) como matriz esparsa simétrica."""
        rows = np.repeat(np.arange(self.nt), 3)
        cols = self.TT.ravel()
        ok = cols >= 0
        rows, cols = rows[ok], cols[ok]
        if weighted:
            c = self.face_centroids
            w = np.linalg.norm(c[rows] - c[cols], axis=1) + 1e-12
        else:
            w = np.ones(len(rows))
        m = sparse.csr_matrix((w, (rows, cols)), shape=(self.nt, self.nt))
        return m.maximum(m.T)

    # ------------------------------------------------------------------ consultas topológicas
    def connected_components(self) -> np.ndarray:
        _, lab = csgraph.connected_components(self.adjacency(weighted=False), directed=False)
        return lab

    def boundary_edges(self) -> np.ndarray:
        """Arestas de borda (pertencem a um só triângulo) como pares de vértices."""
        t, k = np.nonzero(self.TT < 0)
        return np.stack([self.T[t, k], self.T[t, (k + 1) % 3]], 1)

    def boundary_loops(self) -> int:
        """Número de laços de borda (buracos/aberturas, ex.: entradas da caverna)."""
        be = self.boundary_edges()
        if len(be) == 0:
            return 0
        verts, inv = np.unique(be.ravel(), return_inverse=True)
        inv = inv.reshape(-1, 2)
        g = sparse.csr_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(verts),) * 2)
        n, _ = csgraph.connected_components(g, directed=False)
        return int(n)

    def euler_characteristic(self) -> int:
        used = np.unique(self.T.ravel())
        return int(len(used) - len(self.EV) + self.nt)

    def genus(self) -> float:
        """Gênero estimado g = (2C - chi - b) / 2 (superfícies orientáveis).

        Em cavernas, o gênero aproxima o número de laços (galerias que se
        reencontram). Para malhas não-manifold/ruidosas é apenas uma estimativa.
        """
        c = int(self.connected_components().max() + 1) if self.nt else 0
        return max(0.0, (2 * c - self.euler_characteristic() - self.boundary_loops()) / 2)

    def k_ring(self, t: int, k: int) -> np.ndarray:
        """Triângulos a no máximo k passos de t pela relação TT."""
        seen = {t}
        frontier = [t]
        for _ in range(k):
            nxt = []
            for u in frontier:
                for w in self.tt(u):
                    if w not in seen:
                        seen.add(int(w))
                        nxt.append(int(w))
            frontier = nxt
        return np.fromiter(seen, dtype=np.int64)

    # ------------------------------------------------------------------ seleção espacial
    def grow_region(self, seed: int, predicate: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Seleção por crescimento de região a partir de ``seed`` usando TT.

        ``predicate`` recebe índices de triângulos e devolve máscara booleana.
        Custo proporcional ao tamanho da seleção, não ao da malha.
        """
        if not predicate(np.array([seed]))[0]:
            return np.zeros(0, dtype=np.int64)
        selected = np.zeros(self.nt, bool)
        selected[seed] = True
        q = deque([seed])
        while q:
            batch = np.array([q.popleft() for _ in range(min(len(q), 4096))])
            nb = self.TT[batch].ravel()
            nb = np.unique(nb[nb >= 0])
            nb = nb[~selected[nb]]
            if len(nb) == 0:
                continue
            nb = nb[predicate(nb)]
            selected[nb] = True
            q.extend(nb.tolist())
        return np.nonzero(selected)[0]

    def select_sphere(self, center, radius: float, seed: int | None = None) -> np.ndarray:
        c = np.asarray(center, dtype=np.float64)
        pred = lambda idx: np.linalg.norm(self.face_centroids[idx] - c, axis=1) <= radius  # noqa: E731
        if seed is None:
            return np.nonzero(pred(np.arange(self.nt)))[0]
        return self.grow_region(seed, pred)

    def select_box(self, lo, hi, seed: int | None = None) -> np.ndarray:
        lo, hi = np.asarray(lo), np.asarray(hi)
        pred = lambda idx: np.all((self.face_centroids[idx] >= lo) & (self.face_centroids[idx] <= hi), axis=1)  # noqa: E731
        if seed is None:
            return np.nonzero(pred(np.arange(self.nt)))[0]
        return self.grow_region(seed, pred)

    def select_by_normal(self, seed: int, max_angle_deg: float) -> np.ndarray:
        """Região suave: cresce enquanto a normal não desvia mais que ``max_angle`` da semente."""
        n0 = self.face_normals[seed]
        cosm = np.cos(np.radians(max_angle_deg))
        return self.grow_region(seed, lambda idx: self.face_normals[idx] @ n0 >= cosm)

    # ------------------------------------------------------------------ segmentação
    def geodesic_patches(self, seeds: np.ndarray) -> np.ndarray:
        """Particiona a superfície em patches: cada triângulo vai para a semente
        geodesicamente mais próxima (Dijkstra multi-fonte no grafo dual TT).
        Triângulos inalcançáveis (outras componentes) vão para a semente euclidiana mais próxima.
        """
        dist, _, src = csgraph.dijkstra(self.adjacency(True), directed=False, indices=seeds,
                                        min_only=True, return_predecessors=True)
        label = -np.ones(self.nt, dtype=np.int64)
        ok = np.isfinite(dist)
        seed_pos = {int(s): i for i, s in enumerate(seeds)}
        label[ok] = np.array([seed_pos[int(s)] for s in src[ok]], dtype=np.int64) if ok.any() else []
        if (~ok).any():
            from scipy.spatial import cKDTree
            tree = cKDTree(self.face_centroids[seeds])
            _, nn = tree.query(self.face_centroids[~ok])
            label[~ok] = nn
        return label

    def stats(self) -> dict:
        comps = self.connected_components() if self.nt else np.zeros(0, int)
        return {
            "n_vertices": self.nv,
            "n_triangles": self.nt,
            "n_edges": int(len(self.EV)),
            "n_components": int(comps.max() + 1) if len(comps) else 0,
            "n_boundary_edges": self.n_boundary_edges,
            "n_boundary_loops": self.boundary_loops(),
            "n_nonmanifold_edges": self.n_nonmanifold_edges,
            "euler_characteristic": self.euler_characteristic(),
            "genus_estimate": self.genus(),
            "surface_area": float(self.face_areas.sum()),
        }
