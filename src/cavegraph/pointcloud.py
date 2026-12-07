"""Algoritmos de nuvem de pontos (numpy/scipy puros).

* Amostragem uniforme por área na superfície da malha (com normais)
* Subamostragem por voxel (voxel grid downsampling)
* Farthest Point Sampling (FPS)
* Remoção estatística de outliers (SOR)
* Estimativa de normais e descritores por PCA local (linearidade,
  planaridade, esfericidade, variação de superfície / curvatura)
* Grafos k-NN e por raio
* Distância de Chamfer e F-score para avaliação
* Geração de pontos a partir de um patch gaussiano (reconstrução)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int, rng: np.random.Generator):
    """Amostra ``n`` pontos uniformemente por área. Retorna (pontos, normais, id_triângulo)."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    p = area / area.sum()
    tri = rng.choice(len(faces), size=n, p=p)
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    a, b, c = 1 - r1, r1 * (1 - r2), r1 * r2
    pts = a[:, None] * v0[tri] + b[:, None] * v1[tri] + c[:, None] * v2[tri]
    nrm = cr[tri] / np.maximum(np.linalg.norm(cr[tri], axis=1), 1e-300)[:, None]
    return pts, nrm, tri


def voxel_downsample(points: np.ndarray, voxel: float, *attrs: np.ndarray):
    """Média dos pontos (e atributos) em cada voxel de lado ``voxel``."""
    q = np.floor((points - points.min(0)) / voxel).astype(np.int64)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = []
    for arr in (points,) + attrs:
        acc = np.zeros((len(cnt),) + arr.shape[1:])
        np.add.at(acc, inv, arr)
        out.append(acc / cnt.reshape((-1,) + (1,) * (arr.ndim - 1)))
    return out[0] if not attrs else tuple(out)


def farthest_point_sampling(points: np.ndarray, k: int, rng: np.random.Generator | None = None,
                            start: int | None = None) -> np.ndarray:
    """FPS clássico O(n·k): escolhe iterativamente o ponto mais distante do conjunto já escolhido."""
    n = len(points)
    k = min(k, n)
    if start is None:
        start = int(rng.integers(n)) if rng is not None else 0
    idx = np.empty(k, dtype=np.int64)
    idx[0] = start
    d = np.linalg.norm(points - points[start], axis=1)
    for i in range(1, k):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(points - points[idx[i]], axis=1))
    return idx


def statistical_outlier_removal(points: np.ndarray, k: int = 16, std_ratio: float = 2.0) -> np.ndarray:
    """Máscara de pontos mantidos: remove pontos cuja distância média aos k vizinhos
    excede média + std_ratio·desvio (como no PCL/Open3D)."""
    if len(points) <= k:
        return np.ones(len(points), bool)
    d, _ = cKDTree(points).query(points, k=k + 1)
    md = d[:, 1:].mean(1)
    return md <= md.mean() + std_ratio * md.std()


def pca_eig(cov: np.ndarray):
    """Autovalores (desc.) e autovetores (colunas, mesma ordem) de covariâncias em lote (...,3,3)."""
    w, v = np.linalg.eigh(cov)
    return w[..., ::-1].clip(min=0), v[..., ::-1]


def estimate_normals(points: np.ndarray, k: int = 16):
    """Normais por PCA local (autovetor do menor autovalor) + autovalores (desc.)."""
    k = min(k, len(points))
    _, nn = cKDTree(points).query(points, k=k)
    nb = points[nn]
    c = nb - nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", c, c) / k
    w, v = pca_eig(cov)
    return v[..., 2], w


def shape_descriptors(eigvals: np.ndarray) -> np.ndarray:
    """Descritores geométricos clássicos (Weinmann et al.) a partir de λ1>=λ2>=λ3.

    Retorna [linearidade, planaridade, esfericidade, variação_de_superfície].
    """
    l1, l2, l3 = eigvals[..., 0], eigvals[..., 1], eigvals[..., 2]
    s = np.maximum(l1, 1e-12)
    tot = np.maximum(l1 + l2 + l3, 1e-12)
    return np.stack([(l1 - l2) / s, (l2 - l3) / s, l3 / s, l3 / tot], -1)


def knn_graph(points: np.ndarray, k: int) -> np.ndarray:
    _, nn = cKDTree(points).query(points, k=k + 1)
    src = np.repeat(np.arange(len(points)), k)
    e = np.stack([src, nn[:, 1:].ravel()], 1)
    e = np.sort(e, 1)
    return np.unique(e, axis=0)


def radius_graph(points: np.ndarray, r: float) -> np.ndarray:
    return cKDTree(points).query_pairs(r, output_type="ndarray")


def chamfer(a: np.ndarray, b: np.ndarray, threshold: float | None = None) -> dict:
    """Distância de Chamfer (média das distâncias ao vizinho mais próximo nos dois sentidos).

    Com ``threshold`` também calcula precisão/revocação/F-score (Tatarchenko et al., 2019).
    """
    if len(a) == 0 or len(b) == 0:
        return {"chamfer": float("nan"), "a_to_b": float("nan"), "b_to_a": float("nan"),
                "precision": 0.0, "recall": 0.0, "fscore": 0.0}
    dab, _ = cKDTree(b).query(a)
    dba, _ = cKDTree(a).query(b)
    out = {"a_to_b": float(dab.mean()), "b_to_a": float(dba.mean()),
           "chamfer": float(0.5 * (dab.mean() + dba.mean()))}
    if threshold is not None:
        p = float((dab <= threshold).mean())
        r = float((dba <= threshold).mean())
        out.update(precision=p, recall=r, fscore=0.0 if p + r == 0 else 2 * p * r / (p + r))
    return out


def orthonormal_frame(normal: np.ndarray, hint: np.ndarray | None = None):
    """Dois vetores ortonormais ao ``normal`` (o primeiro alinhado à projeção de ``hint``)."""
    n = normal / max(np.linalg.norm(normal), 1e-12)
    if hint is None or np.linalg.norm(hint - (hint @ n) * n) < 1e-6:
        hint = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = hint - (hint @ n) * n
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def sample_gaussian_patch(center, normal, stds, n: int, rng: np.random.Generator, hint=None) -> np.ndarray:
    """Gera ``n`` pontos de um patch de superfície modelado como gaussiana anisotrópica:
    desvios ``stds = (σ1, σ2, σ3)`` ao longo de (u, v, normal)."""
    u, v = orthonormal_frame(np.asarray(normal, float), None if hint is None else np.asarray(hint, float))
    z = rng.standard_normal((n, 3)) * np.asarray(stds)[None]
    return center + z[:, :1] * u + z[:, 1:2] * v + z[:, 2:3] * normal


# --------------------------------------------------------------------------- métricas de classificação
# (implementadas aqui para não depender do scikit-learn, cuja importação tardia
#  conflita com DLLs do PyTorch/pyarrow em alguns ambientes Windows)

def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Área sob a curva ROC via estatística de Mann–Whitney (com empates)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def f1_binary(y: np.ndarray, pred: np.ndarray) -> float:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp = float((y & pred).sum())
    den = float(y.sum() + pred.sum())
    return 0.0 if den == 0 else 2 * tp / den
