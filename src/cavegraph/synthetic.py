"""Gerador procedural de cavernas sintéticas condicionadas ao ambiente.

Complementa os poucos modelos reais. Morfologia em função da gênese, litologia
e clima (heurísticas qualitativas da espeleogênese, não modelo físico):

* cárstica (carbonatos): rede ramificada; mais precipitação => mais ramos,
  laços e condutos maiores; clima quente e úmido => mais dissolução;
  congelamento => salões de abatimento e paredes mais rugosas.
* tubo de lava (basalto): longo, pouco sinuoso, quase horizontal, seção larga
  e achatada, poucas bifurcações.
* blocos (granito/gnaisse): salões pequenos interligados, grande variação
  vertical, paredes muito rugosas.
* fenda tectônica: passagens retilíneas, estreitas e altas ao longo de um plano.
* marinha: conduto horizontal ao nível do mar, estreitando para o interior.
* erosiva/abrigo: salão raso e largo, aberto para fora.
* antrópica: túneis retilíneos, ângulos retos, seção quadrada.
"""
from __future__ import annotations

import numpy as np

from .environment import GENESIS
from .io_mesh import Mesh, concat_meshes

GENESIS_P = [0.34, 0.10, 0.16, 0.12, 0.12, 0.10, 0.06]
LITHO_BY_GENESIS = {
    "karst": (["limestone", "dolomite", "marble", "gypsum"], [0.7, 0.13, 0.12, 0.05]),
    "lava_tube": (["basalt"], [1.0]),
    "boulder": (["granite", "gneiss", "sandstone", "limestone"], [0.5, 0.25, 0.15, 0.1]),
    "crevice": (["granite", "gneiss", "sandstone", "limestone"], [0.35, 0.25, 0.2, 0.2]),
    "sea": (["limestone", "chalk", "sandstone", "basalt", "granite"], [0.4, 0.15, 0.2, 0.15, 0.1]),
    "erosion": (["sandstone", "conglomerate", "limestone", "tuff"], [0.4, 0.2, 0.25, 0.15]),
    "anthropogenic": (["tuff", "sandstone", "gypsum", "limestone"], [0.35, 0.3, 0.15, 0.2]),
}


def _approx_koppen(t: float, p: float) -> str:
    if t < -1.0:
        return "E"
    if p < 20 * (t + 7):
        return "B"
    if t >= 22:
        return "A"
    return "C" if t >= 8 else "D"


def sample_environment(rng: np.random.Generator) -> dict:
    gen = str(rng.choice(GENESIS, p=GENESIS_P))
    lat = float(rng.uniform(-50, 70))
    lon = float(rng.uniform(-180, 180))
    if gen == "sea":
        elev = float(rng.uniform(0, 30))
    else:
        elev = float(min(rng.lognormal(np.log(400), 0.9), 3500))
    t = float(np.clip(27 - 0.42 * abs(lat) - 6.5 * elev / 1000 + rng.normal(0, 2.5), -10, 28))
    p = float(np.clip(rng.lognormal(np.log(850), 0.65), 80, 5000))
    names, probs = LITHO_BY_GENESIS[gen]
    litho = str(rng.choice(names, p=probs))
    return {"lat": lat, "lon": lon, "elevation_m": elev, "mean_temp_c": t, "annual_precip_mm": p,
            "koppen": _approx_koppen(t, p), "lithology": litho, "genesis": gen}


# --------------------------------------------------------------------------- primitivas

class _Noise:
    """Campo de ruído suave 3D = soma de senoides com direções/fases aleatórias."""

    def __init__(self, rng, scale: float, n: int = 8):
        self.w = rng.normal(size=(n, 3)) / scale
        self.ph = rng.uniform(0, 2 * np.pi, n)
        a = rng.uniform(0.3, 1.0, n)
        self.a = a / a.sum()

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return (self.a * np.sin(p @ self.w.T + self.ph)).sum(-1)


def _frames(path: np.ndarray):
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    up = np.array([0.0, 0, 1])
    side = np.cross(t, up)
    bad = np.linalg.norm(side, axis=1) < 1e-3
    side[bad] = np.cross(t[bad], [1.0, 0, 0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    vert = np.cross(side, t)
    return t, side, vert


def _resample(path, widths, heights, step):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = int(np.clip(np.ceil(s[-1] / max(step, 1e-6)), 2, 700)) + 1
    u = np.linspace(0, s[-1], n)
    p = np.stack([np.interp(u, s, path[:, k]) for k in range(3)], 1)
    return p, np.interp(u, s, widths), np.interp(u, s, heights)


def tube(path, widths, heights, noise, rough, ring=24, squareness=2.0, floor=None, caps=(True, True)) -> Mesh:
    """Varre uma seção transversal (superelipse) ao longo de ``path``.

    O caminho é reamostrado para que os anéis fiquem espaçados ~ ao tamanho de
    uma aresta do anel (triângulos bem-formados). ``floor`` em [0,1] achata o
    piso (sedimento) a essa fração da altura.
    """
    path = np.asarray(path, float)
    widths, heights = np.asarray(widths, float), np.asarray(heights, float)
    perim = np.pi * (widths.mean() + heights.mean())
    path, widths, heights = _resample(path, widths, heights, perim / ring)
    n = len(path)
    _, side, vert = _frames(path)
    ang = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    e = 2.0 / squareness
    cu = np.sign(c) * np.abs(c) ** e
    su = np.sign(s) * np.abs(s) ** e
    off = (cu[None, :, None] * widths[:, None, None] * side[:, None, :]
           + su[None, :, None] * heights[:, None, None] * vert[:, None, :])
    pts = path[:, None, :] + off
    pts = path[:, None, :] + off * (1 + rough * noise(pts.reshape(-1, 3)).reshape(n, ring))[..., None]
    if floor is not None:
        zmin = path[:, 2] - floor * heights
        pts[..., 2] = np.maximum(pts[..., 2], zmin[:, None])
    v = pts.reshape(-1, 3)
    i = np.arange(n - 1)[:, None]
    j = np.arange(ring)[None, :]
    a = i * ring + j
    b = i * ring + (j + 1) % ring
    cc = (i + 1) * ring + j
    d = (i + 1) * ring + (j + 1) % ring
    f = np.concatenate([np.stack([a, cc, b], -1).reshape(-1, 3), np.stack([b, cc, d], -1).reshape(-1, 3)])
    verts = [v]
    faces = [f]
    nv = len(v)
    for k, (on, row) in enumerate(zip(caps, (0, n - 1))):
        if not on:
            continue
        tip = path[row] + (path[row] - path[row - 1 if row else 1]) * 0.3
        verts.append(tip[None])
        ids = row * ring + np.arange(ring)
        fan = np.stack([ids, np.roll(ids, -1), np.full(ring, nv)], 1)
        faces.append(fan if k == 1 else fan[:, ::-1])
        nv += 1
    return Mesh(np.concatenate(verts), np.concatenate(faces).astype(np.int64))


def chamber(center, radii, noise, rough, nlat=24, nlon=44, floor=None, open_side=None) -> Mesh:
    """Salão: elipsoide com ruído radial; ``open_side`` remove a face frontal (abrigo)."""
    th = np.linspace(0, np.pi, nlat + 1)
    ph = np.linspace(0, 2 * np.pi, nlon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    pts = center + d * np.asarray(radii)
    pts = center + (pts - center) * (1 + rough * noise(pts))[:, None]
    if floor is not None:
        pts[:, 2] = np.maximum(pts[:, 2], center[2] - floor * radii[2])
    i = np.arange(nlat)[:, None]
    j = np.arange(nlon)[None, :]
    a = i * nlon + j
    b = i * nlon + (j + 1) % nlon
    c = (i + 1) * nlon + j
    dd = (i + 1) * nlon + (j + 1) % nlon
    f = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, dd], -1).reshape(-1, 3)])
    if open_side is not None:
        cen = pts[f].mean(1)
        f = f[(cen - center) @ open_side < 0.35 * np.linalg.norm(radii)]
    return Mesh(pts, f.astype(np.int64))


def random_walk(rng, start, heading, length, step, sinuosity, incl_std, max_incl, incl_bias=0.0):
    az = np.arctan2(heading[1], heading[0])
    inc = np.arcsin(np.clip(heading[2], -1, 1))
    pts = [np.asarray(start, float)]
    for _ in range(max(2, int(length / step))):
        az += rng.normal(0, sinuosity)
        inc = np.clip(0.7 * inc + rng.normal(incl_bias, incl_std), -max_incl, max_incl)
        d = np.array([np.cos(inc) * np.cos(az), np.cos(inc) * np.sin(az), np.sin(inc)])
        pts.append(pts[-1] + step * d)
    return np.array(pts)


def _rand_dir(rng, horizontal=True):
    a = rng.uniform(0, 2 * np.pi)
    z = 0.0 if horizontal else rng.uniform(-0.5, 0.5)
    v = np.array([np.cos(a), np.sin(a), z])
    return v / np.linalg.norm(v)


def _smooth(x, k=5):
    if len(x) < k:
        return x
    ker = np.ones(k) / k
    return np.convolve(np.pad(x, k // 2, mode="edge"), ker, mode="valid")


# --------------------------------------------------------------------------- gerador

def generate_cave(rng: np.random.Generator, env: dict | None = None) -> tuple[Mesh, dict]:
    env = env or sample_environment(rng)
    gen = env["genesis"]
    t, p = env["mean_temp_c"], env["annual_precip_mm"]
    frost = 1.0 if t < 3 else 0.0
    wet = np.tanh((p - 800) / 800)          # -1 (árido) .. +1 (muito úmido)
    warm = np.tanh((t - 10) / 10)
    soluble = env["lithology"] in ("limestone", "dolomite", "marble", "gypsum", "chalk")
    noise = _Noise(rng, scale=rng.uniform(2, 6))
    parts: list[Mesh] = []
    paths: list[np.ndarray] = []

    def add_tube(path, w, h, rough, **kw):
        w = _smooth(np.asarray(w, float))
        h = _smooth(np.asarray(h, float))
        parts.append(tube(path, w, h, noise, rough, **kw))
        paths.append(path)

    def var(n, base, amp=0.25):
        return base * (1 + amp * np.sin(np.linspace(0, rng.uniform(2, 8), n) + rng.uniform(0, 6))
                       + 0.1 * rng.normal(size=n))

    if gen == "karst":
        L = rng.uniform(60, 180) * (1 + 0.4 * wet)
        r0 = rng.uniform(1.0, 2.2) * (1 + 0.35 * wet + 0.15 * warm) * (1.0 if soluble else 0.7)
        rough = 0.12 + 0.12 * frost
        main = random_walk(rng, [0, 0, 0], _rand_dir(rng), L, 2.0, 0.22, 0.12, 0.5)
        n = len(main)
        add_tube(main, var(n, r0), var(n, r0 * rng.uniform(0.7, 1.4)), rough, floor=0.6)
        n_br = min(8, rng.poisson(1.0 + 1.5 * (wet + 1)))
        for _ in range(n_br):
            src = paths[rng.integers(len(paths))]
            k = rng.integers(1, len(src) - 1)
            br = random_walk(rng, src[k], _rand_dir(rng, False), rng.uniform(0.2, 0.6) * L, 2.0, 0.3, 0.2, 0.7)
            m = len(br)
            rb = r0 * rng.uniform(0.5, 0.9)
            add_tube(br, var(m, rb), var(m, rb * rng.uniform(0.7, 1.5)), rough, floor=0.6, caps=(False, True))
        n_loops = rng.binomial(3, min(0.85, max(0.0, 0.25 + 0.35 * wet)))
        for _ in range(n_loops):
            a, b = rng.choice(len(paths), 2)
            pa, pb = paths[a][rng.integers(len(paths[a]))], paths[b][rng.integers(len(paths[b]))]
            if np.linalg.norm(pa - pb) < 8:
                continue
            m = int(np.linalg.norm(pa - pb) / 2) + 2
            lp = np.linspace(pa, pb, m) + np.c_[rng.normal(0, 1.5, (m, 2)), rng.normal(0, 0.5, m)] * \
                np.sin(np.linspace(0, np.pi, m))[:, None]
            rl = r0 * rng.uniform(0.4, 0.7)
            add_tube(lp, var(m, rl), var(m, rl), rough, floor=0.6, caps=(False, False))
        n_ch = rng.poisson(0.6 + 1.2 * frost + 0.4 * (wet + 1))
        for _ in range(min(n_ch, 4)):
            src = paths[rng.integers(len(paths))]
            c = src[rng.integers(len(src))]
            rr = r0 * rng.uniform(2.0, 3.5)
            parts.append(chamber(c, [rr * rng.uniform(1, 1.6), rr, rr * rng.uniform(0.5, 0.9)], noise, rough + 0.05,
                                 floor=0.5))

    elif gen == "lava_tube":
        L = rng.uniform(150, 350)
        r0 = rng.uniform(3, 6)
        main = random_walk(rng, [0, 0, 0], _rand_dir(rng), L, 3.0, 0.07, 0.03, 0.15, incl_bias=-0.03)
        n = len(main)
        add_tube(main, var(n, r0, 0.15), var(n, r0 * rng.uniform(0.55, 0.8), 0.15), 0.05, floor=0.45)
        for _ in range(rng.poisson(0.6)):
            k = rng.integers(n // 4, 3 * n // 4)
            br = random_walk(rng, main[k], _rand_dir(rng), rng.uniform(0.2, 0.5) * L, 3.0, 0.07, 0.03, 0.15)
            m = len(br)
            add_tube(br, var(m, 0.6 * r0, 0.15), var(m, 0.45 * r0, 0.15), 0.05, floor=0.45, caps=(False, True))
        if rng.random() < 0.3:  # tubo trançado (laço)
            a, b = sorted(rng.choice(np.arange(n // 5, 4 * n // 5), 2, replace=False))
            if b - a > 6:
                lp = main[a:b + 1] + np.array([0, 0, 0.0]) + np.cross(main[b] - main[a], [0, 0, 1]) * 0.15 * \
                    np.sin(np.linspace(0, np.pi, b - a + 1))[:, None]
                m = len(lp)
                add_tube(lp, var(m, 0.5 * r0), var(m, 0.4 * r0), 0.05, floor=0.45, caps=(False, False))

    elif gen == "boulder":
        k = rng.integers(4, 10)
        box = rng.uniform(8, 18)
        centers = rng.uniform(-box / 2, box / 2, (k, 3)) * np.array([1, 1, 0.6])
        rough = 0.3 + 0.1 * frost
        for c in centers:
            r = rng.uniform(0.8, 2.2)
            parts.append(chamber(c, r * rng.uniform(0.6, 1.4, 3), noise, rough, nlat=16, nlon=28))
        # conecta por árvore geradora mínima + arestas extras
        from scipy.sparse.csgraph import minimum_spanning_tree
        dm = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        mst = minimum_spanning_tree(dm).tocoo()
        pairs = list(zip(mst.row, mst.col))
        for _ in range(rng.poisson(1.0)):
            pairs.append(tuple(rng.choice(k, 2, replace=False)))
        for a, b in pairs:
            m = max(3, int(dm[a, b] / 1.0))
            lp = np.linspace(centers[a], centers[b], m) + rng.normal(0, 0.3, (m, 3))
            r = rng.uniform(0.4, 0.9)
            add_tube(lp, var(m, r), var(m, r), rough, ring=16, caps=(False, False))

    elif gen == "crevice":
        strike = _rand_dir(rng)
        rough = 0.15 + 0.1 * frost
        n_f = 1 + rng.poisson(0.8)
        normal = np.cross(strike, [0, 0, 1])
        for f in range(min(n_f, 4)):
            start = normal * f * rng.uniform(3, 8) + strike * rng.uniform(-5, 5)
            L = rng.uniform(15, 45)
            pth = random_walk(rng, start, strike * (1 if rng.random() < 0.5 else -1), L, 1.0, 0.04, 0.25, 0.6)
            m = len(pth)
            add_tube(pth, var(m, rng.uniform(0.3, 0.7), 0.3), var(m, rng.uniform(2, 5), 0.3), rough,
                     squareness=3.0)
        if len(paths) > 1:  # liga fraturas paralelas
            for a in range(len(paths) - 1):
                pa, pb = paths[a][len(paths[a]) // 2], paths[a + 1][len(paths[a + 1]) // 2]
                m = max(3, int(np.linalg.norm(pa - pb)))
                add_tube(np.linspace(pa, pb, m), np.full(m, 0.5), np.full(m, 0.9), rough, caps=(False, False))

    elif gen == "sea":
        L = rng.uniform(20, 60)
        r_in = rng.uniform(3, 7)
        main = random_walk(rng, [0, 0, 0], _rand_dir(rng), L, 1.5, 0.1, 0.04, 0.1)
        n = len(main)
        taper = np.linspace(1.0, rng.uniform(0.2, 0.45), n)
        add_tube(main, var(n, r_in) * taper, var(n, r_in * 0.8) * taper, 0.2, floor=0.5, caps=(False, True))
        if rng.random() < 0.5:
            c = main[-1]
            r = r_in * rng.uniform(0.4, 0.8)
            parts.append(chamber(c, [r, r, 0.7 * r], noise, 0.2, floor=0.5))

    elif gen == "erosion":
        c = np.zeros(3)
        rad = np.array([rng.uniform(5, 10), rng.uniform(3, 6), rng.uniform(2, 4)])
        parts.append(chamber(c, rad, noise, 0.15, nlat=30, nlon=56, floor=0.4, open_side=_rand_dir(rng)))
        if rng.random() < 0.4:
            br = random_walk(rng, c, _rand_dir(rng), rng.uniform(8, 20), 1.0, 0.2, 0.1, 0.3)
            m = len(br)
            add_tube(br, var(m, 1.0), var(m, 0.8), 0.15, caps=(False, True))

    elif gen == "anthropogenic":
        pos = np.zeros(3)
        d = np.array([1.0, 0, 0])
        w, h = rng.uniform(0.8, 1.6), rng.uniform(1.0, 1.4)
        nodes = [pos.copy()]
        for _ in range(rng.integers(2, 7)):
            if rng.random() < 0.6:
                d = np.array([-d[1], d[0], 0]) * (1 if rng.random() < 0.5 else -1)
            start = nodes[rng.integers(len(nodes))]
            ln = rng.uniform(5, 18)
            m = max(3, int(ln / 1.0))
            pth = np.linspace(start, start + d * ln, m)
            add_tube(pth, np.full(m, w), np.full(m, h), 0.03, squareness=6.0, floor=0.9, caps=(False, True))
            nodes.append(pth[-1])
    else:
        raise ValueError(gen)

    mesh = concat_meshes(parts)
    mesh.vertices = mesh.vertices - mesh.vertices.mean(0)
    return mesh, env
