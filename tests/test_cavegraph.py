"""Testes unitários (rodar com: python -m unittest discover -s tests -v)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cavegraph.config import load_config  # noqa: E402
from cavegraph.dataset import NODE_F, EDGE_F, collate, make_sample, sample_observed_mask  # noqa: E402
from cavegraph.environment import ENV_DIM, encode_env, koppen_main_group  # noqa: E402
from cavegraph.graph_builder import CaveGraph, build_cave_graph  # noqa: E402
from cavegraph.io_mesh import Mesh, load_mesh, save_ply, weld  # noqa: E402
from cavegraph.pointcloud import chamfer, estimate_normals, farthest_point_sampling, sample_surface  # noqa: E402
from cavegraph.synthetic import generate_cave, sample_environment  # noqa: E402
from cavegraph.toptri import TopTri  # noqa: E402


def icosphere_like(n_lat=10, n_lon=16):
    th = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    v = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    v = np.vstack([v, [[0, 0, 1], [0, 0, -1]]])
    top, bot = len(v) - 2, len(v) - 1
    f = []
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            c, d = a + n_lon, b + n_lon
            f += [[a, c, b], [b, c, d]]
    for j in range(n_lon):
        f.append([top, j, (j + 1) % n_lon])
        k = (n_lat - 2) * n_lon
        f.append([bot, k + (j + 1) % n_lon, k + j])
    return Mesh(v, np.array(f))


def torus(R=3.0, r=1.0, n=24, m=12):
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    w = np.linspace(0, 2 * np.pi, m, endpoint=False)
    U, W = np.meshgrid(u, w, indexing="ij")
    v = np.stack([(R + r * np.cos(W)) * np.cos(U), (R + r * np.cos(W)) * np.sin(U), r * np.sin(W)], -1).reshape(-1, 3)
    f = []
    for i in range(n):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m
            f += [[a, c, b], [b, c, d]]
    return Mesh(v, np.array(f))


class TestTopTri(unittest.TestCase):
    def test_sphere_closed_genus0(self):
        m = icosphere_like()
        t = TopTri(m.vertices, m.faces)
        st = t.stats()
        self.assertEqual(st["n_boundary_edges"], 0)
        self.assertEqual(st["euler_characteristic"], 2)
        self.assertEqual(st["genus_estimate"], 0)
        self.assertTrue((t.TT >= 0).all())
        # TT é simétrica
        for tri in range(0, t.nt, 7):
            for nb in t.tt(tri):
                self.assertIn(tri, t.tt(nb))

    def test_torus_genus1(self):
        m = torus()
        self.assertEqual(TopTri(m.vertices, m.faces).genus(), 1)

    def test_vt_relation(self):
        m = icosphere_like()
        t = TopTri(m.vertices, m.faces)
        for v in range(0, t.nv, 5):
            tris = t.vt(v)
            self.assertTrue(np.all(np.any(t.T[tris] == v, axis=1)))
            self.assertEqual(len(tris), int((t.T == v).sum()))

    def test_boundary_and_selection(self):
        m = icosphere_like()
        keep = m.vertices[m.faces].mean(1)[:, 2] < 0.5  # corta a calota: abre um buraco
        t = TopTri(m.vertices, m.faces[keep])
        self.assertEqual(t.boundary_loops(), 1)
        sel = t.select_sphere([0, 0, -1], 0.6, seed=int(np.argmin(t.face_centroids[:, 2])))
        brute = t.select_sphere([0, 0, -1], 0.6)
        self.assertEqual(set(sel.tolist()), set(brute.tolist()))

    def test_patches_cover(self):
        m = icosphere_like(20, 30)
        t = TopTri(m.vertices, m.faces)
        seeds = farthest_point_sampling(t.face_centroids, 12, np.random.default_rng(0))
        lab = t.geodesic_patches(seeds)
        self.assertEqual(set(lab.tolist()), set(range(12)))


class TestIO(unittest.TestCase):
    def test_stl_roundtrip_weld(self):
        m = icosphere_like()
        tri = m.vertices[m.faces].astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.stl"
            rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            rec["v"] = tri
            p.write_bytes(b"\0" * 80 + np.uint32(len(tri)).tobytes() + rec.tobytes())
            w = weld(load_mesh(p))
            self.assertEqual(w.n_vertices, m.n_vertices)
            self.assertEqual(w.n_faces, m.n_faces)
            q = Path(d) / "y.ply"
            save_ply(q, m.vertices, faces=m.faces)
            m2 = load_mesh(q)
            self.assertEqual(m2.n_faces, m.n_faces)
            np.testing.assert_allclose(m2.vertices, m.vertices, atol=1e-6)


class TestPointCloud(unittest.TestCase):
    def test_sampling_and_normals(self):
        rng = np.random.default_rng(0)
        m = icosphere_like(30, 40)
        pts, nrm, _ = sample_surface(m.vertices, m.faces, 4000, rng)
        r = np.linalg.norm(pts, axis=1)
        self.assertGreater(r.min(), 0.95)
        n2, _ = estimate_normals(pts, 16)
        cos = np.abs(np.einsum("ij,ij->i", n2, pts / r[:, None]))
        self.assertGreater(np.median(cos), 0.98)

    def test_chamfer(self):
        a = np.random.default_rng(0).random((500, 3))
        self.assertAlmostEqual(chamfer(a, a, 0.01)["chamfer"], 0.0)
        self.assertAlmostEqual(chamfer(a, a + [1, 0, 0], 0.01)["fscore"], 0.0)


class TestEnvironment(unittest.TestCase):
    def test_encode(self):
        v = encode_env({"lat": 45, "lon": 10, "mean_temp_c": 10, "annual_precip_mm": 1000, "koppen": "Cfb",
                        "lithology": "limestone", "genesis": "karst"})
        self.assertEqual(len(v), ENV_DIM)
        self.assertEqual(v[-1], 1)
        self.assertEqual(encode_env(None).sum(), 0)

    def test_koppen(self):
        lat = 50
        self.assertEqual(koppen_main_group(np.full(12, 25.0), np.full(12, 200.0), lat), "A")
        self.assertEqual(koppen_main_group(np.full(12, 2.0), np.full(12, 50.0), lat), "E")
        self.assertEqual(koppen_main_group(np.full(12, 20.0), np.full(12, 5.0), lat), "B")


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_config()["graph"]
        cfg = dict(cfg, target_nodes=64)
        rng = np.random.default_rng(1)
        mesh, env = generate_cave(rng, sample_environment(rng))
        cls.G = build_cave_graph(mesh, "t", encode_env(env), cfg, rng)

    def test_graph_connected_and_saved(self):
        G = self.G
        self.assertGreater(G.n, 30)
        with tempfile.TemporaryDirectory() as d:
            G.save(Path(d) / "g.npz")
            H = CaveGraph.load(Path(d) / "g.npz")
            self.assertEqual(H.n, G.n)
            np.testing.assert_array_equal(H.edges, G.edges)

    def test_sample_and_model(self):
        import torch
        from cavegraph.model import CaveCompletionNet, completion_loss
        rng = np.random.default_rng(0)
        samples = []
        for strat in ("bfs", "eden", "cut"):
            mask = sample_observed_mask(self.G, 0.5, rng, strat)
            self.assertTrue(0 < mask.sum() < self.G.n)
            s = make_sample(self.G, mask, 4, rng, augment=True)
            self.assertEqual(s["x"].shape[1], NODE_F)
            self.assertEqual(s["edge_attr"].shape[1], EDGE_F)
            self.assertGreater(s["frontier"].sum(), 0)
            samples.append(s)
        b = collate(samples)
        net = CaveCompletionNet(32, 2, 4)
        loss, logs = completion_loss(net(b), b)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_grow(self):
        from cavegraph.reconstruct import baseline_proposer, grow, state_from_graph
        rc = load_config()["reconstruct"]
        mask = sample_observed_mask(self.G, 0.5, np.random.default_rng(0), "bfs")
        st, _ = state_from_graph(self.G, mask)
        n0 = len(st.pos)
        st = grow(st, baseline_proposer(), rc, use_budget=False)
        self.assertGreaterEqual(len(st.pos), n0)
        self.assertEqual(len(st.edges), len(st.etype))


if __name__ == "__main__":
    unittest.main()
