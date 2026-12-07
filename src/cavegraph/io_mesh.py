"""Leitura/escrita de malhas e nuvens de pontos em numpy puro.

Leitura: STL (binário e ASCII), PLY (ASCII e binário little/big endian), OBJ,
GLB (glTF 2.0 binário, sem Draco) e ZIP com esses formatos.

Eixos: Z para cima. glTF/GLB (Y para cima) é convertido.
"""
from __future__ import annotations

import io
import json
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MESH_EXTS = (".stl", ".ply", ".obj", ".glb")


@dataclass
class Mesh:
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray     # (F, 3) int64

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def face_areas(self) -> np.ndarray:
        v = self.vertices
        f = self.faces
        return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)

    def bbox_diag(self) -> float:
        if len(self.vertices) == 0:
            return 0.0
        return float(np.linalg.norm(self.vertices.max(0) - self.vertices.min(0)))


# --------------------------------------------------------------------------- leitura

def load_mesh(path: str | Path) -> Mesh:
    path = Path(path)
    data = path.read_bytes()
    return load_mesh_bytes(data, path.name)


def load_mesh_bytes(data: bytes, name: str) -> Mesh:
    ext = Path(name).suffix.lower()
    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            members = [m for m in z.namelist() if Path(m).suffix.lower() in MESH_EXTS]
            if not members:
                raise ValueError(f"{name}: zip sem malha suportada")
            members.sort(key=lambda m: z.getinfo(m).file_size, reverse=True)
            meshes = [load_mesh_bytes(z.read(m), m) for m in members]
            return concat_meshes(meshes)
    if ext == ".stl":
        return _read_stl(data)
    if ext == ".ply":
        return _read_ply(data)
    if ext == ".obj":
        return _read_obj(data)
    if ext == ".glb":
        return _read_glb(data)
    raise ValueError(f"Formato não suportado: {name}")


def concat_meshes(meshes: list[Mesh]) -> Mesh:
    vs, fs, off = [], [], 0
    for m in meshes:
        vs.append(m.vertices)
        fs.append(m.faces + off)
        off += len(m.vertices)
    return Mesh(np.concatenate(vs), np.concatenate(fs))


def _soup_to_mesh(tri: np.ndarray) -> Mesh:
    """Triângulos soltos (F,3,3) -> malha indexada (sem solda; ver weld)."""
    f = len(tri)
    return Mesh(tri.reshape(-1, 3).astype(np.float64), np.arange(3 * f, dtype=np.int64).reshape(f, 3))


def _read_stl(data: bytes) -> Mesh:
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            rec = np.frombuffer(data, dtype=dt, count=n, offset=84)
            return _soup_to_mesh(rec["v"])
    text = data.decode("latin-1")
    nums = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex"):
            nums.append([float(x) for x in s.split()[1:4]])
    if not nums:
        raise ValueError("STL vazio ou inválido")
    return _soup_to_mesh(np.asarray(nums).reshape(-1, 3, 3))


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def _read_ply(data: bytes) -> Mesh:
    end = data.find(b"end_header")
    if end < 0:
        raise ValueError("PLY sem end_header")
    nl = data.find(b"\n", end)
    header = data[:end].decode("latin-1").splitlines()
    body = data[nl + 1:]
    fmt = "ascii"
    elements: list[dict] = []
    for line in header:
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elements.append({"name": p[1], "count": int(p[2]), "props": []})
        elif p[0] == "property":
            if p[1] == "list":
                elements[-1]["props"].append(("list", p[4], p[2], p[3]))
            else:
                elements[-1]["props"].append(("scalar", p[2], p[1]))
    verts = faces = None
    if fmt == "ascii":
        tokens = body.decode("latin-1").split()
        pos = 0
        for el in elements:
            if el["name"] == "vertex":
                names = [pr[1] for pr in el["props"]]
                k = len(names)  # vértices assumidos sem listas
                arr = np.asarray(tokens[pos:pos + k * el["count"]], dtype=np.float64).reshape(-1, k)
                pos += k * el["count"]
                verts = arr[:, [names.index("x"), names.index("y"), names.index("z")]]
            elif el["name"] == "face":
                fl = []
                for _ in range(el["count"]):
                    c = int(tokens[pos])
                    idx = [int(t) for t in tokens[pos + 1: pos + 1 + c]]
                    pos += 1 + c
                    fl.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, c - 1))
                faces = np.asarray(fl, dtype=np.int64).reshape(-1, 3)
            else:
                pos += sum(1 for _ in el["props"]) * el["count"]
    else:
        endian = "<" if "little" in fmt else ">"
        off = 0
        for el in elements:
            if all(pr[0] == "scalar" for pr in el["props"]):
                dt = np.dtype([(pr[1], endian + _PLY_TYPES[pr[2]]) for pr in el["props"]])
                arr = np.frombuffer(body, dtype=dt, count=el["count"], offset=off)
                off += dt.itemsize * el["count"]
                if el["name"] == "vertex":
                    verts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
            elif el["name"] == "face" and len(el["props"]) == 1:
                _, _, ct, it = el["props"][0]
                cdt = np.dtype(endian + _PLY_TYPES[ct])
                idt = np.dtype(endian + _PLY_TYPES[it])
                # caminho rápido: todas as faces são triângulos
                dt = np.dtype([("c", cdt), ("i", idt, 3)])
                arr = np.frombuffer(body, dtype=dt, count=el["count"], offset=off)
                if np.all(arr["c"] == 3):
                    faces = arr["i"].astype(np.int64)
                    off += dt.itemsize * el["count"]
                else:
                    fl = []
                    for _ in range(el["count"]):
                        c = int(np.frombuffer(body, cdt, 1, off)[0])
                        off += cdt.itemsize
                        idx = np.frombuffer(body, idt, c, off).astype(np.int64)
                        off += idt.itemsize * c
                        fl.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, c - 1))
                    faces = np.asarray(fl, dtype=np.int64).reshape(-1, 3)
            else:
                raise ValueError("PLY binário com listas fora de 'face' não suportado")
    if verts is None:
        raise ValueError("PLY sem vértices")
    if faces is None:
        faces = np.zeros((0, 3), dtype=np.int64)
    return Mesh(verts, faces)


def _read_obj(data: bytes) -> Mesh:
    vs, fs = [], []
    for line in data.decode("latin-1").splitlines():
        if line.startswith("v "):
            vs.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = []
            for tok in line.split()[1:]:
                i = int(tok.split("/")[0])
                idx.append(i - 1 if i > 0 else len(vs) + i)
            fs.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))
    return Mesh(np.asarray(vs, dtype=np.float64).reshape(-1, 3), np.asarray(fs, dtype=np.int64).reshape(-1, 3))


_GLTF_CT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GLTF_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _read_glb(data: bytes) -> Mesh:
    magic, _version, _length = struct.unpack("<4sII", data[:12])
    if magic != b"glTF":
        raise ValueError("GLB inválido")
    off, gj, binchunk = 12, None, b""
    while off < len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        chunk = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            gj = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            binchunk = chunk
        off += 8 + clen
    if gj is None:
        raise ValueError("GLB sem JSON")
    if "KHR_draco_mesh_compression" in gj.get("extensionsUsed", []):
        raise ValueError("GLB com compressão Draco não suportado; exporte como STL/PLY/OBJ")

    def accessor(i):
        acc = gj["accessors"][i]
        bv = gj["bufferViews"][acc["bufferView"]]
        dt = np.dtype(_GLTF_CT[acc["componentType"]])
        nc = _GLTF_NC[acc["type"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        cnt = acc["count"]
        if stride and stride != dt.itemsize * nc:
            raw = np.frombuffer(binchunk, np.uint8, stride * (cnt - 1) + dt.itemsize * nc, start)
            rows = np.lib.stride_tricks.as_strided(raw, (cnt, dt.itemsize * nc), (stride, 1))
            return np.ascontiguousarray(rows).view(dt).reshape(cnt, nc)
        return np.frombuffer(binchunk, dt, cnt * nc, start).reshape(cnt, nc)

    def local_matrix(node):
        if "matrix" in node:
            return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        m = np.eye(4)
        s = np.asarray(node.get("scale", [1, 1, 1]))
        r = _quat_to_mat(node.get("rotation", [0, 0, 0, 1]))
        m[:3, :3] = r * s
        m[:3, 3] = node.get("translation", [0, 0, 0])
        return m

    meshes: list[Mesh] = []

    def visit(ni, parent):
        node = gj["nodes"][ni]
        world = parent @ local_matrix(node)
        if "mesh" in node:
            for prim in gj["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                    continue
                v = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
                v = (np.c_[v, np.ones(len(v))] @ world.T)[:, :3]
                f = accessor(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim \
                    else np.arange(len(v)).reshape(-1, 3)
                meshes.append(Mesh(v, f))
        for c in node.get("children", []):
            visit(c, world)

    scene = gj.get("scenes", [{"nodes": list(range(len(gj.get("nodes", []))))}])[gj.get("scene", 0)]
    for ni in scene["nodes"]:
        visit(ni, np.eye(4))
    if not meshes:
        raise ValueError("GLB sem triângulos")
    m = concat_meshes(meshes)
    # glTF é Y-up -> converte para Z-up: (x, y, z) -> (x, -z, y)
    v = m.vertices
    m.vertices = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    return m


# --------------------------------------------------------------------------- limpeza

def weld(mesh: Mesh, rel_tol: float = 1e-7) -> Mesh:
    """Solda vértices coincidentes (STL não é indexado) e remove faces degeneradas/duplicadas."""
    diag = max(mesh.bbox_diag(), 1e-12)
    q = np.round(mesh.vertices / (diag * rel_tol)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return _clean(Mesh(mesh.vertices[first], inv[mesh.faces]))


def _clean(mesh: Mesh) -> Mesh:
    f = mesh.faces
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[ok]
    if len(f):
        _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
        f = f[np.sort(keep)]
    used = np.zeros(len(mesh.vertices), bool)
    used[f.ravel()] = True
    remap = -np.ones(len(mesh.vertices), np.int64)
    remap[used] = np.arange(used.sum())
    return Mesh(mesh.vertices[used], remap[f])


def decimate_vertex_clustering(mesh: Mesh, max_faces: int) -> Mesh:
    """Decimação por agrupamento de vértices em grade de voxels (Rossignac & Borrel, 1993).

    O tamanho da célula aumenta geometricamente até a malha ter <= ``max_faces`` faces.
    Cada célula vira um único vértice (média dos vértices originais).
    """
    if mesh.n_faces <= max_faces:
        return mesh
    area = mesh.face_areas().sum()
    cell = np.sqrt(area / max_faces) * 0.7
    out = mesh
    for _ in range(25):
        q = np.floor((mesh.vertices - mesh.vertices.min(0)) / cell).astype(np.int64)
        _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        newv = np.zeros((len(counts), 3))
        np.add.at(newv, inv, mesh.vertices)
        newv /= counts[:, None]
        out = _clean(Mesh(newv, inv[mesh.faces]))
        if out.n_faces <= max_faces:
            break
        cell *= 1.2
    return out


def remove_small_components(mesh: Mesh, min_faces: int) -> Mesh:
    from .toptri import TopTri  # import tardio para evitar ciclo
    if mesh.n_faces == 0:
        return mesh
    tt = TopTri(mesh.vertices, mesh.faces)
    lab = tt.connected_components()
    sizes = np.bincount(lab)
    keep = sizes[lab] >= min_faces
    if keep.all():
        return mesh
    return _clean(Mesh(mesh.vertices, mesh.faces[keep]))


# --------------------------------------------------------------------------- escrita

def save_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None,
             normals: np.ndarray | None = None, faces: np.ndarray | None = None) -> None:
    """Grava nuvem de pontos (ou malha, se ``faces``) em PLY binário little-endian."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(points)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.zeros(n, dtype=np.dtype(fields))
    arr["x"], arr["y"], arr["z"] = points[:, 0], points[:, 1], points[:, 2]
    if normals is not None:
        arr["nx"], arr["ny"], arr["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    if colors is not None:
        c = np.asarray(colors)
        if c.dtype.kind == "f":
            c = np.clip(c * 255, 0, 255)
        c = c.astype(np.uint8)
        arr["red"], arr["green"], arr["blue"] = c[:, 0], c[:, 1], c[:, 2]
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    head += [f"property {'float' if t == '<f4' else 'uchar'} {nm}" for nm, t in fields]
    if faces is not None:
        head += [f"element face {len(faces)}", "property list uchar int vertex_indices"]
    head.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        fh.write(arr.tobytes())
        if faces is not None:
            fd = np.zeros(len(faces), dtype=np.dtype([("c", "u1"), ("i", "<i4", 3)]))
            fd["c"] = 3
            fd["i"] = faces
            fh.write(fd.tobytes())
