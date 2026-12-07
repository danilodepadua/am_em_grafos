"""Interface de linha de comando. Uso: ``python run.py <comando> [opções]``.

Comandos:
  download         baixa os modelos STL do catálogo (planetcaver/arkko)
  refresh-catalog  re-lê planetcaver.net e acrescenta cavernas novas ao catálogo
  sketchfab        baixa a coleção de cavernas do Sketchfab (requer SKETCHFAB_API_TOKEN)
  climate          atualiza clima/altitude/Köppen do catálogo via Open-Meteo (ERA5 1991–2020)
  build            constrói os grafos (sintéticos e reais)
  train            treina o modelo (--no-env para a ablação sem ambiente)
  evaluate         avalia nas cavernas de teste e gera mapas/nuvens
  reconstruct      reconstrói uma caverna a partir de uma malha parcial ou de uma máscara simulada
  compare-fracs    compara a reconstrução para várias frações observadas (ex.: 50% x 80%)
  inspect          estatísticas TopTri e figura do grafo de uma malha
  pipeline         download -> build -> train (com e sem ambiente) -> evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .config import load_config, resolve


def _cmd_download(cfg, a):
    from .download import download_catalog
    print("Baixando modelos do catálogo...")
    download_catalog(resolve(cfg, "catalog"), resolve(cfg, "raw_dir"), a.max_mb or cfg["download"]["max_mb"],
                     cfg["download"]["timeout_s"], a.ids)


def _cmd_refresh(cfg, a):
    from .download import refresh_catalog_from_planetcaver
    print(f"{refresh_catalog_from_planetcaver(resolve(cfg, 'catalog'))} cavernas adicionadas")


def _cmd_sketchfab(cfg, a):
    from .download import download_sketchfab_collection
    for cid, st in download_sketchfab_collection(resolve(cfg, "raw_dir"), resolve(cfg, "catalog"), token=a.token):
        print(f"  {cid:<40} {st}")


def _cmd_climate(cfg, a):
    """Normais 1991–2020 (ERA5/Open-Meteo). Cada consulta de 30 anos "pesa" ~150 chamadas no
    limite gratuito (600/min, 5000/h), por isso há cache em disco, pausa e novas tentativas."""
    import time
    from .environment import fetch_climate, read_catalog, write_catalog
    path = resolve(cfg, "catalog")
    cache_path = path.parent / "climate_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    rows = read_catalog(path)
    for r in rows:
        if a.ids and r["id"] not in a.ids:
            continue
        if not r.get("lat") or (r.get("env_source") == "open-meteo" and not a.force):
            continue
        key = f"{float(r['lat']):.2f},{float(r['lon']):.2f}"
        for attempt in range(6):
            try:
                if key not in cache:
                    cache[key] = fetch_climate(*map(float, key.split(",")))
                    cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
                    time.sleep(a.pause)
                break
            except Exception as e:  # noqa: BLE001
                if "429" in str(e) and attempt < 5:
                    print(f"  limite da API atingido; aguardando {a.backoff:.0f}s...")
                    time.sleep(a.backoff)
                    continue
                print(f"  {r['id']:<32} ERRO: {e}")
                break
        if key not in cache:
            continue
        c = cache[key]
        r.update(mean_temp_c=c["mean_temp_c"], annual_precip_mm=c["annual_precip_mm"], koppen=c["koppen"],
                 env_source="open-meteo")
        if c.get("elevation_m") is not None and not a.keep_elevation:
            r["elevation_m"] = c["elevation_m"]
        print(f"  {r['id']:<32} T={c['mean_temp_c']:6.2f} °C  P={c['annual_precip_mm']:7.1f} mm  Köppen {c['koppen']}")
        write_catalog(path, rows)
    write_catalog(path, rows)


def _cmd_build(cfg, a):
    from .train import build_dataset
    build_dataset(cfg, a.only, a.overwrite)


def _cmd_train(cfg, a):
    from .train import train
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    train(cfg, use_env=not a.no_env)


def _cmd_evaluate(cfg, a):
    from .evaluate import evaluate
    evaluate(cfg, tuple(a.splits), not a.no_maps, a.observed_frac)


def _cmd_compare(cfg, a):
    from .evaluate import compare_fractions
    cc = cfg.setdefault("compare", {})
    if a.fracs:
        cc["fracs"] = a.fracs
    if a.splits:
        cc["splits"] = a.splits
    if a.masks_per_cave:
        cc["masks_per_cave"] = a.masks_per_cave
    if a.no_maps:
        cc["maps"] = False
    cc.setdefault("fracs", [0.5, 0.8])
    cc.setdefault("masks_per_cave", cfg["evaluate"]["masks_per_cave"])
    if not cc.get("models"):
        cc["models"] = {"modelo+ambiente": str(resolve(cfg, "outputs_dir") / "checkpoints" / "model.pt")}
    compare_fractions(cfg)


def _env_from_args(cfg, a) -> tuple[np.ndarray, dict]:
    from .environment import encode_env, fetch_climate, read_catalog
    row: dict = {}
    if a.catalog_id:
        rows = {r["id"]: r for r in read_catalog(resolve(cfg, "catalog"))}
        row = dict(rows[a.catalog_id])
    for k in ("lat", "lon", "elevation_m", "mean_temp_c", "annual_precip_mm", "koppen", "lithology", "genesis"):
        v = getattr(a, k, None)
        if v is not None:
            row[k] = v
    if a.fetch_climate and row.get("lat") is not None:
        row.update(fetch_climate(float(row["lat"]), float(row["lon"])))
    return encode_env(row), row


def _cmd_reconstruct(cfg, a):
    import torch  # noqa: F401
    from .dataset import sample_observed_mask
    from .evaluate import reconstruct_masked, score_reconstruction
    from .graph_builder import CaveGraph, build_cave_graph
    from .io_mesh import load_mesh, save_ply
    from .reconstruct import grow, model_proposer, state_from_graph, state_point_cloud, to_world
    from .train import load_model
    from .visualize import cave_map

    out_dir = resolve(cfg, "outputs_dir") / "reconstructions"
    ck = Path(a.checkpoint) if a.checkpoint else resolve(cfg, "outputs_dir") / "checkpoints" / "model.pt"
    model = load_model(ck)
    prop = model_proposer(model, model.use_env)
    rc = cfg["reconstruct"]
    rng = np.random.default_rng(cfg["seed"])
    env, row = _env_from_args(cfg, a)

    if a.mesh:  # malha parcial real -> completa
        mesh = load_mesh(a.mesh)
        gcfg = dict(cfg["graph"])
        # o grafo parcial deve ter a mesma densidade de nós do treino: assume-se que a parte
        # fornecida corresponde a ~assumed_frac da caverna inteira.
        gcfg["target_nodes"] = max(16, int(cfg["graph"]["target_nodes"] * a.assumed_frac))
        G = build_cave_graph(mesh, Path(a.mesh).stem, env, gcfg, rng)
        mask = np.ones(G.n, bool)
        st, obs = state_from_graph(G, mask)
        st = grow(st, prop, rc)
        pts, org = state_point_cloud(st, G.points, G.point_label, obs, rc["points_per_new_node"], rng)
        name = Path(a.mesh).stem
        gt = np.zeros((0, 3))
        sub = f"{int((st.origin == 1).sum())} nós previstos a partir de {G.n} observados"
    else:  # caverna do dataset com máscara simulada
        if not a.graph:
            raise SystemExit("Informe --mesh <malha parcial> ou --graph <arquivo .npz>")
        G = CaveGraph.load(a.graph)
        if a.catalog_id is None and not any(getattr(a, k, None) is not None for k in ("lat", "genesis")):
            env = G.env
        G.env = env
        mask = sample_observed_mask(G, a.observed_frac, rng, a.strategy)
        st, obs, pts, org = reconstruct_masked(G, mask, prop, rc, rng)
        sc = score_reconstruction(G, mask, st, pts, org, None, cfg["evaluate"]["match_radius"])
        print(json.dumps(sc, indent=1))
        name = G.name
        gt = G.points[~mask[G.point_label]]
        sub = f"F1 nós {sc['node_f1']:.2f} | Chamfer {sc['chamfer_s']:.2f}·s | nós previstos {sc['n_pred']} / ocultos {sc['n_hidden']}"
    e, _ = st.edge_arrays()
    pe = e[(st.origin[e[:, 0]] == 1) | (st.origin[e[:, 1]] == 1)] if len(e) else e
    cave_map(out_dir / f"{name}_map.png", f"{name} — reconstrução", pts[org == 0], gt, pts[org == 1],
             pred_nodes=to_world(st), pred_edges=pe, subtitle=sub)
    cols = np.where(org[:, None] == 0, [[150, 150, 150]], [[228, 87, 46]]).astype(np.uint8)
    save_ply(out_dir / f"{name}_reconstruida.ply", pts, cols)
    nodes = to_world(st)
    np.savez(out_dir / f"{name}_grafo.npz", pos=nodes, normal=st.normal, eig=st.eig * st.meta["spacing"],
             origin=st.origin, score=st.score, edges=e)
    print(f"Saídas em {out_dir}: {name}_map.png, {name}_reconstruida.ply, {name}_grafo.npz")


def _cmd_inspect(cfg, a):
    from .environment import encode_env
    from .graph_builder import build_cave_graph, prepare_mesh
    from .io_mesh import load_mesh
    from .toptri import TopTri
    from .visualize import graph_figure
    mesh = prepare_mesh(load_mesh(a.mesh), cfg["graph"])
    print(json.dumps(TopTri(mesh.vertices, mesh.faces).stats(), indent=1))
    G = build_cave_graph(mesh, Path(a.mesh).stem, encode_env(None), cfg["graph"], np.random.default_rng(0))
    out = resolve(cfg, "outputs_dir") / "inspect" / f"{Path(a.mesh).stem}_grafo.png"
    graph_figure(out, Path(a.mesh).stem, G)
    print(f"{G.n} nós, {len(G.edges)} arestas; figura em {out}")


def _cmd_pipeline(cfg, a):
    from .evaluate import evaluate
    from .train import build_dataset, train
    from .download import download_catalog
    if not a.skip_download:
        download_catalog(resolve(cfg, "catalog"), resolve(cfg, "raw_dir"), cfg["download"]["max_mb"],
                         cfg["download"]["timeout_s"])
    build_dataset(cfg)
    train(cfg, use_env=True)
    if not a.skip_ablation:
        train(cfg, use_env=False)
    evaluate(cfg, ("test",))
    evaluate(cfg, ("val",), make_maps=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="run.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="arquivo YAML (padrão: configs/default.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download")
    s.add_argument("--max-mb", type=float)
    s.add_argument("--ids", nargs="*")
    s.set_defaults(f=_cmd_download)
    sub.add_parser("refresh-catalog").set_defaults(f=_cmd_refresh)
    s = sub.add_parser("sketchfab")
    s.add_argument("--token")
    s.set_defaults(f=_cmd_sketchfab)
    s = sub.add_parser("climate")
    s.add_argument("--ids", nargs="*")
    s.add_argument("--force", action="store_true")
    s.add_argument("--keep-elevation", action="store_true",
                   help="mantém a altitude do catálogo (a do ERA5 é a da célula da grade ~25 km)")
    s.add_argument("--pause", type=float, default=20.0, help="segundos entre consultas")
    s.add_argument("--backoff", type=float, default=70.0, help="espera após erro 429")
    s.set_defaults(f=_cmd_climate)
    s = sub.add_parser("build")
    s.add_argument("--only", choices=["all", "synthetic", "real"], default="all")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(f=_cmd_build)
    s = sub.add_parser("train")
    s.add_argument("--no-env", action="store_true")
    s.add_argument("--epochs", type=int)
    s.set_defaults(f=_cmd_train)
    s = sub.add_parser("evaluate")
    s.add_argument("--splits", nargs="+", default=["test"])
    s.add_argument("--observed-frac", type=float,
                   help="fração observada (padrão: evaluate.observed_frac da config; 0.8 = reconstruir 20%%)")
    s.add_argument("--no-maps", action="store_true")
    s.set_defaults(f=_cmd_evaluate)
    s = sub.add_parser("compare-fracs")
    s.add_argument("--fracs", type=float, nargs="+", help="frações observadas, ex.: 0.5 0.6 0.7 0.8")
    s.add_argument("--splits", nargs="+")
    s.add_argument("--masks-per-cave", type=int)
    s.add_argument("--no-maps", action="store_true")
    s.set_defaults(f=_cmd_compare)
    s = sub.add_parser("reconstruct")
    s.add_argument("--mesh", help="malha parcial (STL/PLY/OBJ/GLB) a completar")
    s.add_argument("--graph", help="grafo .npz do dataset (simula observação parcial)")
    s.add_argument("--observed-frac", type=float, default=0.5)
    s.add_argument("--strategy", choices=["bfs", "eden", "cut"], default="bfs")
    s.add_argument("--assumed-frac", type=float, default=0.5,
                   help="fração estimada da caverna que a malha parcial representa")
    s.add_argument("--checkpoint")
    s.add_argument("--catalog-id")
    s.add_argument("--lat", type=float)
    s.add_argument("--lon", type=float)
    s.add_argument("--elevation-m", dest="elevation_m", type=float)
    s.add_argument("--mean-temp-c", dest="mean_temp_c", type=float)
    s.add_argument("--annual-precip-mm", dest="annual_precip_mm", type=float)
    s.add_argument("--koppen")
    s.add_argument("--lithology")
    s.add_argument("--genesis")
    s.add_argument("--fetch-climate", action="store_true")
    s.set_defaults(f=_cmd_reconstruct)
    s = sub.add_parser("inspect")
    s.add_argument("mesh")
    s.set_defaults(f=_cmd_inspect)
    s = sub.add_parser("pipeline")
    s.add_argument("--skip-download", action="store_true")
    s.add_argument("--skip-ablation", action="store_true")
    s.set_defaults(f=_cmd_pipeline)

    a = p.parse_args(argv)
    cfg = load_config(a.config)
    a.f(cfg, a)


if __name__ == "__main__":
    sys.exit(main())
