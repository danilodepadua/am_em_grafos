"""Avaliação quantitativa da reconstrução e geração dos mapas.

Por caverna de teste e máscara (fração observada fixa, bfs/eden/cut):

* AUC / F1 de fronteira;
* precisão / revocação / F1 de nós: nós previstos a menos de
  ``match_radius·s`` de um nó oculto real, e vice-versa;
* Chamfer (em s) e F-score de pontos entre a nuvem prevista e a oculta;
* erro relativo de contagem: |N_prev − N_oculto| / N_oculto.

Métodos: modelo com ambiente, modelo sem ambiente (ablação, se treinado) e
linha de base geométrica.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .config import resolve
from .dataset import sample_observed_mask
from .graph_builder import CaveGraph
from .io_mesh import save_ply
from .pointcloud import chamfer, f1_binary, roc_auc
from .reconstruct import baseline_proposer, grow, model_proposer, state_from_graph, state_point_cloud, to_world
from .train import load_graphs, load_model
from .visualize import cave_map, graph_figure, training_curves


def reconstruct_masked(G: CaveGraph, mask: np.ndarray, propose, rcfg: dict, rng, use_budget=True):
    st, obs = state_from_graph(G, mask)
    st = grow(st, propose, rcfg, use_budget=use_budget)
    pts, org = state_point_cloud(st, G.points, G.point_label, obs, rcfg["points_per_new_node"], rng)
    return st, obs, pts, org


def score_reconstruction(G: CaveGraph, mask: np.ndarray, st, pts, org, frontier_prob, r: float) -> dict:
    s = G.spacing
    hidden = np.nonzero(~mask)[0]
    gt_nodes = G.pos[hidden]
    pred_nodes = to_world(st)[st.origin == 1]
    out = {"n_hidden": int(len(hidden)), "n_pred": int(len(pred_nodes)),
           "count_rel_err": float(abs(len(pred_nodes) - len(hidden)) / max(len(hidden), 1))}
    if len(pred_nodes) and len(gt_nodes):
        dp, _ = cKDTree(gt_nodes).query(pred_nodes)
        dg, _ = cKDTree(pred_nodes).query(gt_nodes)
        prec, rec = float((dp <= r * s).mean()), float((dg <= r * s).mean())
    else:
        prec = rec = 0.0
    out.update(node_precision=prec, node_recall=rec, node_f1=0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    gt_pts = G.points[np.isin(G.point_label, hidden)] / s
    pr_pts = pts[org == 1] / s
    ch = chamfer(pr_pts, gt_pts, threshold=r)
    out.update(chamfer_s=ch["chamfer"], point_fscore=ch["fscore"])
    if frontier_prob is not None:
        hid = set(hidden.tolist())
        obs = np.nonzero(mask)[0]
        adj = G.adjacency_lists()
        y = np.array([any(j in hid for j in adj[i]) for i in obs], dtype=int)
        p = frontier_prob[: len(obs)]
        out["frontier_auc"] = roc_auc(y, p)
        out["frontier_f1"] = f1_binary(y, p > 0.5)
    return out


def default_methods(ck_dir: Path) -> dict:
    """Métodos avaliados: modelos treinados em ``ck_dir`` (se existirem) e a linha de base."""
    methods = {}
    if (ck_dir / "model.pt").exists():
        methods["modelo+ambiente"] = (model_proposer(load_model(ck_dir / "model.pt"), True), True)
    if (ck_dir / "model_noenv.pt").exists():
        methods["modelo sem ambiente"] = (model_proposer(load_model(ck_dir / "model_noenv.pt"), False), True)
    methods["base geométrica"] = (baseline_proposer(), False)
    return methods


def run_evaluation(cfg: dict, graphs: list[CaveGraph], methods: dict, observed_frac: float,
                   masks_per_cave: int, map_dir: Path | None = None, map_caves: int = 0) -> list[dict]:
    """Avalia ``methods`` em ``graphs`` com a fração observada dada.

    As máscaras dependem só da semente, da caverna e do índice da máscara, então
    métodos e frações diferentes são comparados nas mesmas condições.
    """
    rc, r = cfg["reconstruct"], cfg["evaluate"]["match_radius"]
    rows = []
    rng0 = np.random.default_rng(cfg["seed"] + 7)
    maps_done = 0
    for G in graphs:
        adj = G.adjacency_lists()
        for m in range(masks_per_cave):
            strat = ["bfs", "eden", "cut"][m % 3]
            mask = sample_observed_mask(G, observed_frac, np.random.default_rng(cfg["seed"] + 1000 * m), strat, adj)
            per_method = {}
            for name, (prop, use_budget) in methods.items():
                rng = np.random.default_rng(int(rng0.integers(1 << 30)))
                st, obs, pts, org = reconstruct_masked(G, mask, prop, rc, rng, use_budget)
                st0, _ = state_from_graph(G, mask)
                _, _, fp = prop(st0, rc)
                sc = score_reconstruction(G, mask, st, pts, org, fp, r)
                sc.update(cave=G.name, source=G.meta.get("source"), split=G.meta.get("split"), mask=strat,
                          method=name, observed_frac=observed_frac, observed_real=float(mask.mean()))
                rows.append(sc)
                per_method[name] = (st, pts, org, sc)
            if map_dir is not None and m == 0 and maps_done < map_caves and G.meta.get("source") != "synthetic":
                _save_maps(map_dir, G, mask, per_method, observed_frac)
                maps_done += 1
    return rows


def evaluate(cfg: dict, splits=("test",), make_maps: bool = True, observed_frac: float | None = None) -> dict:
    ec = cfg["evaluate"]
    frac = float(ec["observed_frac"] if observed_frac is None else observed_frac)
    out_dir = resolve(cfg, "outputs_dir")
    ck_dir = out_dir / "checkpoints"
    methods = default_methods(ck_dir)
    data = load_graphs(cfg)
    graphs = [G for sp in splits for G in data.get(sp, [])]
    if not graphs:
        raise RuntimeError("Nenhum grafo nos splits " + ",".join(splits))
    rows = run_evaluation(cfg, graphs, methods, frac, ec["masks_per_cave"], out_dir if make_maps else None,
                          ec["map_caves"])
    summary = _summarize(rows)
    rep = out_dir / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    # 50% mantém o nome original dos relatórios; outras frações ganham sufixo (_obs80 = 80% observado)
    suffix = "" if abs(frac - 0.5) < 1e-9 else f"_obs{round(frac * 100)}"
    stem = f"eval_{'_'.join(splits)}{suffix}"
    (rep / f"{stem}.json").write_text(json.dumps({"observed_frac": frac, "rows": rows, "summary": summary}, indent=1))
    md = _markdown(summary, rows, splits, frac)
    (rep / f"{stem}.md").write_text(md, encoding="utf-8")
    training_curves([ck_dir / "model_history.json", ck_dir / "model_noenv_history.json"], rep / "training_curves.png")
    print(md)
    return summary


def compare_fractions(cfg: dict) -> list[dict]:
    """Compara a qualidade da reconstrução para várias frações observadas.

    Cada modelo de ``cfg['compare']['models']`` (rótulo -> checkpoint) e a linha de
    base geométrica são avaliados nas mesmas cavernas e máscaras para cada fração
    de ``cfg['compare']['fracs']``. Gera ``reports/comparacao_fracoes_<splits>.{md,json,png}``.
    """
    from .config import ROOT
    cc = cfg["compare"]
    fracs = [float(f) for f in cc["fracs"]]
    splits = tuple(cc.get("splits", ["test"]))
    methods = {}
    for label, path in cc["models"].items():
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        if not p.exists():
            print(f"  aviso: checkpoint ausente para '{label}': {p} (ignorado)")
            continue
        m = load_model(p)
        methods[label] = (model_proposer(m, m.use_env), True)
    methods["base geométrica"] = (baseline_proposer(), False)
    data = load_graphs(cfg)
    graphs = [G for sp in splits for G in data.get(sp, [])]
    if not graphs:
        raise RuntimeError("Nenhum grafo nos splits " + ",".join(splits))
    out_dir = resolve(cfg, "outputs_dir")
    rows = []
    for f in fracs:
        print(f"  {f:.0%} observado / {1 - f:.0%} a reconstruir: {len(graphs)} cavernas x {cc['masks_per_cave']} máscaras")
        rows += run_evaluation(cfg, graphs, methods, f, int(cc["masks_per_cave"]),
                               out_dir if cc.get("maps", True) else None, cfg["evaluate"]["map_caves"])
    table = _fraction_table(rows, fracs, list(methods))
    rep = out_dir / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    stem = f"comparacao_fracoes_{'_'.join(splits)}"
    (rep / f"{stem}.json").write_text(json.dumps({"splits": splits, "table": table, "rows": rows}, indent=1))
    md = _fraction_markdown(table, rows, fracs, list(methods), splits, len(graphs), int(cc["masks_per_cave"]))
    (rep / f"{stem}.md").write_text(md, encoding="utf-8")
    _fraction_plot(rep / f"{stem}.png", table, fracs, list(methods))
    print(md)
    return table


_FRAC_KEYS = ["node_f1", "node_precision", "node_recall", "chamfer_s", "point_fscore", "count_rel_err", "frontier_auc"]


def _fraction_table(rows, fracs, methods) -> list[dict]:
    table = []
    for f in fracs:
        for meth in methods:
            rs = [r for r in rows if r["observed_frac"] == f and r["method"] == meth]
            if not rs:
                continue
            rec = {"observed_frac": f, "method": meth, "n": len(rs),
                   "n_hidden": float(np.mean([r["n_hidden"] for r in rs]))}
            for k in _FRAC_KEYS:
                v = np.array([r.get(k, np.nan) for r in rs], float)
                ok = np.isfinite(v)
                rec[k] = float(np.mean(v[ok])) if ok.any() else float("nan")
                # erro-padrão entre pares (caverna, máscara)
                rec[k + "_se"] = float(np.std(v[ok], ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else 0.0
            table.append(rec)
    return table


def _fraction_markdown(table, rows, fracs, methods, splits, n_caves, n_masks) -> str:
    lines = ["# Reconstrução parcial: qualidade x fração a reconstruir", "",
             f"Splits: {', '.join(splits)} ({n_caves} cavernas x {n_masks} máscaras bfs/eden/cut). "
             "Mesmas cavernas e máscaras para todos os métodos; média ± erro-padrão.", "",
             "| observado | a reconstruir | método | nós ocultos | F1 nós ↑ | precisão ↑ | revocação ↑ | Chamfer (s) ↓ | "
             "F-score pts ↑ | erro contagem ↓ | AUC fronteira ↑ |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        f = t["observed_frac"]
        lines.append(f"| {f:.0%} | {1 - f:.0%} | {t['method']} | {t['n_hidden']:.0f} | "
                     f"{t['node_f1']:.3f} ± {t['node_f1_se']:.3f} | {t['node_precision']:.3f} | {t['node_recall']:.3f} | "
                     f"{t['chamfer_s']:.3f} ± {t['chamfer_s_se']:.3f} | {t['point_fscore']:.3f} ± {t['point_fscore_se']:.3f} | "
                     f"{t['count_rel_err']:.3f} | {t['frontier_auc']:.3f} |")
    ends = (fracs[0], fracs[-1])
    lines += ["", "## Por caverna: F1 de nós (média das máscaras)", "",
              "| caverna | " + " | ".join(f"{m} @ {f:.0%} obs." for f in ends for m in methods) + " |",
              "|---|" + "---|" * (len(ends) * len(methods))]
    for c in dict.fromkeys(r["cave"] for r in rows):
        vals = []
        for f in ends:
            for m in methods:
                rs = [r["node_f1"] for r in rows if r["cave"] == c and r["method"] == m and r["observed_frac"] == f]
                vals.append(f"{np.mean(rs):.3f}" if rs else "—")
        lines.append(f"| {c} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _fraction_plot(path: Path, table, fracs, methods) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [("node_f1", "F1 de nós ↑"), ("point_fscore", "F-score de pontos ↑"), ("chamfer_s", "Chamfer (s) ↓"),
               ("count_rel_err", "erro de contagem ↓")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6))
    x = [100 * (1 - f) for f in fracs]
    for ax, (k, title) in zip(axes, metrics):
        for meth in methods:
            ts = [next((t for t in table if t["observed_frac"] == f and t["method"] == meth), None) for f in fracs]
            y = [t[k] if t else np.nan for t in ts]
            e = [t[k + "_se"] if t else np.nan for t in ts]
            ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=meth)
        ax.set_title(title)
        ax.set_xlabel("% da caverna a reconstruir")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _save_maps(out_dir: Path, G: CaveGraph, mask, per_method, observed_frac: float = 0.5) -> None:
    pct = round(observed_frac * 100)
    suffix = "" if pct == 50 else f"_obs{pct}"
    hidden = np.nonzero(~mask)[0]
    gt = G.points[np.isin(G.point_label, hidden)]
    name = G.meta.get("display_name", G.name)
    graph_figure(out_dir / "maps" / f"{G.name}{suffix}_grafo.png", f"{name} — grafo TopTri/patches", G)
    for meth, (st, pts, org, sc) in per_method.items():
        tag = {"modelo+ambiente": "modelo_ambiente", "modelo sem ambiente": "modelo_sem_ambiente",
               "base geométrica": "base_geometrica"}.get(meth) or _slug(meth)
        sub = (f"{meth} | F1 nós {sc['node_f1']:.2f} | Chamfer {sc['chamfer_s']:.2f}·s | "
               f"F-score pts {sc['point_fscore']:.2f} | nós previstos {sc['n_pred']} / ocultos {sc['n_hidden']}")
        e, _ = st.edge_arrays()
        wp = to_world(st)
        pe = e[(st.origin[e[:, 0]] == 1) | (st.origin[e[:, 1]] == 1)] if len(e) else e
        cave_map(out_dir / "maps" / f"{G.name}{suffix}_{tag}.png",
                 f"{name} — reconstrução de {100 - pct}% a partir de {pct}% observado",
                 pts[org == 0], gt, pts[org == 1], pred_nodes=wp, pred_edges=pe, subtitle=sub)
        cols = np.where(org[:, None] == 0, [[150, 150, 150]], [[228, 87, 46]]).astype(np.uint8)
        save_ply(out_dir / "clouds" / f"{G.name}{suffix}_{tag}.ply", pts, cols)
    save_ply(out_dir / "clouds" / f"{G.name}{suffix}_ground_truth.ply", G.points,
             np.where(mask[G.point_label][:, None], [[150, 150, 150]], [[90, 169, 230]]).astype(np.uint8))


def _slug(text: str) -> str:
    """Rótulo de método -> nome de arquivo (ex.: 'modelo geral (treino 25–85%)' -> 'modelo_geral')."""
    import re
    import unicodedata
    base = text.split("(")[0]
    base = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_") or "metodo"


def _summarize(rows: list[dict]) -> dict:
    keys = ["node_precision", "node_recall", "node_f1", "chamfer_s", "point_fscore", "count_rel_err", "frontier_auc",
            "frontier_f1"]
    out: dict = {}
    for group in ("all", "real", "synthetic"):
        sel = [r for r in rows if group == "all" or (r["source"] == "synthetic") == (group == "synthetic")]
        if not sel:
            continue
        out[group] = {}
        for meth in dict.fromkeys(r["method"] for r in sel):
            rs = [r for r in sel if r["method"] == meth]
            out[group][meth] = {k: float(np.nanmean([r.get(k, np.nan) for r in rs])) for k in keys}
            out[group][meth]["n"] = len(rs)
    return out


def _markdown(summary: dict, rows: list[dict], splits, observed_frac: float = 0.5) -> str:
    pct = round(observed_frac * 100)
    lines = [f"# Avaliação — splits: {', '.join(splits)} — {pct}% observado, {100 - pct}% a reconstruir", ""]
    for group, d in summary.items():
        lines += [f"## Cavernas: {group}", "",
                  "| método | n | F1 nós ↑ | precisão ↑ | revocação ↑ | Chamfer (s) ↓ | F-score pts ↑ | erro contagem ↓ | AUC fronteira ↑ |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for meth, m in d.items():
            lines.append(f"| {meth} | {m['n']} | {m['node_f1']:.3f} | {m['node_precision']:.3f} | {m['node_recall']:.3f} | "
                         f"{m['chamfer_s']:.3f} | {m['point_fscore']:.3f} | {m['count_rel_err']:.3f} | "
                         f"{m['frontier_auc']:.3f} |")
        lines.append("")
    lines += ["## Por caverna (modelo+ambiente, média das máscaras)", "",
              "| caverna | F1 nós | Chamfer (s) | AUC fronteira |", "|---|---|---|---|"]
    caves = dict.fromkeys(r["cave"] for r in rows)
    for c in caves:
        rs = [r for r in rows if r["cave"] == c and r["method"] == "modelo+ambiente"]
        if rs:
            lines.append(f"| {c} | {np.mean([r['node_f1'] for r in rs]):.3f} | "
                         f"{np.nanmean([r['chamfer_s'] for r in rs]):.3f} | {np.nanmean([r['frontier_auc'] for r in rs]):.3f} |")
    return "\n".join(lines) + "\n"
