"""Rede neural em grafos para completar cavernas (PyTorch puro, sem PyG).

Arquitetura ``CaveCompletionNet``:

1. Codificadores: MLP de nós (descritores do patch), MLP de arestas
   (deslocamento, distância, tipo, produto das normais) e MLP do vetor ambiental.
2. L blocos de passagem de mensagens (EdgeConv/MPNN com resíduo):
   ``m_ij = MLP([h_i, h_j, e_ij])``, agregação média + máximo,
   ``h_i <- LayerNorm(h_i + MLP([h_i, mean_j m_ij, max_j m_ij]))``.
3. Contexto global: pooling médio/máximo do grafo + ambiente.
4. Cabeças:
   * fronteira: P(nó tem vizinho oculto);
   * K slots por nó: existência, deslocamento 3D e forma do novo patch
     (normal + 3 desvios-padrão);
   * contagem: log((N_ocultos+1)/N_obs).

Slots treinados com casamento húngaro (enumeração exata das permutações,
K pequeno), como em DETR.
"""
from __future__ import annotations

import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import EDGE_F, NODE_F, SHAPE_F
from .environment import ENV_DIM


def mlp(i: int, h: int, o: int, norm: bool = False) -> nn.Sequential:
    layers = [nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o)]
    if norm:
        layers.append(nn.LayerNorm(o))
    return nn.Sequential(*layers)


class MPBlock(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.msg = mlp(3 * h, h, h)
        self.upd = mlp(3 * h, h, h)
        self.norm = nn.LayerNorm(h)
        self.edge_upd = mlp(3 * h, h, h)
        self.enorm = nn.LayerNorm(h)

    def forward(self, h, ei, e):
        src, dst = ei[0], ei[1]
        m = self.msg(torch.cat([h[dst], h[src], e], 1))
        n = h.shape[0]
        deg = torch.zeros(n, device=h.device).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype)).clamp(min=1)
        mean = torch.zeros_like(h).index_add_(0, dst, m) / deg[:, None]
        mx = torch.full_like(h, -1e4).scatter_reduce(0, dst[:, None].expand_as(m), m, "amax", include_self=True)
        mx = torch.where(mx < -1e3, torch.zeros_like(mx), mx)
        h = self.norm(h + self.upd(torch.cat([h, mean, mx], 1)))
        e = self.enorm(e + self.edge_upd(torch.cat([h[dst], h[src], e], 1)))
        return h, e


class CaveCompletionNet(nn.Module):
    def __init__(self, hidden: int = 128, layers: int = 6, slots: int = 4, use_env: bool = True):
        super().__init__()
        self.K = slots
        self.use_env = use_env
        self.node_in = mlp(NODE_F, hidden, hidden, norm=True)
        self.edge_in = mlp(EDGE_F, hidden, hidden, norm=True)
        self.env_in = mlp(ENV_DIM, hidden, hidden, norm=True)
        self.blocks = nn.ModuleList([MPBlock(hidden) for _ in range(layers)])
        self.glob = mlp(3 * hidden, hidden, hidden, norm=True)
        self.frontier_head = mlp(2 * hidden, hidden, 1)
        self.slot_head = mlp(2 * hidden, hidden, slots * (1 + 3 + SHAPE_F))
        self.count_head = mlp(hidden, hidden, 1)

    def forward(self, b: dict) -> dict:
        x, ei, ea, batch, env = b["x"], b["edge_index"], b["edge_attr"], b["batch"], b["env"]
        G = b["num_graphs"]
        envh = self.env_in(env if self.use_env else torch.zeros_like(env))
        h = self.node_in(x) + envh[batch]
        e = self.edge_in(ea)
        for blk in self.blocks:
            h, e = blk(h, ei, e)
        cnt = torch.zeros(G, device=h.device).index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype)).clamp(min=1)
        mean = torch.zeros(G, h.shape[1], device=h.device).index_add_(0, batch, h) / cnt[:, None]
        mx = torch.full((G, h.shape[1]), -1e4, device=h.device).scatter_reduce(
            0, batch[:, None].expand_as(h), h, "amax", include_self=True)
        g = self.glob(torch.cat([mean, mx, envh], 1))
        hc = torch.cat([h, g[batch]], 1)
        sl = self.slot_head(hc).view(-1, self.K, 1 + 3 + SHAPE_F)
        normal = F.normalize(sl[..., 4:7], dim=-1)
        eig = F.softplus(sl[..., 7:10]) + 1e-3
        return {"frontier": self.frontier_head(hc).squeeze(-1), "exist": sl[..., 0], "disp": sl[..., 1:4],
                "shape": torch.cat([normal, eig], -1), "count": self.count_head(g).squeeze(-1)}


_PERMS: dict[int, torch.Tensor] = {}


def _perms(k: int) -> torch.Tensor:
    if k not in _PERMS:
        _PERMS[k] = torch.tensor(list(itertools.permutations(range(k))), dtype=torch.long)
    return _PERMS[k]


def match_slots(pred_disp: torch.Tensor, tgt_disp: torch.Tensor, tmask: torch.Tensor) -> torch.Tensor:
    """Atribuição ótima slot<->alvo (min. soma de distâncias). Retorna (M, K): slot de cada alvo."""
    K = pred_disp.shape[1]
    P = _perms(K).to(pred_disp.device)              # (p, K): P[p, j] = slot do alvo j
    C = torch.cdist(pred_disp, tgt_disp)            # (M, slot, alvo)
    # custo[m,p] = sum_j C[m, P[p,j], j] * mask[m,j]
    Cj = C.permute(0, 2, 1)                         # (M, alvo, slot)
    gathered = Cj[:, torch.arange(K)[None, :].expand_as(P), P]  # (M, p, K)
    cost = (gathered * tmask[:, None, :]).sum(-1)
    best = cost.argmin(1)
    return P[best]


def completion_loss(out: dict, b: dict, weights: dict | None = None) -> tuple[torch.Tensor, dict]:
    w = {"frontier": 1.0, "exist": 1.0, "disp": 2.0, "normal": 0.5, "eig": 1.0, "count": 0.5}
    if weights:
        w.update(weights)
    ft = b["frontier"]
    pos_w = ((1 - ft).sum() / ft.sum().clamp(min=1)).clamp(max=10)
    l_front = F.binary_cross_entropy_with_logits(out["frontier"], ft, pos_weight=pos_w)
    sel = ft > 0.5
    logs = {"frontier": l_front.item()}
    total = w["frontier"] * l_front
    if sel.any():
        pd, td, tm = out["disp"][sel], b["tdisp"][sel], b["tmask"][sel]
        ps, ts = out["shape"][sel], b["tshape"][sel]
        with torch.no_grad():
            assign = match_slots(pd, td, tm)            # (M, K) slot do alvo j
        M, K = assign.shape
        ar = torch.arange(M)[:, None].expand(M, K)
        exist_t = torch.zeros(M, K)
        exist_t[ar[tm > 0], assign[tm > 0]] = 1.0
        l_exist = F.binary_cross_entropy_with_logits(out["exist"][sel], exist_t)
        pd_m = pd[ar, assign]                           # (M, K, 3) alinhado aos alvos
        ps_m = ps[ar, assign]
        denom = tm.sum().clamp(min=1)
        l_disp = (F.smooth_l1_loss(pd_m, td, reduction="none").sum(-1) * tm).sum() / denom
        cos = (ps_m[..., :3] * ts[..., :3]).sum(-1).abs()
        l_norm = ((1 - cos) * tm).sum() / denom
        l_eig = (F.smooth_l1_loss(ps_m[..., 3:], ts[..., 3:], reduction="none").sum(-1) * tm).sum() / denom
        total = total + w["exist"] * l_exist + w["disp"] * l_disp + w["normal"] * l_norm + w["eig"] * l_eig
        logs.update(exist=l_exist.item(), disp=l_disp.item(), normal=l_norm.item(), eig=l_eig.item())
    l_count = F.mse_loss(out["count"], b["gcount"])
    total = total + w["count"] * l_count
    logs["count"] = l_count.item()
    logs["total"] = total.item()
    return total, logs
