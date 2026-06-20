#!/usr/bin/env python3
"""ELPA-GSSL Gate 0 pilot.

The script runs one dataset/split/variant cell and writes a single JSON result.
Training never reads ground-truth labels; labels are used only by the frozen
embedding + logistic-regression evaluator inherited from earlier Gate 0 runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GSC_DIR = PROJECT_ROOT / "experiments" / "gsc_gcl"
ACR_DIR = PROJECT_ROOT / "experiments" / "acr_gcl"
sys.path.insert(0, str(GSC_DIR))
sys.path.insert(0, str(ACR_DIR))

from gsc_gcl_pilot import data_sanity, load_dataset, load_split  # noqa: E402
from acr_gcl_pilot import drop_undirected_edges, linear_eval, normalize, sparse_norm_adj  # noqa: E402


NO_TRAIN_VARIANTS = {"raw_x"}
EPISODE_VARIANTS = {
    "ridge_no_grad",
    "naq_style_proto",
    "random_episode_labels",
    "elpa_content_only",
    "elpa_ppr_only",
    "elpa_full",
}
LEARNED_VARIANTS = {
    "grace_lite",
    "bgrl_lite",
    "graphmae_lite",
    "pseudo_ce_bank",
    *EPISODE_VARIANTS,
}
ALL_VARIANTS = sorted(NO_TRAIN_VARIANTS | LEARNED_VARIANTS)
RIDGE_VARIANTS = {"ridge_no_grad", "random_episode_labels", "elpa_content_only", "elpa_ppr_only", "elpa_full"}


@dataclass
class EpisodeBank:
    source: str
    labels: torch.Tensor
    class_nodes: List[torch.Tensor]
    num_classes: int


@dataclass
class Episode:
    support_idx: torch.Tensor
    support_y: torch.Tensor
    query_idx: torch.Tensor
    query_y: torch.Tensor
    num_way: int
    min_class_count: int
    source: str
    support_query_overlap: int


def choose_device(device: str) -> torch.device:
    if torch.cuda.is_available() and device.startswith("cuda"):
        return torch.device(device)
    return torch.device("cpu")


def reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def layer_norm(z: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(z, (z.size(1),))


def branch_stats(z: torch.Tensor, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_dim": int(z.size(1)),
        f"{prefix}_var_mean": float(z.detach().var(dim=0, unbiased=False).mean().item()),
        f"{prefix}_l2_mean": float(z.detach().norm(dim=1).mean().item()),
    }


def feature_column_dropout(x: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0:
        return x
    keep = torch.rand((x.size(1),), device=x.device) >= p
    out = x.clone()
    out[:, ~keep] = 0.0
    return out


def element_mask(x: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0:
        return torch.zeros_like(x, dtype=torch.bool)
    return torch.rand_like(x) < p


def apply_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[mask] = 0.0
    return out


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.any():
        return F.mse_loss(pred[mask], target[mask])
    return F.mse_loss(pred, target)


def variance_regularizer(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(1.0 - std).mean()


def covariance_regularizer(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(dim=0, keepdim=True)
    denom = float(max(z.size(0) - 1, 1))
    cov = (z.t() @ z) / denom
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / float(max(z.size(1), 1))


def anti_collapse(z: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    return args.beta * (args.lambda_var * variance_regularizer(z) + args.lambda_cov * covariance_regularizer(z))


def direct_raw_embedding(x: torch.Tensor) -> torch.Tensor:
    return normalize(x)


@torch.no_grad()
def ppr_smooth_features(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    steps: int,
    alpha: float,
    device: torch.device,
) -> torch.Tensor:
    adj = sparse_norm_adj(edge_index, num_nodes, device)
    base = normalize(x)
    out = base
    for _ in range(steps):
        out = alpha * base + (1.0 - alpha) * torch.sparse.mm(adj, out)
        out = normalize(out)
    return out


@torch.no_grad()
def torch_kmeans(x: torch.Tensor, num_clusters: int, iters: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    z = normalize(x)
    n = z.size(0)
    k = max(2, min(int(num_clusters), int(n)))
    gen = torch.Generator(device=z.device).manual_seed(seed)
    init = torch.randperm(n, generator=gen, device=z.device)[:k]
    centers = z[init].clone()
    labels = torch.zeros(n, dtype=torch.long, device=z.device)
    for _ in range(max(1, iters)):
        sim = z @ normalize(centers).t()
        labels = sim.argmax(dim=1)
        new_centers = centers.clone()
        for cid in range(k):
            mask = labels == cid
            if int(mask.sum().item()) > 0:
                new_centers[cid] = z[mask].mean(dim=0)
            else:
                ridx = torch.randint(n, (1,), generator=gen, device=z.device).item()
                new_centers[cid] = z[ridx]
        centers = normalize(new_centers)
    sim = z @ normalize(centers).t()
    labels = sim.argmax(dim=1)
    confidence = sim.max(dim=1).values
    return labels, confidence


@torch.no_grad()
def balanced_random_labels(num_nodes: int, num_classes: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    labels = torch.arange(num_nodes, device=device) % int(num_classes)
    perm = torch.randperm(num_nodes, generator=gen, device=device)
    return labels[perm].long()


def make_episode_bank(source: str, labels: torch.Tensor, num_classes: int) -> EpisodeBank:
    class_nodes: List[torch.Tensor] = []
    for cid in range(num_classes):
        class_nodes.append(torch.nonzero(labels == cid, as_tuple=False).view(-1))
    return EpisodeBank(source=source, labels=labels.long(), class_nodes=class_nodes, num_classes=num_classes)


def build_episode_banks(args: argparse.Namespace, data: Any, device: torch.device) -> Dict[str, EpisodeBank]:
    content_labels, _ = torch_kmeans(data.x, args.pseudo_classes, args.kmeans_iters, args.seed + args.split_id * 1000 + 11)
    ppr_x = ppr_smooth_features(
        data.x,
        data.edge_index,
        data.num_nodes,
        args.ppr_steps,
        args.ppr_alpha,
        device,
    )
    ppr_labels, _ = torch_kmeans(ppr_x, args.pseudo_classes, args.kmeans_iters, args.seed + args.split_id * 1000 + 29)
    random_labels = balanced_random_labels(data.num_nodes, args.pseudo_classes, args.seed + args.split_id * 1000 + 97, device)
    return {
        "content_only": make_episode_bank("content_only", content_labels, args.pseudo_classes),
        "content_ppr": make_episode_bank("content_ppr", ppr_labels, args.pseudo_classes),
        "random": make_episode_bank("random", random_labels, args.pseudo_classes),
    }


def take_nodes(nodes: torch.Tensor, count: int) -> torch.Tensor:
    if int(nodes.numel()) <= 0:
        raise RuntimeError("Cannot sample an empty pseudo class.")
    if int(nodes.numel()) >= count:
        idx = torch.randperm(nodes.numel(), device=nodes.device)[:count]
        return nodes[idx]
    idx = torch.randint(nodes.numel(), (count,), device=nodes.device)
    return nodes[idx]


def sample_episode(bank: EpisodeBank, args: argparse.Namespace) -> Episode:
    eligible = [cid for cid, nodes in enumerate(bank.class_nodes) if int(nodes.numel()) > 0]
    if not eligible:
        raise RuntimeError(f"Episode bank {bank.source} has no non-empty pseudo classes.")
    if len(eligible) >= args.k_way:
        class_ids = random.sample(eligible, args.k_way)
    else:
        class_ids = eligible + random.choices(eligible, k=args.k_way - len(eligible))
    support_parts: List[torch.Tensor] = []
    query_parts: List[torch.Tensor] = []
    local_support: List[int] = []
    local_query: List[int] = []
    min_count = 10**9
    for local_id, cid in enumerate(class_ids):
        nodes = bank.class_nodes[cid]
        min_count = min(min_count, int(nodes.numel()))
        if int(nodes.numel()) >= args.n_support + args.n_query:
            perm = torch.randperm(nodes.numel(), device=nodes.device)[: args.n_support + args.n_query]
            chosen = nodes[perm]
            support = chosen[: args.n_support]
            query = chosen[args.n_support :]
        else:
            if int(nodes.numel()) >= 2:
                perm = torch.randperm(nodes.numel(), device=nodes.device)
                split = max(1, min(int(nodes.numel()) - 1, int(math.ceil(nodes.numel() * 0.5))))
                support_pool = nodes[perm[:split]]
                query_pool = nodes[perm[split:]]
                support = take_nodes(support_pool, args.n_support)
                query = take_nodes(query_pool, args.n_query)
            else:
                support = take_nodes(nodes, args.n_support)
                query = take_nodes(nodes, args.n_query)
        support_parts.append(support)
        query_parts.append(query)
        local_support.extend([local_id] * args.n_support)
        local_query.extend([local_id] * args.n_query)
    device = support_parts[0].device
    support_idx = torch.cat(support_parts, dim=0)
    query_idx = torch.cat(query_parts, dim=0)
    overlap = int(torch.isin(support_idx.unique(), query_idx.unique()).sum().item())
    return Episode(
        support_idx=support_idx,
        support_y=torch.tensor(local_support, dtype=torch.long, device=device),
        query_idx=query_idx,
        query_y=torch.tensor(local_query, dtype=torch.long, device=device),
        num_way=len(class_ids),
        min_class_count=int(min_count),
        source=bank.source,
        support_query_overlap=overlap,
    )


class GCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


class Projector(nn.Module):
    def __init__(self, dim: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, proj_dim), nn.ELU(), nn.Linear(proj_dim, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class GraphSSLModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, proj_dim: int, dropout: float):
        super().__init__()
        self.encoder = GCNEncoder(in_dim, hidden_dim, out_dim, dropout)
        self.projector = Projector(out_dim, proj_dim)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.projector(z)


class GraphMAELite(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.encoder = GCNEncoder(in_dim, hidden_dim, out_dim, dropout)
        self.decoder = nn.Sequential(nn.Linear(out_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, in_dim))

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, edge_index)
        return z, self.decoder(z)


class Predictor(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class PseudoCEModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float, head_dims: Sequence[int]):
        super().__init__()
        self.encoder = GCNEncoder(in_dim, hidden_dim, out_dim, dropout)
        self.heads = nn.ModuleList([nn.Linear(out_dim, int(dim)) for dim in head_dims])

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)


def info_nce_loss(h1: torch.Tensor, h2: torch.Tensor, tau: float) -> torch.Tensor:
    z1 = normalize(h1)
    z2 = normalize(h2)
    sim12 = torch.exp((z1 @ z2.t()) / tau)
    sim11 = torch.exp((z1 @ z1.t()) / tau)
    denom = sim12.sum(dim=1) + sim11.sum(dim=1) - sim11.diag()
    loss1 = -torch.log(sim12.diag() / denom.clamp_min(1e-12))
    sim21 = sim12.t()
    sim22 = torch.exp((z2 @ z2.t()) / tau)
    denom2 = sim21.sum(dim=1) + sim22.sum(dim=1) - sim22.diag()
    loss2 = -torch.log(sim21.diag() / denom2.clamp_min(1e-12))
    return (loss1.mean() + loss2.mean()) * 0.5


def bootstrap_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = normalize(pred)
    target = normalize(target.detach())
    return 2.0 - 2.0 * (pred * target).sum(dim=1).mean()


@torch.no_grad()
def ema_update(student: nn.Module, teacher: nn.Module, momentum: float) -> None:
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)


def dropped_edges(edge_index: torch.Tensor, drop_rate: float, num_nodes: int, seed: int, device: torch.device) -> torch.Tensor:
    return drop_undirected_edges(edge_index, drop_rate, num_nodes, seed).to(device)


def train_grace_lite(args: argparse.Namespace, data: Any, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = GraphSSLModel(data.x.size(1), args.hidden_dim, args.final_dim, args.proj_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()
        edge1 = dropped_edges(data.edge_index, args.edge_drop, data.num_nodes, args.seed + epoch * 17 + 1, device)
        edge2 = dropped_edges(data.edge_index, args.edge_drop, data.num_nodes, args.seed + epoch * 17 + 2, device)
        z1 = model.project(model.encode(feature_column_dropout(data.x, args.feature_drop), edge1))
        z2 = model.project(model.encode(feature_column_dropout(data.x, args.feature_drop), edge2))
        h = layer_norm(model.encode(data.x, data.edge_index))
        loss = info_nce_loss(z1, z2, args.tau) + anti_collapse(h, args)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z = layer_norm(model.encode(data.x, data.edge_index))
    return z, {"final_loss": losses[-1], "min_loss": min(losses), "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}


def train_bgrl_lite(args: argparse.Namespace, data: Any, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    student = GCNEncoder(data.x.size(1), args.hidden_dim, args.final_dim, args.dropout).to(device)
    teacher = copy.deepcopy(student).to(device)
    predictor = Predictor(args.final_dim, args.hidden_dim).to(device)
    for param in teacher.parameters():
        param.requires_grad_(False)
    opt = torch.optim.Adam(list(student.parameters()) + list(predictor.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        student.train()
        predictor.train()
        teacher.eval()
        opt.zero_grad()
        edge1 = dropped_edges(data.edge_index, args.edge_drop, data.num_nodes, args.seed + epoch * 19 + 3, device)
        edge2 = dropped_edges(data.edge_index, args.edge_drop, data.num_nodes, args.seed + epoch * 19 + 4, device)
        x1 = feature_column_dropout(data.x, args.feature_drop)
        x2 = feature_column_dropout(data.x, args.feature_drop)
        s1 = student(x1, edge1)
        s2 = student(x2, edge2)
        with torch.no_grad():
            t1 = teacher(x1, edge1)
            t2 = teacher(x2, edge2)
        h = layer_norm(student(data.x, data.edge_index))
        loss = 0.5 * (bootstrap_loss(predictor(s1), t2) + bootstrap_loss(predictor(s2), t1))
        loss = loss + anti_collapse(h, args)
        loss.backward()
        opt.step()
        ema_update(student, teacher, args.ema_momentum)
        losses.append(float(loss.detach().item()))
    student.eval()
    with torch.no_grad():
        z = layer_norm(student(data.x, data.edge_index))
    return z, {"final_loss": losses[-1], "min_loss": min(losses), "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}


def train_graphmae_lite(args: argparse.Namespace, data: Any, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = GraphMAELite(data.x.size(1), args.hidden_dim, args.final_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        mask = element_mask(data.x, args.mask_rate)
        z, pred = model(apply_mask(data.x, mask), data.edge_index)
        loss = masked_mse(pred, data.x, mask) + anti_collapse(layer_norm(z), args)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z = layer_norm(model.encode(data.x, data.edge_index))
    return z, {"final_loss": losses[-1], "min_loss": min(losses), "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}


def select_banks(variant: str, all_banks: Dict[str, EpisodeBank]) -> List[EpisodeBank]:
    if variant == "elpa_content_only":
        return [all_banks["content_only"]]
    if variant == "elpa_ppr_only":
        return [all_banks["content_ppr"]]
    if variant == "random_episode_labels":
        return [all_banks["random"]]
    return [all_banks["content_only"], all_banks["content_ppr"]]


def train_pseudo_ce_bank(
    args: argparse.Namespace,
    data: Any,
    banks: List[EpisodeBank],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = PseudoCEModel(
        data.x.size(1),
        args.hidden_dim,
        args.final_dim,
        args.dropout,
        [bank.num_classes for bank in banks],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    pseudo_accs: List[float] = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        h = layer_norm(model.encode(data.x, data.edge_index))
        bank_losses: List[torch.Tensor] = []
        for head, bank in zip(model.heads, banks):
            logits = head(h)
            bank_losses.append(F.cross_entropy(logits, bank.labels))
            pseudo_accs.append(float((logits.argmax(dim=1) == bank.labels).float().mean().detach().item()))
        loss = torch.stack(bank_losses).mean() + anti_collapse(h, args)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z = layer_norm(model.encode(data.x, data.edge_index))
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "elapsed_sec": float(time.perf_counter() - start),
        "pseudo_train_acc_mean": float(np.mean(pseudo_accs)) if pseudo_accs else None,
        "episode_sources": ",".join(bank.source for bank in banks),
        **branch_stats(z, "z"),
    }


def ridge_episode_loss(
    h: torch.Tensor,
    episode: Episode,
    ridge_lambda: float,
    through_probe: bool,
) -> Tuple[torch.Tensor, float, float, int]:
    hs = h[episode.support_idx]
    hq = h[episode.query_idx]
    hs_solver = hs if through_probe else hs.detach()
    y = F.one_hot(episode.support_y, num_classes=episode.num_way).float()
    eye = torch.eye(hs_solver.size(1), device=h.device, dtype=hs_solver.dtype)
    gram = hs_solver.t() @ hs_solver + float(ridge_lambda) * eye
    rhs = hs_solver.t() @ y
    solver_failed = 0
    try:
        w = torch.linalg.solve(gram, rhs)
    except RuntimeError:
        solver_failed = 1
        w = torch.linalg.pinv(gram) @ rhs
    if not through_probe:
        w = w.detach()
    logits = hq @ w
    loss = F.cross_entropy(logits, episode.query_y)
    acc = float((logits.argmax(dim=1) == episode.query_y).float().mean().detach().item())
    cond = float(torch.linalg.cond(gram.detach()).clamp_max(1e12).item())
    return loss, acc, cond, solver_failed


def ridge_batch_loss(
    h: torch.Tensor,
    episodes: Sequence[Episode],
    ridge_lambda: float,
    through_probe: bool,
) -> Tuple[torch.Tensor, float, List[float], int]:
    if not episodes:
        raise RuntimeError("ridge_batch_loss requires at least one episode.")
    support_idx = torch.stack([episode.support_idx for episode in episodes], dim=0)
    query_idx = torch.stack([episode.query_idx for episode in episodes], dim=0)
    support_y = torch.stack([episode.support_y for episode in episodes], dim=0)
    query_y = torch.stack([episode.query_y for episode in episodes], dim=0)
    num_way = int(episodes[0].num_way)
    hs = h[support_idx]
    hq = h[query_idx]
    hs_solver = hs if through_probe else hs.detach()
    y = F.one_hot(support_y, num_classes=num_way).float()
    eye = torch.eye(hs_solver.size(-1), device=h.device, dtype=hs_solver.dtype).unsqueeze(0)
    gram = torch.bmm(hs_solver.transpose(1, 2), hs_solver) + float(ridge_lambda) * eye
    rhs = torch.bmm(hs_solver.transpose(1, 2), y)
    solver_failed = 0
    try:
        w = torch.linalg.solve(gram, rhs)
    except RuntimeError:
        solver_failed = len(episodes)
        w = torch.bmm(torch.linalg.pinv(gram), rhs)
    if not through_probe:
        w = w.detach()
    logits = torch.bmm(hq, w)
    loss = F.cross_entropy(logits.reshape(-1, num_way), query_y.reshape(-1))
    acc = float((logits.argmax(dim=2) == query_y).float().mean().detach().item())
    cond = torch.linalg.cond(gram.detach()).clamp_max(1e12).detach().cpu().tolist()
    return loss, acc, [float(x) for x in cond], solver_failed


def proto_episode_loss(h: torch.Tensor, episode: Episode, tau: float) -> Tuple[torch.Tensor, float]:
    support = h[episode.support_idx].view(episode.num_way, -1, h.size(1))
    proto = normalize(support.mean(dim=1))
    query = normalize(h[episode.query_idx])
    logits = (query @ proto.t()) / max(tau, 1e-6)
    loss = F.cross_entropy(logits, episode.query_y)
    acc = float((logits.argmax(dim=1) == episode.query_y).float().mean().detach().item())
    return loss, acc


def train_episode_variant(
    args: argparse.Namespace,
    data: Any,
    variant: str,
    banks: List[EpisodeBank],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = GCNEncoder(data.x.size(1), args.hidden_dim, args.final_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    pseudo_accs: List[float] = []
    conds: List[float] = []
    min_counts: List[int] = []
    overlap_counts: List[int] = []
    solver_failures = 0
    start = time.perf_counter()
    through_probe = variant != "ridge_no_grad"
    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()
        h = layer_norm(model(data.x, data.edge_index))
        episodes: List[Episode] = []
        for ep_id in range(args.episodes_per_epoch):
            bank = banks[(epoch * args.episodes_per_epoch + ep_id) % len(banks)]
            episode = sample_episode(bank, args)
            episodes.append(episode)
            min_counts.append(episode.min_class_count)
            overlap_counts.append(episode.support_query_overlap)
        if variant == "naq_style_proto":
            episode_losses: List[torch.Tensor] = []
            for episode in episodes:
                loss, acc = proto_episode_loss(h, episode, args.tau)
                episode_losses.append(loss)
                pseudo_accs.append(acc)
            train_loss = torch.stack(episode_losses).mean()
        else:
            train_loss, acc, cond_values, failed = ridge_batch_loss(h, episodes, args.ridge_lambda, through_probe)
            pseudo_accs.append(acc)
            conds.extend(cond_values)
            solver_failures += failed
        loss = train_loss + anti_collapse(h, args)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z = layer_norm(model(data.x, data.edge_index))
    stats: Dict[str, Any] = {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "elapsed_sec": float(time.perf_counter() - start),
        "pseudo_query_acc_mean": float(np.mean(pseudo_accs)) if pseudo_accs else None,
        "pseudo_query_acc_last": float(pseudo_accs[-1]) if pseudo_accs else None,
        "episodes_total": int(args.epochs * args.episodes_per_epoch),
        "episode_sources": ",".join(bank.source for bank in banks),
        "effective_min_class_count_min": int(min(min_counts)) if min_counts else None,
        "effective_min_class_count_mean": float(np.mean(min_counts)) if min_counts else None,
        "support_query_overlap_max": int(max(overlap_counts)) if overlap_counts else 0,
        "support_query_overlap_mean": float(np.mean(overlap_counts)) if overlap_counts else 0.0,
        "ridge_lambda": float(args.ridge_lambda),
        "solver_failures": int(solver_failures),
        "through_probe_gradient": bool(through_probe and variant != "naq_style_proto"),
        **branch_stats(z, "z"),
    }
    if conds:
        stats.update(
            {
                "ridge_condition_mean": float(np.mean(conds)),
                "ridge_condition_max": float(np.max(conds)),
            }
        )
    return z, stats


def run_variant(args: argparse.Namespace) -> Dict[str, Any]:
    reset_seed(args.seed + args.split_id * 1000)
    device = choose_device(args.device)
    labeled_data = load_dataset(args.dataset)
    data = labeled_data.to(device)
    train_data = SimpleNamespace(x=data.x, edge_index=data.edge_index, num_nodes=data.num_nodes)

    start = time.perf_counter()
    if args.variant == "raw_x":
        z = direct_raw_embedding(train_data.x)
        train_stats: Dict[str, Any] = {
            "final_loss": None,
            "min_loss": None,
            "elapsed_sec": float(time.perf_counter() - start),
            "control_family": "direct_no_training",
            **branch_stats(z, "z"),
        }
    else:
        banks = build_episode_banks(args, train_data, device)
        if args.variant == "grace_lite":
            z, train_stats = train_grace_lite(args, train_data, device)
        elif args.variant == "bgrl_lite":
            z, train_stats = train_bgrl_lite(args, train_data, device)
        elif args.variant == "graphmae_lite":
            z, train_stats = train_graphmae_lite(args, train_data, device)
        elif args.variant == "pseudo_ce_bank":
            z, train_stats = train_pseudo_ce_bank(args, train_data, select_banks("elpa_full", banks), device)
        elif args.variant in EPISODE_VARIANTS:
            z, train_stats = train_episode_variant(args, train_data, args.variant, select_banks(args.variant, banks), device)
        else:
            raise ValueError(f"Unsupported variant: {args.variant}")

    nan_detected = bool(torch.isnan(z).any().item() or torch.isinf(z).any().item())
    train_mask, val_mask, test_mask = load_split(labeled_data, args.dataset, args.split_id, args.seed)
    eval_metrics = linear_eval(z, labeled_data.y, train_mask, val_mask, test_mask)
    return {
        "mode": "train",
        "run_id": args.run_id,
        "dataset": args.dataset,
        "variant": args.variant,
        "split_id": args.split_id,
        "seed": args.seed,
        "epochs": 0 if args.variant in NO_TRAIN_VARIANTS else args.epochs,
        "device": str(device),
        "num_nodes": int(train_data.num_nodes),
        "num_edges": int(train_data.edge_index.size(1)),
        "num_features": int(train_data.x.size(1)),
        "num_classes": int(labeled_data.y.max().item() + 1),
        "embedding_dim": int(z.size(1)),
        "method": "ELPA-GSSL",
        "variant_family": "direct" if args.variant in NO_TRAIN_VARIANTS else "self_supervised",
        "pseudo_classes": int(args.pseudo_classes),
        "k_way": int(args.k_way),
        "n_support": int(args.n_support),
        "n_query": int(args.n_query),
        "episodes_per_epoch": int(args.episodes_per_epoch),
        "ppr_steps": int(args.ppr_steps),
        "ppr_alpha": float(args.ppr_alpha),
        "hidden_dim": int(args.hidden_dim),
        "final_dim": int(args.final_dim),
        "uses_ground_truth_labels_for_eval": True,
        "uses_labels_for_training": False,
        "true_label_usage": "final frozen logistic-regression evaluation only",
        "nan_detected": nan_detected,
        **train_stats,
        **eval_metrics,
    }


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["data_sanity", "train"], required=True)
    parser.add_argument("--run_id", default="manual")
    parser.add_argument("--dataset", default="cora")
    parser.add_argument("--variant", choices=ALL_VARIANTS, default="raw_x")
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--final_dim", type=int, default=128)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--feature_drop", type=float, default=0.2)
    parser.add_argument("--edge_drop", type=float, default=0.2)
    parser.add_argument("--mask_rate", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--ema_momentum", type=float, default=0.99)
    parser.add_argument("--pseudo_classes", type=int, default=16)
    parser.add_argument("--kmeans_iters", type=int, default=25)
    parser.add_argument("--ppr_steps", type=int, default=8)
    parser.add_argument("--ppr_alpha", type=float, default=0.2)
    parser.add_argument("--k_way", type=int, default=8)
    parser.add_argument("--n_support", type=int, default=8)
    parser.add_argument("--n_query", type=int, default=32)
    parser.add_argument("--episodes_per_epoch", type=int, default=32)
    parser.add_argument("--ridge_lambda", type=float, default=1e-2)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lambda_var", type=float, default=1.0)
    parser.add_argument("--lambda_cov", type=float, default=0.04)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "data_sanity":
        result = data_sanity(args.dataset, args.split_id, args.seed)
        result["run_id"] = args.run_id
        result["mode"] = "data_sanity"
        result["uses_ground_truth_labels_for_eval"] = True
        result["uses_labels_for_training"] = False
    else:
        result = run_variant(args)
    result.setdefault("run_id", args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output is not None:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
