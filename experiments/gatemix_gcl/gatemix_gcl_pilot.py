#!/usr/bin/env python3
"""GateMix-GCL Gate 0 pilot: feature/graph reliability gate, accuracy first."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import dropout_edge


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GSC_DIR = PROJECT_ROOT / "experiments" / "gsc_gcl"
ACR_DIR = PROJECT_ROOT / "experiments" / "acr_gcl"
sys.path.insert(0, str(GSC_DIR))
sys.path.insert(0, str(ACR_DIR))

from gsc_gcl_pilot import data_sanity, load_dataset, load_split, set_seed  # noqa: E402
from acr_gcl_pilot import drop_features, embedding_diagnostics, linear_eval, normalize  # noqa: E402


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        z = self.conv1(x, edge_index)
        z = F.elu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.conv2(z, edge_index)


class Projector(nn.Module):
    def __init__(self, dim: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, proj_dim), nn.ELU(), nn.Linear(proj_dim, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class GraphContrastiveModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, proj_dim: int, dropout: float):
        super().__init__()
        self.encoder = GCNEncoder(in_dim, hidden_dim, out_dim, dropout)
        self.projector = Projector(out_dim, proj_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.projector(z)


class FeatureContrastiveModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, proj_dim: int, dropout: float):
        super().__init__()
        self.encoder = MLPEncoder(in_dim, hidden_dim, out_dim, dropout)
        self.projector = Projector(out_dim, proj_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.projector(z)


class GateMixModel(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        proj_dim: int,
        dropout: float,
        num_prototypes: int,
        gate_hidden: int,
        seed: int,
    ):
        super().__init__()
        self.x_encoder = MLPEncoder(in_dim, hidden_dim, out_dim, dropout)
        self.g_encoder = GCNEncoder(in_dim, hidden_dim, out_dim, dropout)
        self.x_projector = Projector(out_dim, proj_dim)
        self.g_projector = Projector(out_dim, proj_dim)
        self.mix_projector = Projector(out_dim, proj_dim)
        if gate_hidden > 0:
            self.gate = nn.Sequential(
                nn.Linear(5, gate_hidden),
                nn.ELU(),
                nn.Linear(gate_hidden, 1),
            )
        else:
            self.gate = nn.Linear(5, 1)
        self.global_logit = nn.Parameter(torch.tensor(0.0))
        gen = torch.Generator().manual_seed(seed + 12345)
        proto = torch.randn((num_prototypes, out_dim), generator=gen)
        self.register_buffer("prototypes", normalize(proto))

    def encode_feature(self, x: torch.Tensor) -> torch.Tensor:
        return self.x_encoder(x)

    def encode_graph(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.g_encoder(x, edge_index)

    def project_x(self, z: torch.Tensor) -> torch.Tensor:
        return self.x_projector(z)

    def project_g(self, z: torch.Tensor) -> torch.Tensor:
        return self.g_projector(z)

    def project_mix(self, z: torch.Tensor) -> torch.Tensor:
        return self.mix_projector(z)

    @torch.no_grad()
    def prototype_entropy(self, z: torch.Tensor, temperature: float) -> torch.Tensor:
        logits = normalize(z) @ normalize(self.prototypes).t()
        probs = torch.softmax(logits / max(temperature, 1e-6), dim=1).clamp_min(1e-12)
        ent = -(probs * probs.log()).sum(dim=1)
        return ent / float(np.log(max(self.prototypes.size(0), 2)))

    @torch.no_grad()
    def update_prototypes(self, z: torch.Tensor, momentum: float) -> None:
        z_norm = normalize(z.detach())
        assign = (z_norm @ normalize(self.prototypes).t()).argmax(dim=1)
        updated = self.prototypes.clone()
        for pid in range(self.prototypes.size(0)):
            mask = assign == pid
            if int(mask.sum().item()) == 0:
                continue
            mean = normalize(z_norm[mask].mean(dim=0, keepdim=True)).squeeze(0)
            updated[pid] = F.normalize(momentum * updated[pid] + (1.0 - momentum) * mean, p=2, dim=0, eps=1e-12)
        self.prototypes.copy_(normalize(updated))


def choose_device(device: str) -> torch.device:
    if torch.cuda.is_available() and device.startswith("cuda"):
        return torch.device(device)
    return torch.device("cpu")


def standardize_columns(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    return (x - mean) / std


@torch.no_grad()
def static_gate_features(x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    z = normalize(x)
    src, dst = edge_index
    cos = (z[src] * z[dst]).sum(dim=1)
    cos_sum = torch.zeros(num_nodes, device=x.device)
    deg = torch.zeros(num_nodes, device=x.device)
    cos_sum.index_add_(0, src, cos)
    deg.index_add_(0, src, torch.ones_like(cos))
    mean_cos = cos_sum / deg.clamp_min(1.0)
    neighbor_disagreement = 1.0 - mean_cos
    log_degree = torch.log1p(deg)
    log_degree = log_degree / log_degree.max().clamp_min(1.0)
    return torch.stack([neighbor_disagreement, log_degree], dim=1)


def gate_values(
    model: GateMixModel,
    static_feats: torch.Tensor,
    zx1: torch.Tensor,
    zx2: torch.Tensor,
    zg1: torch.Tensor,
    zg2: torch.Tensor,
    variant: str,
    proto_temperature: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if variant == "global_mix":
        g = torch.sigmoid(model.global_logit).expand(zx1.size(0))
        return g, {"gate_mean": float(g[0].detach().item()), "gate_std": 0.0, "gate_min": float(g[0].detach().item()), "gate_max": float(g[0].detach().item())}

    graph_stability = F.cosine_similarity(zg1.detach(), zg2.detach(), dim=1)
    branch_agreement = F.cosine_similarity(((zx1 + zx2) * 0.5).detach(), ((zg1 + zg2) * 0.5).detach(), dim=1)
    entropy = model.prototype_entropy((zg1 + zg2) * 0.5, proto_temperature)
    feats = torch.cat(
        [
            static_feats[:, 0:1],
            graph_stability[:, None],
            branch_agreement[:, None],
            entropy[:, None],
            static_feats[:, 1:2],
        ],
        dim=1,
    )
    feats = standardize_columns(feats).detach()
    g = torch.sigmoid(model.gate(feats).squeeze(-1))
    stats = {
        "gate_mean": float(g.detach().mean().item()),
        "gate_std": float(g.detach().std(unbiased=False).item()),
        "gate_min": float(g.detach().min().item()),
        "gate_max": float(g.detach().max().item()),
        "gate_neighbor_disagreement_corr": pearson_corr(g.detach(), static_feats[:, 0].detach()),
        "gate_graph_stability_corr": pearson_corr(g.detach(), graph_stability.detach()),
        "gate_branch_agreement_corr": pearson_corr(g.detach(), branch_agreement.detach()),
        "gate_entropy_corr": pearson_corr(g.detach(), entropy.detach()),
    }
    return g, stats


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    av = a - a.mean()
    bv = b - b.mean()
    denom = (av.norm() * bv.norm()).clamp_min(1e-12)
    return float(((av * bv).sum() / denom).item())


def nce_per_node(h1: torch.Tensor, h2: torch.Tensor, tau: float) -> Tuple[torch.Tensor, Dict[str, float]]:
    n = h1.size(0)
    z1 = normalize(h1)
    z2 = normalize(h2)
    sim12_raw = z1 @ z2.t()
    sim11_raw = z1 @ z1.t()
    sim22_raw = z2 @ z2.t()
    eye = torch.eye(n, dtype=torch.bool, device=h1.device)
    exp12 = torch.exp(sim12_raw / tau)
    exp11 = torch.exp(sim11_raw / tau).masked_fill(eye, 0.0)
    exp22 = torch.exp(sim22_raw / tau).masked_fill(eye, 0.0)
    denom1 = (exp12.sum(dim=1) + exp11.sum(dim=1)).clamp_min(1e-12)
    denom2 = (exp12.t().sum(dim=1) + exp22.sum(dim=1)).clamp_min(1e-12)
    loss1 = -torch.log(exp12.diag() / denom1)
    loss2 = -torch.log(exp12.diag() / denom2)
    neg_mask = ~eye
    neg_values = torch.cat([sim12_raw[neg_mask], sim11_raw[neg_mask], sim22_raw[neg_mask]])
    return 0.5 * (loss1 + loss2), {
        "negative_similarity_variance": float(neg_values.detach().var(unbiased=False).item()),
    }


def weighted_mean(values: torch.Tensor, weights: Optional[torch.Tensor]) -> torch.Tensor:
    if weights is None:
        return values.mean()
    w = weights.detach().clamp_min(0.0)
    return (values * w).sum() / w.sum().clamp_min(1e-6)


def variance_regularizer(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(1.0 - std).mean()


def agreement_loss(a: torch.Tensor, b: torch.Tensor, weights: Optional[torch.Tensor]) -> torch.Tensor:
    loss = 1.0 - F.cosine_similarity(a, b, dim=1)
    return weighted_mean(loss, weights)


def mix_embeddings(zx: torch.Tensor, zg: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return gate[:, None] * zg + (1.0 - gate[:, None]) * zx


def train_simple_graph(args: argparse.Namespace, data: Any, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = GraphContrastiveModel(data.x.size(1), args.hidden_dim, args.out_dim, args.proj_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses = []
    neg_vars = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        e1, _ = dropout_edge(data.edge_index, p=args.drop_edge_1, force_undirected=True, training=True)
        e2, _ = dropout_edge(data.edge_index, p=args.drop_edge_2, force_undirected=True, training=True)
        x1 = drop_features(data.x, args.drop_feat_1)
        x2 = drop_features(data.x, args.drop_feat_2)
        h1 = model.project(model(x1, e1))
        h2 = model.project(model(x2, e2))
        loss_vec, stats = nce_per_node(h1, h2, args.temperature)
        loss = loss_vec.mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
        neg_vars.append(stats["negative_similarity_variance"])
    model.eval()
    with torch.no_grad():
        z = model(data.x, data.edge_index)
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "final_negative_similarity_variance": neg_vars[-1],
        "mean_negative_similarity_variance": float(np.mean(neg_vars)),
        "elapsed_sec": float(time.perf_counter() - start),
    }


def train_simple_feature(args: argparse.Namespace, data: Any, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = FeatureContrastiveModel(data.x.size(1), args.hidden_dim, args.out_dim, args.proj_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses = []
    neg_vars = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        x1 = drop_features(data.x, args.drop_feat_1)
        x2 = drop_features(data.x, args.drop_feat_2)
        h1 = model.project(model(x1))
        h2 = model.project(model(x2))
        loss_vec, stats = nce_per_node(h1, h2, args.temperature)
        loss = loss_vec.mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
        neg_vars.append(stats["negative_similarity_variance"])
    model.eval()
    with torch.no_grad():
        z = model(data.x)
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "final_negative_similarity_variance": neg_vars[-1],
        "mean_negative_similarity_variance": float(np.mean(neg_vars)),
        "elapsed_sec": float(time.perf_counter() - start),
    }


def train_two_branch(args: argparse.Namespace, data: Any, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = GateMixModel(
        data.x.size(1),
        args.hidden_dim,
        args.out_dim,
        args.proj_dim,
        args.dropout,
        args.num_prototypes,
        args.gate_hidden,
        args.seed + args.split_id * 1000,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    static_feats = static_gate_features(data.x, data.edge_index, data.num_nodes)
    losses = []
    gate_stats: Dict[str, float] = {}
    neg_vars = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        e1, _ = dropout_edge(data.edge_index, p=args.drop_edge_1, force_undirected=True, training=True)
        e2, _ = dropout_edge(data.edge_index, p=args.drop_edge_2, force_undirected=True, training=True)
        x1 = drop_features(data.x, args.drop_feat_1)
        x2 = drop_features(data.x, args.drop_feat_2)
        zx1 = model.encode_feature(x1)
        zx2 = model.encode_feature(x2)
        zg1 = model.encode_graph(x1, e1)
        zg2 = model.encode_graph(x2, e2)

        x_loss_vec, x_stats = nce_per_node(model.project_x(zx1), model.project_x(zx2), args.temperature)
        g_loss_vec, g_stats = nce_per_node(model.project_g(zg1), model.project_g(zg2), args.temperature)
        loss = x_loss_vec.mean()

        if args.variant == "concat":
            loss = loss + g_loss_vec.mean()
            loss = loss + args.lambda_xg * agreement_loss(model.project_x(zx1), model.project_g(zg1).detach(), None)
            z_final_1 = torch.cat([zx1, zg1], dim=1)
            gate_stats = {"gate_mean": None, "gate_std": None, "gate_min": None, "gate_max": None}
        else:
            gate, gate_stats = gate_values(
                model,
                static_feats,
                zx1,
                zx2,
                zg1,
                zg2,
                args.variant,
                args.proto_temperature,
            )
            loss = loss + weighted_mean(g_loss_vec, gate)
            mix1 = mix_embeddings(zx1, zg1, gate)
            mix2 = mix_embeddings(zx2, zg2, gate)
            loss = loss + args.lambda_xg * agreement_loss(model.project_x(zx1).detach(), model.project_g(zg1), gate)
            loss = loss + args.lambda_nc * variance_regularizer(mix1)
            if args.variant == "gatemix":
                loss = loss + args.lambda_gate * (gate.mean() - args.gate_prior).pow(2)
            z_final_1 = mix1
            if args.variant in {"gatemix", "global_mix"}:
                loss = loss + 0.25 * weighted_mean(nce_per_node(model.project_mix(mix1), model.project_mix(mix2), args.temperature)[0], None)

        loss.backward()
        opt.step()
        with torch.no_grad():
            model.update_prototypes((zg1 + zg2) * 0.5, args.proto_momentum)
        losses.append(float(loss.detach().item()))
        neg_vars.append(0.5 * (x_stats["negative_similarity_variance"] + g_stats["negative_similarity_variance"]))

    model.eval()
    with torch.no_grad():
        zx = model.encode_feature(data.x)
        zg = model.encode_graph(data.x, data.edge_index)
        if args.variant == "concat":
            z = torch.cat([zx, zg], dim=1)
            gate_stats = {"gate_mean": None, "gate_std": None, "gate_min": None, "gate_max": None}
        else:
            gate, gate_stats = gate_values(model, static_feats, zx, zx, zg, zg, args.variant, args.proto_temperature)
            z = mix_embeddings(zx, zg, gate)
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "final_negative_similarity_variance": neg_vars[-1],
        "mean_negative_similarity_variance": float(np.mean(neg_vars)),
        "elapsed_sec": float(time.perf_counter() - start),
        **gate_stats,
    }


def train_variant(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed + args.split_id * 1000)
    device = choose_device(args.device)
    data = load_dataset(args.dataset)
    train_mask, val_mask, test_mask = load_split(data, args.dataset, args.split_id, args.seed)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data = data.to(device)

    if args.variant in {"base_grace", "graph_only"}:
        z, train_stats = train_simple_graph(args, data, device)
    elif args.variant == "feature_only":
        z, train_stats = train_simple_feature(args, data, device)
    elif args.variant in {"concat", "global_mix", "gatemix"}:
        z, train_stats = train_two_branch(args, data, device)
    else:
        raise ValueError(f"Unsupported variant: {args.variant}")

    eval_metrics = linear_eval(z, data.y, data.train_mask, data.val_mask, data.test_mask)
    diag = embedding_diagnostics(
        z.detach(),
        data.y,
        torch.empty((2, 0), dtype=torch.long, device=device),
        args.diagnostic_k,
        args.diagnostic_pair_sample,
        args.diagnostic_edge_sample,
        args.seed + args.epochs + 1,
    )
    return {
        "mode": "train",
        "run_id": args.run_id,
        "dataset": args.dataset,
        "variant": args.variant,
        "split_id": args.split_id,
        "seed": args.seed,
        "epochs": args.epochs,
        "device": str(device),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "num_classes": int(data.y.max().item() + 1),
        "hidden_dim": args.hidden_dim,
        "out_dim": args.out_dim,
        "proj_dim": args.proj_dim,
        "temperature": args.temperature,
        "lambda_gate": args.lambda_gate,
        "lambda_xg": args.lambda_xg,
        "lambda_nc": args.lambda_nc,
        "gate_prior": args.gate_prior,
        "uses_ground_truth_labels_for_eval": True,
        **train_stats,
        **eval_metrics,
        **{f"final_{k}": v for k, v in diag.items()},
    }


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["data_sanity", "train"], required=True)
    parser.add_argument("--run_id", default="manual")
    parser.add_argument("--dataset", default="cora")
    parser.add_argument("--variant", choices=["base_grace", "feature_only", "graph_only", "concat", "global_mix", "gatemix"], default="base_grace")
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--out_dim", type=int, default=128)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--drop_edge_1", type=float, default=0.2)
    parser.add_argument("--drop_edge_2", type=float, default=0.3)
    parser.add_argument("--drop_feat_1", type=float, default=0.2)
    parser.add_argument("--drop_feat_2", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--lambda_gate", type=float, default=0.05)
    parser.add_argument("--lambda_xg", type=float, default=0.05)
    parser.add_argument("--lambda_nc", type=float, default=0.02)
    parser.add_argument("--gate_prior", type=float, default=0.5)
    parser.add_argument("--gate_hidden", type=int, default=0)
    parser.add_argument("--num_prototypes", type=int, default=16)
    parser.add_argument("--proto_temperature", type=float, default=0.2)
    parser.add_argument("--proto_momentum", type=float, default=0.9)
    parser.add_argument("--diagnostic_k", type=int, default=10)
    parser.add_argument("--diagnostic_pair_sample", type=int, default=20000)
    parser.add_argument("--diagnostic_edge_sample", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "data_sanity":
        result = data_sanity(args.dataset, args.split_id, args.seed)
        result["mode"] = "data_sanity"
        result["run_id"] = args.run_id
        result["uses_ground_truth_labels_for_eval"] = True
    else:
        result = train_variant(args)
    result.setdefault("run_id", args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output is not None:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
