#!/usr/bin/env python3
"""RawSafe TRAIL-SSL Gate 0 pilot.

Accuracy-first pilot for frozen embeddings + logistic regression. Reuses the
existing GSC/GateMix loaders and ACR linear evaluator so split/eval semantics
stay comparable with earlier Gate 0 runs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from gsc_gcl_pilot import data_sanity, load_dataset, load_split, set_seed  # noqa: E402
from acr_gcl_pilot import linear_eval, normalize, sparse_norm_adj  # noqa: E402


NO_TRAIN_VARIANTS = {
    "raw_x",
    "prop_x1",
    "sign_x012",
    "trail_x0_4",
    "trail_plus_diff",
    "raw_plus_trail_diff",
}
LEARNED_VARIANTS = {"raw_mae", "graphmae_lite", "learned_prop_coeff", "rawsafe_trail"}
ALL_VARIANTS = sorted(NO_TRAIN_VARIANTS | LEARNED_VARIANTS)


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


@torch.no_grad()
def diffusion_trajectory(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    steps: int,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    adj = sparse_norm_adj(edge_index, num_nodes, device)
    xs = [x.float()]
    for _ in range(steps):
        xs.append(torch.sparse.mm(adj, xs[-1]).float())
    responses = [normalize(xs[i] - xs[0]) for i in range(1, steps + 1)]
    diffs = [normalize(xs[i] - xs[i - 1]) for i in range(1, steps + 1)]
    return xs, responses, diffs


def direct_embedding(variant: str, xs: List[torch.Tensor], responses: List[torch.Tensor], diffs: List[torch.Tensor]) -> torch.Tensor:
    norm_xs = [normalize(block) for block in xs]
    if variant == "raw_x":
        return norm_xs[0]
    if variant == "prop_x1":
        return norm_xs[1]
    if variant == "sign_x012":
        return torch.cat(norm_xs[:3], dim=1)
    if variant == "trail_x0_4":
        return torch.cat(norm_xs, dim=1)
    if variant == "trail_plus_diff":
        return torch.cat(norm_xs + diffs, dim=1)
    if variant == "raw_plus_trail_diff":
        return torch.cat([norm_xs[0]] + responses + diffs, dim=1)
    raise ValueError(f"Unsupported direct variant: {variant}")


def fixed_random_project(x: torch.Tensor, out_dim: int, seed: int) -> Tuple[torch.Tensor, int, bool]:
    if out_dim <= 0 or x.size(1) <= out_dim:
        return x, int(x.size(1)), False
    gen = torch.Generator(device=x.device).manual_seed(seed)
    proj = torch.randn((x.size(1), out_dim), generator=gen, device=x.device, dtype=x.dtype)
    proj = proj / math.sqrt(float(out_dim))
    return x @ proj, out_dim, True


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
    n = max(z.size(0) - 1, 1)
    cov = (z.t() @ z) / float(n)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / float(z.size(1))


def layer_norm(z: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(z, (z.size(1),))


def branch_stats(z: torch.Tensor, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_dim": int(z.size(1)),
        f"{prefix}_var_mean": float(z.detach().var(dim=0, unbiased=False).mean().item()),
        f"{prefix}_l2_mean": float(z.detach().norm(dim=1).mean().item()),
    }


class MLP(nn.Module):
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


class RawMAE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.encoder = MLP(in_dim, hidden_dim, out_dim, dropout)
        self.decoder = nn.Sequential(nn.Linear(out_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, in_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return z, self.decoder(z)


class GraphMAELite(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.decoder = nn.Sequential(nn.Linear(out_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, in_dim))
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, edge_index)
        return z, self.decoder(z)


class LearnedPropCoeffAE(nn.Module):
    def __init__(self, in_dim: int, num_steps: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.alpha_logits = nn.Parameter(torch.zeros(num_steps + 1))
        self.encoder = MLP(in_dim, hidden_dim, out_dim, dropout)
        self.decoder = nn.Sequential(nn.Linear(out_dim, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, in_dim))

    def mix(self, xs: List[torch.Tensor]) -> torch.Tensor:
        weights = torch.softmax(self.alpha_logits, dim=0)
        out = xs[0] * weights[0]
        for i in range(1, len(xs)):
            out = out + xs[i] * weights[i]
        return out

    def forward(self, xs: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mixed = self.mix(xs)
        z = self.encoder(mixed)
        return z, self.decoder(z), torch.softmax(self.alpha_logits, dim=0)


class RawSafeTrailAE(nn.Module):
    def __init__(
        self,
        raw_dim: int,
        trail_dim: int,
        hidden_dim: int,
        h_raw: int,
        h_trail: int,
        order_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.raw_encoder = MLP(raw_dim, hidden_dim, h_raw, dropout)
        self.trail_encoder = MLP(trail_dim, hidden_dim, h_trail, dropout)
        self.raw_decoder = nn.Sequential(nn.Linear(h_raw, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, raw_dim))
        self.trail_decoder = nn.Sequential(nn.Linear(h_trail, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, trail_dim))
        self.order_decoder = nn.Sequential(nn.Linear(h_trail, hidden_dim), nn.ELU(), nn.Linear(hidden_dim, order_dim))

    def encode(self, raw_x: torch.Tensor, trail_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.raw_encoder(raw_x), self.trail_encoder(trail_x)

    def forward(self, raw_x: torch.Tensor, trail_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_raw, h_trail = self.encode(raw_x, trail_x)
        return h_raw, h_trail, self.raw_decoder(h_raw), self.trail_decoder(h_trail), self.order_decoder(h_trail)


def make_order_targets(blocks: List[torch.Tensor]) -> torch.Tensor:
    energies = [block.detach().pow(2).mean(dim=1).sqrt() for block in blocks]
    target = torch.stack(energies, dim=1)
    return target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)


def train_raw_mae(args: argparse.Namespace, data: Any, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = RawMAE(data.x.size(1), args.hidden_dim, args.final_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        mask = element_mask(data.x, args.mask_rate)
        z, pred = model(apply_mask(data.x, mask))
        loss = masked_mse(pred, data.x, mask)
        loss = loss + args.lambda_var * variance_regularizer(z) + args.lambda_cov * covariance_regularizer(z)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z = layer_norm(model.encode(data.x))
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "elapsed_sec": float(time.perf_counter() - start),
        **branch_stats(z, "z"),
    }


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
        loss = masked_mse(pred, data.x, mask)
        loss = loss + args.lambda_var * variance_regularizer(z) + args.lambda_cov * covariance_regularizer(z)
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
        **branch_stats(z, "z"),
    }


def train_learned_prop_coeff(
    args: argparse.Namespace,
    data: Any,
    xs: List[torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model = LearnedPropCoeffAE(data.x.size(1), args.trail_steps, args.hidden_dim, args.final_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        z, pred, coeff = model(xs)
        loss = F.mse_loss(pred, xs[0])
        loss = loss + args.lambda_var * variance_regularizer(z) + args.lambda_cov * covariance_regularizer(z)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z, _, coeff = model(xs)
        z = layer_norm(z)
    coeff_list = [float(x) for x in coeff.detach().cpu().tolist()]
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "elapsed_sec": float(time.perf_counter() - start),
        "prop_coefficients": coeff_list,
        "prop_coeff_entropy": float(-(coeff * coeff.clamp_min(1e-12).log()).sum().detach().item()),
        **branch_stats(z, "z"),
    }


def train_rawsafe_trail(
    args: argparse.Namespace,
    data: Any,
    responses: List[torch.Tensor],
    diffs: List[torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    raw_target = data.x
    full_trail = torch.cat(responses + diffs, dim=1)
    projection_seed = args.seed + args.split_id * 1000 + 31415
    trail_target, trail_dim, projected = fixed_random_project(
        full_trail,
        args.trail_project_dim,
        projection_seed,
    )
    order_target = make_order_targets(responses + diffs)
    model = RawSafeTrailAE(
        raw_dim=raw_target.size(1),
        trail_dim=trail_target.size(1),
        hidden_dim=args.hidden_dim,
        h_raw=args.h_raw,
        h_trail=args.h_trail,
        order_dim=order_target.size(1),
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    raw_losses: List[float] = []
    trail_losses: List[float] = []
    order_losses: List[float] = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        raw_mask = element_mask(raw_target, args.mask_rate)
        trail_mask = element_mask(trail_target, args.trail_mask_rate)
        h_raw, h_trail, raw_pred, trail_pred, order_pred = model(
            apply_mask(raw_target, raw_mask),
            apply_mask(trail_target, trail_mask),
        )
        z = torch.cat([layer_norm(h_raw), layer_norm(h_trail)], dim=1)
        raw_loss = masked_mse(raw_pred, raw_target, raw_mask)
        trail_loss = masked_mse(trail_pred, trail_target, trail_mask)
        order_loss = F.mse_loss(torch.softmax(order_pred, dim=1), order_target)
        loss = raw_loss + args.lambda_trail * trail_loss + args.lambda_order * order_loss
        loss = loss + args.lambda_var * variance_regularizer(z) + args.lambda_cov * covariance_regularizer(z)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().item()))
        raw_losses.append(float(raw_loss.detach().item()))
        trail_losses.append(float(trail_loss.detach().item()))
        order_losses.append(float(order_loss.detach().item()))
    model.eval()
    with torch.no_grad():
        h_raw, h_trail = model.encode(raw_target, trail_target)
        h_raw_ln = layer_norm(h_raw)
        h_trail_ln = layer_norm(h_trail)
        z = torch.cat([h_raw_ln, h_trail_ln], dim=1)
    raw_eval = linear_eval(h_raw_ln, data.y, data.train_mask, data.val_mask, data.test_mask)
    trail_eval = linear_eval(h_trail_ln, data.y, data.train_mask, data.val_mask, data.test_mask)
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "final_raw_recon_loss": raw_losses[-1],
        "final_trail_recon_loss": trail_losses[-1],
        "final_order_loss": order_losses[-1],
        "elapsed_sec": float(time.perf_counter() - start),
        "h_raw_dim": args.h_raw,
        "h_trail_dim": args.h_trail,
        "trail_full_input_dim": int(full_trail.size(1)),
        "trail_model_input_dim": int(trail_dim),
        "trail_project_dim_arg": int(args.trail_project_dim),
        "trail_projection_kind": "fixed_random_gaussian" if projected else "identity",
        "trail_projection_seed": int(projection_seed),
        "trail_target_semantics": "projected_normalized_response_and_difference" if projected else "normalized_response_and_difference",
        "uses_fixed_random_response_projection": bool(projected),
        "h_raw_only_val_acc": raw_eval["val_acc"],
        "h_raw_only_test_acc": raw_eval["test_acc"],
        "h_raw_only_test_macro_f1": raw_eval["test_macro_f1"],
        "h_trail_only_val_acc": trail_eval["val_acc"],
        "h_trail_only_test_acc": trail_eval["test_acc"],
        "h_trail_only_test_macro_f1": trail_eval["test_macro_f1"],
        **branch_stats(h_raw_ln, "h_raw"),
        **branch_stats(h_trail_ln, "h_trail"),
        **branch_stats(z, "z"),
    }


def run_variant(args: argparse.Namespace) -> Dict[str, Any]:
    reset_seed(args.seed + args.split_id * 1000)
    device = choose_device(args.device)
    data = load_dataset(args.dataset)
    train_mask, val_mask, test_mask = load_split(data, args.dataset, args.split_id, args.seed)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data = data.to(device)
    xs, responses, diffs = diffusion_trajectory(data.x, data.edge_index, data.num_nodes, args.trail_steps, device)

    start = time.perf_counter()
    train_stats: Dict[str, Any]
    if args.variant in NO_TRAIN_VARIANTS:
        z = direct_embedding(args.variant, xs, responses, diffs)
        train_stats = {
            "final_loss": None,
            "min_loss": None,
            "elapsed_sec": float(time.perf_counter() - start),
            "control_family": "direct_no_training",
            "direct_control_block_normalization": "row_l2_per_Xk_block",
            **branch_stats(z, "z"),
        }
    elif args.variant == "raw_mae":
        z, train_stats = train_raw_mae(args, data, device)
    elif args.variant == "graphmae_lite":
        z, train_stats = train_graphmae_lite(args, data, device)
    elif args.variant == "learned_prop_coeff":
        z, train_stats = train_learned_prop_coeff(args, data, xs, device)
    elif args.variant == "rawsafe_trail":
        z, train_stats = train_rawsafe_trail(args, data, responses, diffs, device)
    else:
        raise ValueError(f"Unsupported variant: {args.variant}")

    eval_metrics = linear_eval(z, data.y, data.train_mask, data.val_mask, data.test_mask)
    return {
        "mode": "train",
        "run_id": args.run_id,
        "dataset": args.dataset,
        "variant": args.variant,
        "split_id": args.split_id,
        "seed": args.seed,
        "epochs": 0 if args.variant in NO_TRAIN_VARIANTS else args.epochs,
        "device": str(device),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "num_classes": int(data.y.max().item() + 1),
        "embedding_dim": int(z.size(1)),
        "trajectory_semantics": "X_k=P^kX; R_k=normalize(X_k-X_0); D_k=normalize(X_k-X_{k-1})",
        "trail_steps": args.trail_steps,
        "hidden_dim": args.hidden_dim,
        "final_dim": args.final_dim,
        "h_raw": args.h_raw,
        "h_trail": args.h_trail,
        "mask_rate": args.mask_rate,
        "trail_mask_rate": args.trail_mask_rate,
        "lambda_trail": args.lambda_trail,
        "lambda_order": args.lambda_order,
        "lambda_var": args.lambda_var,
        "lambda_cov": args.lambda_cov,
        "uses_ground_truth_labels_for_eval": True,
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
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--trail_steps", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--final_dim", type=int, default=192)
    parser.add_argument("--h_raw", type=int, default=128)
    parser.add_argument("--h_trail", type=int, default=64)
    parser.add_argument("--trail_project_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--mask_rate", type=float, default=0.3)
    parser.add_argument("--trail_mask_rate", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--lambda_trail", type=float, default=1.0)
    parser.add_argument("--lambda_order", type=float, default=0.1)
    parser.add_argument("--lambda_var", type=float, default=0.01)
    parser.add_argument("--lambda_cov", type=float, default=0.001)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "data_sanity":
        result = data_sanity(args.dataset, args.split_id, args.seed)
        result["run_id"] = args.run_id
        result["mode"] = "data_sanity"
        result["uses_ground_truth_labels_for_eval"] = True
    else:
        result = run_variant(args)
    result.setdefault("run_id", args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output is not None:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
