#!/usr/bin/env python3
"""ProbeSketch-SSL Gate0 pilot.

This script runs one dataset/split/variant cell and writes a single JSON
result. Representation training never reads ground-truth labels; labels are
used only by the frozen logistic-regression evaluator.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GSC_DIR = PROJECT_ROOT / "experiments" / "gsc_gcl"
ACR_DIR = PROJECT_ROOT / "experiments" / "acr_gcl"
ELPA_DIR = PROJECT_ROOT / "experiments" / "elpa_gssl"
sys.path.insert(0, str(GSC_DIR))
sys.path.insert(0, str(ACR_DIR))
sys.path.insert(0, str(ELPA_DIR))

from gsc_gcl_pilot import data_sanity, load_dataset, load_split  # noqa: E402
from acr_gcl_pilot import normalize, sparse_norm_adj  # noqa: E402
from elpa_gssl_pilot import train_bgrl_lite, train_grace_lite, train_graphmae_lite  # noqa: E402


NO_TRAIN_VARIANTS = {
    "raw_x_lr",
    "basis_concat_lr",
    "basis_pca_256_lr",
    "basis_pca_512_lr",
    "basis_random_proj_256_lr",
    "best_single_basis_block_lr",
}
AE_VARIANTS = {"basis_autoencoder_256_lr"}
SSL_CONTROL_VARIANTS = {"grace_lite", "bgrl_lite", "graphmae_lite"}
PROBESKETCH_VARIANTS = {
    "probesketch_probe_only",
    "probesketch_rank_only",
    "probesketch_no_vicreg",
    "probesketch_dim128",
    "probesketch_dim256",
    "probesketch_full",
}
ALL_VARIANTS = sorted(NO_TRAIN_VARIANTS | AE_VARIANTS | SSL_CONTROL_VARIANTS | PROBESKETCH_VARIANTS)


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


def dense_standardize(x: torch.Tensor) -> torch.Tensor:
    arr = x.detach().cpu().numpy().astype(np.float32)
    arr = StandardScaler(with_mean=True, with_std=True).fit_transform(arr)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(arr).float()


def layer_norm(z: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(z, (z.size(1),))


def branch_stats(z: torch.Tensor, prefix: str) -> Dict[str, float]:
    zd = z.detach()
    return {
        f"{prefix}_dim": int(zd.size(1)),
        f"{prefix}_var_mean": float(zd.var(dim=0, unbiased=False).mean().item()),
        f"{prefix}_l2_mean": float(zd.norm(dim=1).mean().item()),
    }


def linear_eval(
    z: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
) -> Dict[str, float]:
    x_np = z.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()
    train_np = train_mask.cpu().numpy().astype(bool)
    val_np = val_mask.cpu().numpy().astype(bool)
    test_np = test_mask.cpu().numpy().astype(bool)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(x_np[train_np], y_np[train_np])
    train_pred = clf.predict(x_np[train_np])
    val_pred = clf.predict(x_np[val_np])
    test_pred = clf.predict(x_np[test_np])
    return {
        "train_acc": float(accuracy_score(y_np[train_np], train_pred)),
        "val_acc": float(accuracy_score(y_np[val_np], val_pred)),
        "test_acc": float(accuracy_score(y_np[test_np], test_pred)),
        "test_macro_f1": float(f1_score(y_np[test_np], test_pred, average="macro")),
    }


@torch.no_grad()
def propagate(x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, steps: int) -> torch.Tensor:
    adj = sparse_norm_adj(edge_index, num_nodes, x.device)
    out = normalize(x)
    for _ in range(steps):
        out = normalize(torch.sparse.mm(adj, out))
    return out


@torch.no_grad()
def ppr_like(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    steps: int,
    alpha: float,
) -> torch.Tensor:
    adj = sparse_norm_adj(edge_index, num_nodes, x.device)
    base = normalize(x)
    out = base
    for _ in range(steps):
        out = normalize(alpha * base + (1.0 - alpha) * torch.sparse.mm(adj, out))
    return out


def degree_features(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    deg = torch.bincount(edge_index[0].cpu(), minlength=num_nodes).float()
    feats = torch.stack(
        [
            torch.log1p(deg),
            torch.sqrt(deg.clamp_min(0.0)),
            (deg == 0).float(),
        ],
        dim=1,
    )
    return dense_standardize(feats)


def build_basis_blocks(data: Any, ppr_steps: int, ppr_alpha: float) -> Dict[str, torch.Tensor]:
    edge = data.edge_index.cpu()
    x = normalize(data.x.cpu())
    ax = propagate(x, edge, data.num_nodes, 1)
    a2x = propagate(x, edge, data.num_nodes, 2)
    pprx = ppr_like(x, edge, data.num_nodes, ppr_steps, ppr_alpha)
    residual = normalize(x - ax)
    deg = degree_features(edge, data.num_nodes)
    raw_blocks = {
        "x": x,
        "ax": ax,
        "a2x": a2x,
        "pprx": pprx,
        "x_minus_ax": residual,
        "degree": deg,
    }
    return {name: dense_standardize(block) for name, block in raw_blocks.items()}


def concat_basis(blocks: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return dense_standardize(torch.cat([blocks[name] for name in ["x", "ax", "a2x", "pprx", "x_minus_ax", "degree"]], dim=1))


def pca_features(x: torch.Tensor, out_dim: int, seed: int) -> torch.Tensor:
    arr = x.detach().cpu().numpy().astype(np.float32)
    n_components = min(int(out_dim), arr.shape[0] - 1, arr.shape[1])
    if n_components <= 0:
        return x[:, :1].clone()
    pca = PCA(n_components=n_components, whiten=True, random_state=seed, svd_solver="randomized")
    return torch.from_numpy(pca.fit_transform(arr).astype(np.float32))


def random_projection(x: torch.Tensor, out_dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device=x.device).manual_seed(seed)
    proj = torch.randn((x.size(1), int(out_dim)), generator=gen, device=x.device) / math.sqrt(float(max(x.size(1), 1)))
    return dense_standardize(x @ proj)


class BasisAutoEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.decoder = nn.Sequential(nn.Linear(out_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, in_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return z, self.decoder(z)


class ProbeSketchStudent(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, probe_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.probe_head = nn.Sequential(nn.Linear(out_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, probe_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self.probe_head(z)


def variance_regularizer(z: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(1.0 - std).mean()


def covariance_regularizer(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(dim=0, keepdim=True)
    denom = float(max(z.size(0) - 1, 1))
    cov = (z.t() @ z) / denom
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / float(max(z.size(1), 1))


def vicreg_loss(z: torch.Tensor, lambda_var: float, lambda_cov: float) -> torch.Tensor:
    return float(lambda_var) * variance_regularizer(z) + float(lambda_cov) * covariance_regularizer(z)


def train_autoencoder(args: argparse.Namespace, basis: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, Dict[str, Any]]:
    x = basis.to(device)
    model = BasisAutoEncoder(x.size(1), args.hidden_dim, 256, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    start = time.perf_counter()
    for _ in range(args.ae_epochs):
        model.train()
        opt.zero_grad()
        z, pred = model(x)
        loss = F.mse_loss(pred, x) + args.lambda_vic * vicreg_loss(layer_norm(z), args.lambda_var, args.lambda_cov)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z = layer_norm(model.encode(x)).cpu()
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "elapsed_sec": float(time.perf_counter() - start),
        "control_family": "basis_autoencoder",
        **branch_stats(z, "z"),
    }


def make_anchor_indices(num_nodes: int, num_anchors: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    k = min(int(num_anchors), int(num_nodes))
    return torch.randperm(num_nodes, generator=gen, device=device)[:k]


@torch.no_grad()
def teacher_anchor_distribution(
    blocks: Mapping[str, torch.Tensor],
    anchor_idx: torch.Tensor,
    device: torch.device,
    rank_temp: float,
    num_views: int,
    min_keep_blocks: int,
    seed: int,
) -> torch.Tensor:
    names = list(blocks.keys())
    block_tensors = {name: normalize(blocks[name].to(device)) for name in names}
    gen = torch.Generator(device=device).manual_seed(seed)
    view_sims: List[torch.Tensor] = []
    keep_floor = max(1, min(int(min_keep_blocks), len(names)))
    for _ in range(max(1, int(num_views))):
        if int(num_views) <= 1:
            keep_names = names
        else:
            mask = torch.rand((len(names),), generator=gen, device=device) >= 0.5
            if int(mask.sum().item()) < keep_floor:
                order = torch.randperm(len(names), generator=gen, device=device)[:keep_floor]
                mask = torch.zeros((len(names),), dtype=torch.bool, device=device)
                mask[order] = True
            keep_names = [name for name, keep in zip(names, mask.detach().cpu().tolist()) if keep]
        sims = [block_tensors[name] @ block_tensors[name][anchor_idx].t() for name in keep_names]
        view_sims.append(torch.stack(sims, dim=0).mean(dim=0))
    teacher_sim = torch.stack(view_sims, dim=0).mean(dim=0)
    return F.softmax(teacher_sim / max(rank_temp, 1e-6), dim=1)


@torch.no_grad()
def random_probe_targets(basis: torch.Tensor, probe_dim: int, seed: int, device: torch.device) -> torch.Tensor:
    x = basis.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    proj = torch.randn((x.size(1), int(probe_dim)), generator=gen, device=device) / math.sqrt(float(max(x.size(1), 1)))
    return dense_standardize((x @ proj).cpu()).to(device)


def variant_config(args: argparse.Namespace, variant: str) -> Tuple[int, bool, bool, bool]:
    if variant == "probesketch_dim128":
        return 128, True, True, True
    if variant == "probesketch_dim256":
        return 256, True, True, True
    if variant == "probesketch_full":
        return int(args.final_dim), True, True, True
    if variant == "probesketch_probe_only":
        return int(args.ablation_dim), True, False, False
    if variant == "probesketch_rank_only":
        return int(args.ablation_dim), False, True, False
    if variant == "probesketch_no_vicreg":
        return int(args.ablation_dim), True, True, False
    raise ValueError(f"Unsupported ProbeSketch variant: {variant}")


def train_probesketch(
    args: argparse.Namespace,
    basis: torch.Tensor,
    blocks: Mapping[str, torch.Tensor],
    variant: str,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    out_dim, use_probe, use_rank, use_vic = variant_config(args, variant)
    x = basis.to(device)
    anchor_idx = make_anchor_indices(x.size(0), args.num_anchors, args.seed + args.split_id * 1000 + 31, device)
    teacher_rank = (
        teacher_anchor_distribution(
            blocks,
            anchor_idx,
            device,
            args.rank_temp,
            args.num_blockdrop_views,
            args.min_keep_blocks,
            args.seed + args.split_id * 1000 + 43,
        )
        if use_rank
        else None
    )
    probe_targets = random_probe_targets(basis, args.probe_dim, args.seed + args.split_id * 1000 + 47, device) if use_probe else None
    model = ProbeSketchStudent(x.size(1), args.hidden_dim, out_dim, args.probe_dim, args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses: List[float] = []
    probe_losses: List[float] = []
    rank_losses: List[float] = []
    vic_losses: List[float] = []
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        opt.zero_grad()
        z = layer_norm(model.encode(x))
        parts: List[torch.Tensor] = []
        if use_probe and probe_targets is not None:
            loss_probe = F.mse_loss(model.probe(z), probe_targets)
            parts.append(args.lambda_probe * loss_probe)
            probe_losses.append(float(loss_probe.detach().item()))
        if use_rank and teacher_rank is not None:
            z_norm = normalize(z)
            student_sim = z_norm @ z_norm[anchor_idx].t()
            loss_rank = F.kl_div(
                F.log_softmax(student_sim / max(args.rank_temp, 1e-6), dim=1),
                teacher_rank,
                reduction="batchmean",
            )
            parts.append(args.lambda_rank * loss_rank)
            rank_losses.append(float(loss_rank.detach().item()))
        if use_vic:
            loss_vic = vicreg_loss(z, args.lambda_var, args.lambda_cov)
            parts.append(args.lambda_vic * loss_vic)
            vic_losses.append(float(loss_vic.detach().item()))
        if not parts:
            raise RuntimeError(f"Variant {variant} has no active loss.")
        loss = torch.stack(parts).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        losses.append(float(loss.detach().item()))
    model.eval()
    with torch.no_grad():
        z = layer_norm(model.encode(x)).cpu()
    return z, {
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "elapsed_sec": float(time.perf_counter() - start),
        "use_probe_loss": bool(use_probe),
        "use_rank_loss": bool(use_rank),
        "use_vicreg": bool(use_vic),
        "num_anchors": int(anchor_idx.numel()),
        "rank_target": "block_dropout_consensus_anchor_distribution" if use_rank else None,
        "num_blockdrop_views": int(args.num_blockdrop_views) if use_rank else 0,
        "min_keep_blocks": int(args.min_keep_blocks) if use_rank else 0,
        "probe_dim": int(args.probe_dim),
        "rank_temp": float(args.rank_temp),
        "probe_loss_last": float(probe_losses[-1]) if probe_losses else None,
        "rank_loss_last": float(rank_losses[-1]) if rank_losses else None,
        "vic_loss_last": float(vic_losses[-1]) if vic_losses else None,
        **branch_stats(z, "z"),
    }


def evaluate_best_single_block(
    blocks: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    block_rows: List[Dict[str, Any]] = []
    best_name = None
    best_val = -1.0
    best_z = None
    best_metrics: Dict[str, Any] = {}
    for name, z in blocks.items():
        metrics = linear_eval(z, y, train_mask, val_mask, test_mask)
        row = {"block": name, **metrics, "dim": int(z.size(1))}
        block_rows.append(row)
        if float(metrics["val_acc"]) > best_val:
            best_val = float(metrics["val_acc"])
            best_name = name
            best_z = z
            best_metrics = metrics
    assert best_z is not None and best_name is not None
    return best_z, {
        "selected_block_by_val": best_name,
        "single_block_rows": block_rows,
        "selection_metric": "val_acc",
        "control_family": "best_single_basis_block",
        **best_metrics,
        **branch_stats(best_z, "z"),
    }


def embedding_for_variant(
    args: argparse.Namespace,
    variant: str,
    data: Any,
    basis: torch.Tensor,
    blocks: Mapping[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    start = time.perf_counter()
    if variant == "raw_x_lr":
        z = normalize(data.x.cpu())
        return z, {"control_family": "direct_raw", "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}
    if variant == "basis_concat_lr":
        z = basis
        return z, {"control_family": "basis_concat", "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}
    if variant == "basis_pca_256_lr":
        z = pca_features(basis, 256, args.seed + args.split_id * 1000 + 101)
        return z, {"control_family": "basis_pca", "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}
    if variant == "basis_pca_512_lr":
        z = pca_features(basis, 512, args.seed + args.split_id * 1000 + 103)
        return z, {"control_family": "basis_pca", "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}
    if variant == "basis_random_proj_256_lr":
        z = random_projection(basis, 256, args.seed + args.split_id * 1000 + 107)
        return z, {"control_family": "basis_random_projection", "elapsed_sec": float(time.perf_counter() - start), **branch_stats(z, "z")}
    if variant == "basis_autoencoder_256_lr":
        return train_autoencoder(args, basis, device)
    if variant in PROBESKETCH_VARIANTS:
        return train_probesketch(args, basis, blocks, variant, device)
    if variant in SSL_CONTROL_VARIANTS:
        ssl_data = SimpleNamespace(x=data.x.to(device), edge_index=data.edge_index.to(device), num_nodes=data.num_nodes)
        if variant == "grace_lite":
            z, stats = train_grace_lite(args, ssl_data, device)
        elif variant == "bgrl_lite":
            z, stats = train_bgrl_lite(args, ssl_data, device)
        else:
            z, stats = train_graphmae_lite(args, ssl_data, device)
        return z.cpu(), {"control_family": "ssl_lite", **stats}
    raise ValueError(f"Unsupported variant: {variant}")


def run_variant(args: argparse.Namespace) -> Dict[str, Any]:
    reset_seed(args.seed + args.split_id * 1000)
    device = choose_device(args.device)
    labeled_data = load_dataset(args.dataset)
    data = labeled_data
    train_mask, val_mask, test_mask = load_split(labeled_data, args.dataset, args.split_id, args.seed)
    blocks = build_basis_blocks(data, args.ppr_steps, args.ppr_alpha)
    basis = concat_basis(blocks)
    if args.variant == "best_single_basis_block_lr":
        z, train_stats = evaluate_best_single_block(blocks, labeled_data.y.cpu(), train_mask.cpu(), val_mask.cpu(), test_mask.cpu())
        eval_metrics = {
            "val_acc": train_stats.pop("val_acc"),
            "test_acc": train_stats.pop("test_acc"),
            "test_macro_f1": train_stats.pop("test_macro_f1"),
        }
    else:
        z, train_stats = embedding_for_variant(args, args.variant, data, basis, blocks, device)
        eval_metrics = linear_eval(z, labeled_data.y.cpu(), train_mask.cpu(), val_mask.cpu(), test_mask.cpu())
    nan_detected = bool(torch.isnan(z).any().item() or torch.isinf(z).any().item())
    return {
        "mode": "train",
        "run_id": args.run_id,
        "dataset": args.dataset,
        "variant": args.variant,
        "split_id": int(args.split_id),
        "seed": int(args.seed),
        "epochs": 0 if args.variant in NO_TRAIN_VARIANTS else int(args.ae_epochs if args.variant in AE_VARIANTS else args.epochs),
        "device": str(device),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "basis_dim": int(basis.size(1)),
        "num_classes": int(labeled_data.y.max().item() + 1),
        "embedding_dim": int(z.size(1)),
        "method": "ProbeSketch-SSL",
        "variant_family": "baseline" if args.variant not in PROBESKETCH_VARIANTS else "probesketch",
        "uses_ground_truth_labels_for_eval": True,
        "uses_labels_for_training": False,
        "uses_labels_for_model_selection": bool(args.variant == "best_single_basis_block_lr"),
        "true_label_usage": (
            "final logistic-regression evaluation plus validation selection for oracle single-block baseline"
            if args.variant == "best_single_basis_block_lr"
            else "final frozen logistic-regression evaluation only"
        ),
        "basis_preprocessing": "row-normalized graph propagations with per-block dense standardization; AX/A^2X/PPRX are normalized signal bases, not raw matrix powers",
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
    parser.add_argument("--variant", choices=ALL_VARIANTS, default="raw_x_lr")
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--ae_epochs", type=int, default=40)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--final_dim", type=int, default=512)
    parser.add_argument("--ablation_dim", type=int, default=512)
    parser.add_argument("--proj_dim", type=int, default=256)
    parser.add_argument("--probe_dim", type=int, default=256)
    parser.add_argument("--num_anchors", type=int, default=256)
    parser.add_argument("--num_blockdrop_views", type=int, default=8)
    parser.add_argument("--min_keep_blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--ppr_steps", type=int, default=8)
    parser.add_argument("--ppr_alpha", type=float, default=0.2)
    parser.add_argument("--lambda_probe", type=float, default=1.0)
    parser.add_argument("--lambda_rank", type=float, default=1.0)
    parser.add_argument("--lambda_vic", type=float, default=0.1)
    parser.add_argument("--lambda_var", type=float, default=1.0)
    parser.add_argument("--lambda_cov", type=float, default=0.04)
    parser.add_argument("--rank_temp", type=float, default=0.2)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--feature_drop", type=float, default=0.2)
    parser.add_argument("--edge_drop", type=float, default=0.2)
    parser.add_argument("--mask_rate", type=float, default=0.3)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--ema_momentum", type=float, default=0.99)
    parser.add_argument("--beta", type=float, default=1.0)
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
