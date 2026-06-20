#!/usr/bin/env python3
"""No-training sanity probes for post-BPMC idea discovery.

This is not a final method implementation. It checks whether higher-order
ego moments, raw-propagation interactions, or feature-graph sketches contain
linear-probe signal beyond the existing direct controls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GSC_DIR = PROJECT_ROOT / "experiments" / "gsc_gcl"
ACR_DIR = PROJECT_ROOT / "experiments" / "acr_gcl"
PROBESKETCH_DIR = PROJECT_ROOT / "experiments" / "probesketch_ssl"
sys.path.insert(0, str(GSC_DIR))
sys.path.insert(0, str(ACR_DIR))
sys.path.insert(0, str(PROBESKETCH_DIR))

from gsc_gcl_pilot import load_dataset, load_split  # noqa: E402
from acr_gcl_pilot import normalize, sparse_norm_adj  # noqa: E402
from probesketch_ssl_pilot import (  # noqa: E402
    build_basis_blocks,
    concat_basis,
    evaluate_best_single_block,
    linear_eval,
)


def dense_standardize(x: torch.Tensor) -> torch.Tensor:
    arr = x.detach().cpu().numpy().astype(np.float32)
    arr = StandardScaler(with_mean=True, with_std=True).fit_transform(arr)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(arr).float()


def safe_pca(x: torch.Tensor, out_dim: int, seed: int) -> torch.Tensor:
    arr = x.detach().cpu().numpy().astype(np.float32)
    n_components = min(int(out_dim), arr.shape[0] - 1, arr.shape[1])
    if n_components <= 0:
        return x[:, :1].clone()
    pca = PCA(n_components=n_components, whiten=True, random_state=seed, svd_solver="randomized")
    return torch.from_numpy(pca.fit_transform(arr).astype(np.float32))


def safe_svd(x: np.ndarray, out_dim: int, seed: int) -> np.ndarray:
    n_components = min(int(out_dim), x.shape[0] - 1, x.shape[1] - 1)
    if n_components <= 0:
        return x[:, :1].astype(np.float32)
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    return svd.fit_transform(x).astype(np.float32)


@torch.no_grad()
def propagate_raw(x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, steps: int) -> torch.Tensor:
    adj = sparse_norm_adj(edge_index, num_nodes, x.device)
    out = x.float()
    for _ in range(steps):
        out = torch.sparse.mm(adj, out)
    return out


@torch.no_grad()
def ppr_raw(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    steps: int,
    alpha: float,
) -> torch.Tensor:
    adj = sparse_norm_adj(edge_index, num_nodes, x.device)
    base = x.float()
    out = base
    for _ in range(steps):
        out = alpha * base + (1.0 - alpha) * torch.sparse.mm(adj, out)
    return out


def ego_moment_features(data: Any, args: argparse.Namespace, seed: int) -> Dict[str, torch.Tensor]:
    edge = data.edge_index.cpu()
    x = data.x.cpu().float()
    x_norm = normalize(x)
    ax = propagate_raw(x_norm, edge, data.num_nodes, 1)
    a2x = propagate_raw(x_norm, edge, data.num_nodes, 2)
    pprx = ppr_raw(x_norm, edge, data.num_nodes, args.ppr_steps, args.ppr_alpha)
    ex2 = propagate_raw(x_norm.pow(2), edge, data.num_nodes, 1)
    e2x2 = propagate_raw(x_norm.pow(2), edge, data.num_nodes, 2)
    pprx2 = ppr_raw(x_norm.pow(2), edge, data.num_nodes, args.ppr_steps, args.ppr_alpha)
    var1 = (ex2 - ax.pow(2)).clamp_min(0.0)
    var2 = (e2x2 - a2x.pow(2)).clamp_min(0.0)
    varp = (pprx2 - pprx.pow(2)).clamp_min(0.0)
    residual = x_norm - ax

    gen = torch.Generator(device=x_norm.device).manual_seed(seed + 19)
    proj = torch.randn((x_norm.size(1), args.rff_dim), generator=gen) / math.sqrt(float(max(x_norm.size(1), 1)))
    phase = 2.0 * math.pi * torch.rand((args.rff_dim,), generator=gen)
    rff = math.sqrt(2.0 / float(max(args.rff_dim, 1))) * torch.cos(x_norm @ proj + phase)
    rff_mean = propagate_raw(rff, edge, data.num_nodes, 1)

    mean_only = torch.cat([x_norm, ax, a2x, pprx, residual], dim=1)
    moment_full = torch.cat([mean_only, var1, var2, varp, rff_mean], dim=1)
    moment_no_rff = torch.cat([mean_only, var1, var2, varp], dim=1)
    moment_var_only = torch.cat([x_norm, var1, var2, varp], dim=1)
    return {
        "ego_mean_only_lr": dense_standardize(mean_only),
        "egomoment_no_rff_lr": dense_standardize(moment_no_rff),
        "egomoment_full_lr": dense_standardize(moment_full),
        "egomoment_var_only_lr": dense_standardize(moment_var_only),
    }


def cross_basis_features(blocks: Mapping[str, torch.Tensor], seed: int, out_dim: int) -> Dict[str, torch.Tensor]:
    x = blocks["x"]
    ax = blocks["ax"]
    a2x = blocks["a2x"]
    pprx = blocks["pprx"]
    residual = blocks["x_minus_ax"]
    interactions = torch.cat([x * ax, x * residual, ax * residual, ax * a2x, x * pprx], dim=1)
    return {
        "crossbasis_lr": dense_standardize(interactions),
        "crossbasis_pca_lr": dense_standardize(safe_pca(interactions, out_dim, seed + 31)),
    }


def feature_graph_features(data: Any, blocks: Mapping[str, torch.Tensor], args: argparse.Namespace, seed: int) -> Dict[str, torch.Tensor]:
    x = data.x.detach().cpu().float()
    x_np = x.numpy().astype(np.float32)
    x_np = np.nan_to_num(x_np, nan=0.0, posinf=0.0, neginf=0.0)
    ax_np = blocks["ax"].detach().cpu().numpy().astype(np.float32)

    raw_feature_emb = safe_svd(x_np.T, args.feature_svd_dim, seed + 41)
    raw_node = x_np @ raw_feature_emb

    cooc = x_np.T @ np.maximum(x_np, 0.0)
    topo_cooc = x_np.T @ ax_np
    cooc_emb = safe_svd(cooc, args.feature_svd_dim, seed + 43)
    topo_emb = safe_svd(topo_cooc, args.feature_svd_dim, seed + 47)
    cooc_node = x_np @ cooc_emb
    topo_node = x_np @ topo_emb

    return {
        "feature_svd_x_lr": dense_standardize(torch.from_numpy(raw_node)),
        "feature_cooc_lr": dense_standardize(torch.from_numpy(cooc_node)),
        "feature_topocooc_lr": dense_standardize(torch.from_numpy(topo_node)),
    }


def eval_dataset(dataset: str, args: argparse.Namespace) -> List[Dict[str, Any]]:
    data = load_dataset(dataset)
    train, val, test = load_split(data, dataset, args.split_id, args.seed)
    blocks = build_basis_blocks(data, args.ppr_steps, args.ppr_alpha)
    basis = concat_basis(blocks)
    seed = args.seed + args.split_id * 1000

    features: Dict[str, torch.Tensor] = {
        "raw_x_lr": normalize(data.x.cpu()),
        "basis_concat_lr": basis,
    }
    best_z, best_stats = evaluate_best_single_block(blocks, data.y.cpu(), train.cpu(), val.cpu(), test.cpu())
    features["best_single_basis_block_lr"] = best_z
    features.update(ego_moment_features(data, args, seed))
    features.update(cross_basis_features(blocks, seed, args.pca_dim))
    features.update(feature_graph_features(data, blocks, args, seed))

    rows: List[Dict[str, Any]] = []
    for variant, z in features.items():
        metrics = linear_eval(z, data.y.cpu(), train.cpu(), val.cpu(), test.cpu())
        row = {
            "dataset": dataset,
            "split_id": int(args.split_id),
            "seed": int(args.seed),
            "variant": variant,
            "dim": int(z.size(1)),
            "uses_ground_truth_labels_for_eval": True,
            "uses_labels_for_training": False,
            "uses_labels_for_model_selection": variant == "best_single_basis_block_lr",
            **metrics,
        }
        if variant == "best_single_basis_block_lr":
            row["selected_block_by_val"] = best_stats.get("selected_block_by_val")
        rows.append(row)
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    datasets = sorted({row["dataset"] for row in rows})
    variants = sorted({row["variant"] for row in rows})
    by_dv = {(row["dataset"], row["variant"]): float(row["test_acc"]) for row in rows}
    means = {
        variant: float(np.mean([by_dv[(dataset, variant)] for dataset in datasets]))
        for variant in variants
    }
    per_dataset_best_direct: Dict[str, float] = {}
    for dataset in datasets:
        per_dataset_best_direct[dataset] = max(
            by_dv[(dataset, "raw_x_lr")],
            by_dv[(dataset, "basis_concat_lr")],
            by_dv[(dataset, "best_single_basis_block_lr")],
        )
    deltas_vs_basis = {
        f"{dataset}:{variant}-basis_concat_lr": by_dv[(dataset, variant)] - by_dv[(dataset, "basis_concat_lr")]
        for dataset in datasets
        for variant in variants
        if variant != "basis_concat_lr"
    }
    deltas_vs_best_direct = {
        f"{dataset}:{variant}-best_direct": by_dv[(dataset, variant)] - per_dataset_best_direct[dataset]
        for dataset in datasets
        for variant in variants
        if variant not in {"raw_x_lr", "basis_concat_lr", "best_single_basis_block_lr"}
    }
    best_variant = max(means, key=means.get)
    best_candidate_variants = [v for v in variants if v not in {"raw_x_lr", "basis_concat_lr", "best_single_basis_block_lr"}]
    best_candidate = max(best_candidate_variants, key=lambda v: means[v])
    direct_macro = max(means["raw_x_lr"], means["basis_concat_lr"], means["best_single_basis_block_lr"])
    candidate_wins = {
        variant: sum(by_dv[(dataset, variant)] > per_dataset_best_direct[dataset] for dataset in datasets)
        for variant in best_candidate_variants
    }
    return {
        "variant_mean_test_acc": means,
        "best_variant_by_macro": best_variant,
        "best_candidate_by_macro": best_candidate,
        "best_candidate_delta_vs_best_direct_macro": means[best_candidate] - direct_macro,
        "candidate_dataset_wins_vs_best_direct": candidate_wins,
        "deltas_vs_basis_concat": deltas_vs_basis,
        "deltas_vs_best_direct": deltas_vs_best_direct,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "actor", "chameleon", "squirrel"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--ppr_steps", type=int, default=8)
    parser.add_argument("--ppr_alpha", type=float, default=0.2)
    parser.add_argument("--rff_dim", type=int, default=128)
    parser.add_argument("--pca_dim", type=int, default=512)
    parser.add_argument("--feature_svd_dim", type=int, default=256)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "experiments/egomoment_gcl/egomoment_sanity.json")
    args = parser.parse_args()

    all_rows: List[Dict[str, Any]] = []
    for dataset in args.datasets:
        all_rows.extend(eval_dataset(dataset, args))
    payload = {
        "note": "No-training idea-discovery sanity probe; labels used only for frozen logistic-regression evaluation.",
        "config": {
            "datasets": args.datasets,
            "seed": args.seed,
            "split_id": args.split_id,
            "ppr_steps": args.ppr_steps,
            "ppr_alpha": args.ppr_alpha,
            "rff_dim": args.rff_dim,
            "pca_dim": args.pca_dim,
            "feature_svd_dim": args.feature_svd_dim,
        },
        "rows": all_rows,
        "summary": summarize(all_rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
