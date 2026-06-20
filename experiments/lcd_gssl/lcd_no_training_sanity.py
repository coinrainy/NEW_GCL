#!/usr/bin/env python3
"""No-training sanity probe for LCD-GSSL.

This is not the final method. It checks whether the proposed latent
compatibility context has any linear-probe signal before training an encoder.
Labels are used only by the frozen logistic-regression evaluator.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GSC_DIR = PROJECT_ROOT / "experiments" / "gsc_gcl"
ACR_DIR = PROJECT_ROOT / "experiments" / "acr_gcl"
sys.path.insert(0, str(GSC_DIR))
sys.path.insert(0, str(ACR_DIR))

from gsc_gcl_pilot import load_dataset, load_split  # noqa: E402
from acr_gcl_pilot import linear_eval, normalize, sparse_norm_adj  # noqa: E402


def dense_standardize(x: torch.Tensor) -> torch.Tensor:
    arr = x.detach().cpu().numpy().astype(np.float32)
    arr = StandardScaler(with_mean=True, with_std=True).fit_transform(arr)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.from_numpy(arr).float()


@torch.no_grad()
def propagate(x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, steps: int) -> torch.Tensor:
    adj = sparse_norm_adj(edge_index, num_nodes, x.device)
    out = normalize(x)
    for _ in range(steps):
        out = normalize(torch.sparse.mm(adj, out))
    return out


@torch.no_grad()
def ppr_like(x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, steps: int = 8, alpha: float = 0.2) -> torch.Tensor:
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


def build_basis(data) -> torch.Tensor:
    x = normalize(data.x.cpu())
    ax = propagate(x, data.edge_index.cpu(), data.num_nodes, 1)
    a2x = propagate(x, data.edge_index.cpu(), data.num_nodes, 2)
    pprx = ppr_like(x, data.edge_index.cpu(), data.num_nodes)
    residual = normalize(x - ax)
    deg = degree_features(data.edge_index.cpu(), data.num_nodes)
    basis = torch.cat([x, ax, a2x, pprx, residual, deg], dim=1)
    return dense_standardize(basis)


def pca_for_blocks(basis: torch.Tensor, max_dim: int, seed: int) -> np.ndarray:
    arr = basis.numpy()
    n_components = min(max_dim, arr.shape[0] - 1, arr.shape[1])
    pca = PCA(n_components=n_components, whiten=True, random_state=seed)
    return pca.fit_transform(arr)


def one_hot(labels: np.ndarray, k: int) -> torch.Tensor:
    out = torch.zeros((labels.shape[0], k), dtype=torch.float32)
    out[torch.arange(labels.shape[0]), torch.from_numpy(labels).long()] = 1.0
    return out


def neighbor_block_distribution(edge_index: torch.Tensor, labels: np.ndarray, k: int, num_nodes: int) -> torch.Tensor:
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    counts = np.zeros((num_nodes, k), dtype=np.float32)
    np.add.at(counts, (src, labels[dst]), 1.0)
    denom = counts.sum(axis=1, keepdims=True)
    counts = counts / np.maximum(denom, 1.0)
    return torch.from_numpy(counts).float()


def compatibility_features(data, basis: torch.Tensor, k: int, pca_dim: int, seed: int) -> Dict[str, torch.Tensor]:
    block_input = pca_for_blocks(basis, pca_dim, seed)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(block_input).astype(np.int64)
    block = one_hot(labels, k)
    neigh = neighbor_block_distribution(data.edge_index.cpu(), labels, k, data.num_nodes)
    compat = torch.cat([block, neigh, block * neigh], dim=1)
    return {
        "block_onehot_lr": block,
        "compat_feature_lr": dense_standardize(compat),
    }


def eval_features(dataset: str, split_id: int, seed: int, k: int, pca_dim: int) -> List[Dict]:
    data = load_dataset(dataset)
    train, val, test = load_split(data, dataset, split_id, seed)
    basis = build_basis(data)
    feats = {
        "raw_x_lr": normalize(data.x.cpu()),
        "basis_concat_lr": basis,
    }
    feats.update(compatibility_features(data, basis, k, pca_dim, seed))
    rows = []
    for name, z in feats.items():
        metrics = linear_eval(z, data.y.cpu(), train.cpu(), val.cpu(), test.cpu())
        rows.append(
            {
                "dataset": dataset,
                "split_id": int(split_id),
                "seed": int(seed),
                "variant": name,
                "dim": int(z.size(1)),
                **metrics,
            }
        )
    return rows


def summarize(rows: List[Dict]) -> Dict:
    by_variant: Dict[str, List[float]] = {}
    by_dataset_variant: Dict[tuple, float] = {}
    for row in rows:
        by_variant.setdefault(row["variant"], []).append(float(row["test_acc"]))
        by_dataset_variant[(row["dataset"], row["variant"])] = float(row["test_acc"])
    means = {k: float(np.mean(v)) for k, v in sorted(by_variant.items())}
    deltas = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        base = by_dataset_variant[(dataset, "basis_concat_lr")]
        for variant in ["block_onehot_lr", "compat_feature_lr"]:
            deltas[f"{dataset}:{variant}-basis_concat_lr"] = by_dataset_variant[(dataset, variant)] - base
    return {"variant_mean_test_acc": means, "deltas_vs_basis_concat": deltas}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "actor", "chameleon", "squirrel"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--pca_dim", type=int, default=128)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "experiments/lcd_gssl/no_training_sanity.json")
    args = parser.parse_args()

    all_rows: List[Dict] = []
    for dataset in args.datasets:
        all_rows.extend(eval_features(dataset, args.split_id, args.seed, args.k, args.pca_dim))
    payload = {
        "note": "No-training LCD-GSSL sanity probe; labels used only for LR evaluation.",
        "config": {
            "datasets": args.datasets,
            "seed": args.seed,
            "split_id": args.split_id,
            "k": args.k,
            "pca_dim": args.pca_dim,
        },
        "rows": all_rows,
        "summary": summarize(all_rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
