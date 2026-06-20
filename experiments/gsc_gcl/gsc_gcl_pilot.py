#!/usr/bin/env python3
"""GSC-GCL Gate 0 pilot: same backbone, accuracy-first comparison."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric import datasets
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import dropout_edge, remove_self_loops, to_undirected


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACR_DIR = PROJECT_ROOT / "experiments" / "acr_gcl"
sys.path.insert(0, str(ACR_DIR))

from acr_gcl_pilot import (  # noqa: E402
    ContrastiveModel,
    drop_features,
    drop_undirected_edges,
    edge_label_consistency,
    embedding_diagnostics,
    knn_edges,
    linear_eval,
    normalize,
    sparse_norm_adj,
)


DATA_ROOT = PROJECT_ROOT / "baselines" / "EDA-GCL" / "datasets"
SPLIT_ROOT = PROJECT_ROOT / "baselines" / "dataset_splits" / "heterophily" / "geom-gcn"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def row_normalize_dense(x: torch.Tensor) -> torch.Tensor:
    denom = x.sum(dim=1, keepdim=True).clamp_min(1.0)
    return x / denom


def load_npz_dataset(name: str) -> Data:
    path = DATA_ROOT / f"{name}.npz"
    raw = np.load(path, allow_pickle=True)
    x_csr = sp.csr_matrix(
        (raw["attr_data"], raw["attr_indices"], raw["attr_indptr"]),
        shape=tuple(raw["attr_shape"]),
    )
    adj_csr = sp.csr_matrix(
        (raw["adj_data"], raw["adj_indices"], raw["adj_indptr"]),
        shape=tuple(raw["adj_shape"]),
    )
    x = row_normalize_dense(torch.from_numpy(x_csr.toarray()).float())
    y = torch.from_numpy(raw["labels"].astype(np.int64)).long()
    coo = adj_csr.tocoo()
    edge_index = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    edge_index = to_undirected(edge_index, num_nodes=x.size(0))
    edge_index, _ = remove_self_loops(edge_index)
    return Data(x=x, edge_index=edge_index, y=y)


def load_dataset(name: str) -> Data:
    name = name.lower()
    if name in {"cora", "citeseer"}:
        return load_npz_dataset(name)
    if name == "actor":
        dataset = datasets.Actor(str(DATA_ROOT / "Actor"), transform=NormalizeFeatures())
    elif name in {"chameleon", "squirrel"}:
        dataset = datasets.WikipediaNetwork(
            str(DATA_ROOT),
            name,
            geom_gcn_preprocess=True,
            transform=NormalizeFeatures(),
        )
    else:
        raise ValueError(f"Unsupported Gate 0 dataset: {name}")
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    return data


def load_split(data: Data, dataset: str, split_id: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = dataset.lower()
    if dataset in {"cora", "citeseer"}:
        labels = data.y.cpu().numpy()
        idx = np.arange(data.num_nodes)
        train_idx, rest_idx = train_test_split(
            idx,
            train_size=0.1,
            random_state=seed,
            stratify=labels,
        )
        val_idx, test_idx = train_test_split(
            rest_idx,
            train_size=(0.1 / 0.9),
            random_state=seed,
            stratify=labels[rest_idx],
        )
        train = torch.zeros(data.num_nodes, dtype=torch.bool)
        val = torch.zeros(data.num_nodes, dtype=torch.bool)
        test = torch.zeros(data.num_nodes, dtype=torch.bool)
        train[torch.from_numpy(train_idx)] = True
        val[torch.from_numpy(val_idx)] = True
        test[torch.from_numpy(test_idx)] = True
        return train, val, test

    split_path = SPLIT_ROOT / f"{dataset}_split_0.6_0.2_{split_id}.npz"
    raw = np.load(split_path)
    return (
        torch.from_numpy(raw["train_mask"].astype(bool)),
        torch.from_numpy(raw["val_mask"].astype(bool)),
        torch.from_numpy(raw["test_mask"].astype(bool)),
    )


@torch.no_grad()
def propagated_features(x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int, steps: int) -> torch.Tensor:
    adj = sparse_norm_adj(edge_index, num_nodes, x.device)
    out = normalize(x)
    for _ in range(steps):
        out = torch.sparse.mm(adj, out)
        out = normalize(out)
    return out


@torch.no_grad()
def build_reliable_negative_mask(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    k_exclude: int,
    prop_steps: int,
) -> torch.Tensor:
    raw_edges = knn_edges(normalize(x), k_exclude)
    prop_edges = knn_edges(propagated_features(x, edge_index, num_nodes, prop_steps), k_exclude)
    mask = torch.zeros((num_nodes, num_nodes), dtype=torch.bool, device=x.device)
    mask[raw_edges[0], raw_edges[1]] = True
    mask[prop_edges[0], prop_edges[1]] = True
    mask.fill_diagonal_(False)
    return mask


def row_variance(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    count = valid.sum(dim=1).clamp_min(1).float()
    masked = values.masked_fill(~valid, 0.0)
    mean = masked.sum(dim=1) / count
    centered = (values - mean[:, None]).masked_fill(~valid, 0.0)
    return (centered.pow(2).sum(dim=1) / count).mean()


def nce_loss(
    h1: torch.Tensor,
    h2: torch.Tensor,
    tau: float,
    exclude_mask: Optional[torch.Tensor],
    lambda_var: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    n = h1.size(0)
    z1 = normalize(h1)
    z2 = normalize(h2)
    sim12_raw = z1 @ z2.t()
    sim11_raw = z1 @ z1.t()
    sim21_raw = sim12_raw.t()
    sim22_raw = z2 @ z2.t()
    eye = torch.eye(n, dtype=torch.bool, device=h1.device)

    exp12 = torch.exp(sim12_raw / tau)
    exp11 = torch.exp(sim11_raw / tau).masked_fill(eye, 0.0)
    exp21 = torch.exp(sim21_raw / tau)
    exp22 = torch.exp(sim22_raw / tau).masked_fill(eye, 0.0)

    valid12 = ~eye
    valid11 = ~eye
    valid21 = ~eye
    valid22 = ~eye
    excluded_ratio = 0.0

    if exclude_mask is not None:
        safe_mask = exclude_mask.clone()
        safe_mask.fill_diagonal_(False)
        exp12 = exp12.masked_fill(safe_mask, 0.0)
        exp11 = exp11.masked_fill(safe_mask, 0.0)
        exp21 = exp21.masked_fill(safe_mask, 0.0)
        exp22 = exp22.masked_fill(safe_mask, 0.0)
        valid12 = valid12 & ~safe_mask
        valid11 = valid11 & ~safe_mask
        valid21 = valid21 & ~safe_mask
        valid22 = valid22 & ~safe_mask
        excluded_ratio = float(safe_mask.float().mean().item())

    denom1 = (exp12.sum(dim=1) + exp11.sum(dim=1)).clamp_min(1e-12)
    denom2 = (exp21.sum(dim=1) + exp22.sum(dim=1)).clamp_min(1e-12)
    loss1 = -torch.log(exp12.diag() / denom1)
    loss2 = -torch.log(exp21.diag() / denom2)
    loss = 0.5 * (loss1.mean() + loss2.mean())

    neg_var = 0.25 * (
        row_variance(sim12_raw, valid12)
        + row_variance(sim11_raw, valid11)
        + row_variance(sim21_raw, valid21)
        + row_variance(sim22_raw, valid22)
    )
    if lambda_var > 0:
        loss = loss + lambda_var * neg_var

    return loss, {
        "negative_similarity_variance": float(neg_var.detach().item()),
        "excluded_negative_ratio": excluded_ratio,
    }


def data_sanity(dataset: str, split_id: int, seed: int) -> Dict[str, Any]:
    data = load_dataset(dataset)
    train, val, test = load_split(data, dataset, split_id, seed)
    return {
        "mode": "data_sanity",
        "dataset": dataset,
        "split_id": split_id,
        "seed": seed,
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "num_classes": int(data.y.max().item() + 1),
        "train_size": int(train.sum().item()),
        "val_size": int(val.sum().item()),
        "test_size": int(test.sum().item()),
        "uses_ground_truth_labels_for_eval": True,
    }


def train_variant(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed + args.split_id * 1000)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    data = load_dataset(args.dataset)
    data.edge_index = drop_undirected_edges(data.edge_index, args.edge_drop, data.num_nodes, args.seed)
    train_mask, val_mask, test_mask = load_split(data, args.dataset, args.split_id, args.seed)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data = data.to(device)

    exclude_mask = None
    if args.variant == "gsc":
        exclude_mask = build_reliable_negative_mask(
            data.x,
            data.edge_index,
            data.num_nodes,
            args.k_exclude,
            args.prop_steps,
        )

    model = ContrastiveModel(
        in_dim=data.x.size(1),
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start = time.perf_counter()
    loss_history = []
    var_history = []
    excluded_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        e1, _ = dropout_edge(data.edge_index, p=args.drop_edge_1, force_undirected=True, training=True)
        e2, _ = dropout_edge(data.edge_index, p=args.drop_edge_2, force_undirected=True, training=True)
        x1 = drop_features(data.x, args.drop_feat_1)
        x2 = drop_features(data.x, args.drop_feat_2)
        z1 = model(x1, e1)
        z2 = model(x2, e2)
        h1 = model.project(z1)
        h2 = model.project(z2)
        loss, stats = nce_loss(
            h1,
            h2,
            args.temperature,
            exclude_mask if args.variant == "gsc" else None,
            args.lambda_var if args.variant == "gsc" else 0.0,
        )
        loss.backward()
        opt.step()
        loss_history.append(float(loss.item()))
        var_history.append(stats["negative_similarity_variance"])
        excluded_history.append(stats["excluded_negative_ratio"])

    elapsed = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        z = model(data.x, data.edge_index)
    eval_metrics = linear_eval(z, data.y, data.train_mask, data.val_mask, data.test_mask)
    diag = embedding_diagnostics(
        z.detach(),
        data.y,
        torch.empty((2, 0), dtype=torch.long, device=device),
        args.k_exclude,
        args.diagnostic_pair_sample,
        args.diagnostic_edge_sample,
        args.seed + args.epochs + 1,
    )
    result: Dict[str, Any] = {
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
        "k_exclude": args.k_exclude,
        "prop_steps": args.prop_steps,
        "lambda_var": args.lambda_var if args.variant == "gsc" else 0.0,
        "uses_ground_truth_labels_for_eval": True,
        "final_loss": loss_history[-1] if loss_history else None,
        "min_loss": min(loss_history) if loss_history else None,
        "final_negative_similarity_variance": var_history[-1] if var_history else None,
        "mean_negative_similarity_variance": float(np.mean(var_history)) if var_history else None,
        "excluded_negative_ratio": excluded_history[-1] if excluded_history else 0.0,
        "elapsed_sec": float(elapsed),
        **eval_metrics,
        **{f"final_{k}": v for k, v in diag.items()},
    }
    if exclude_mask is not None:
        knn_edges_masked = torch.nonzero(exclude_mask, as_tuple=False).t().contiguous()
        result["excluded_knn_label_purity"] = edge_label_consistency(knn_edges_masked, data.y)
    return result


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["data_sanity", "train"], required=True)
    parser.add_argument("--run_id", default="manual")
    parser.add_argument("--dataset", default="cora")
    parser.add_argument("--variant", choices=["base", "gsc"], default="base")
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--edge_drop", type=float, default=0.0)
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
    parser.add_argument("--k_exclude", type=int, default=10)
    parser.add_argument("--prop_steps", type=int, default=2)
    parser.add_argument("--lambda_var", type=float, default=0.02)
    parser.add_argument("--diagnostic_pair_sample", type=int, default=20000)
    parser.add_argument("--diagnostic_edge_sample", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "data_sanity":
        result = data_sanity(args.dataset, args.split_id, args.seed)
    else:
        result = train_variant(args)
    result.setdefault("run_id", args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output is not None:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
