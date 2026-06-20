#!/usr/bin/env python3
"""BPMC Gate0 pilot cell runner.

Runs one dataset/split/variant and writes a JSON result. Supervised model
variants use only train labels for optimization and val labels for early
stopping. Direct controls use train labels through logistic regression.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch_geometric import datasets
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import remove_self_loops, softmax, to_undirected


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GSC_DIR = PROJECT_ROOT / "experiments" / "gsc_gcl"
PROBESKETCH_DIR = PROJECT_ROOT / "experiments" / "probesketch_ssl"
sys.path.insert(0, str(GSC_DIR))
sys.path.insert(0, str(PROBESKETCH_DIR))

from gsc_gcl_pilot import load_dataset as load_local_dataset  # noqa: E402
from gsc_gcl_pilot import load_split as load_local_split  # noqa: E402
from probesketch_ssl_pilot import (  # noqa: E402
    build_basis_blocks,
    concat_basis,
    evaluate_best_single_block,
    linear_eval,
    normalize,
)


DATA_ROOT = PROJECT_ROOT / "baselines" / "EDA-GCL" / "datasets"
DIRECT_VARIANTS = {"raw_x_lr", "basis_concat_lr", "best_single_basis_block_lr"}
GNN_VARIANTS = {"gcn", "gat", "graphsage"}
BPMC_VARIANTS = {
    "full_attention_ego",
    "matched_params",
    "bpmc_random_merge",
    "bpmc_random_merge_k4",
    "bpmc_no_boundary",
    "bpmc_no_boundary_k4",
    "bpmc_consensus_only",
    "bpmc_boundary_only",
    "bpmc_full",
    "bpmc_full_k4",
    "bpmc_k2",
    "bpmc_k4",
    "bpmc_k8",
}
ALL_VARIANTS = sorted(DIRECT_VARIANTS | GNN_VARIANTS | BPMC_VARIANTS)


def reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(device: str) -> torch.device:
    if torch.cuda.is_available() and device.startswith("cuda"):
        return torch.device(device)
    return torch.device("cpu")


def load_dataset(name: str) -> Data:
    name = name.lower()
    if name == "pubmed":
        dataset = datasets.Planetoid(str(DATA_ROOT), "PubMed", transform=NormalizeFeatures())
        data = dataset[0]
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        data.edge_index, _ = remove_self_loops(data.edge_index)
        return data
    return load_local_dataset(name)


def load_split(data: Data, dataset: str, split_id: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = dataset.lower()
    if dataset == "pubmed":
        labels = data.y.cpu().numpy()
        idx = np.arange(data.num_nodes)
        train_idx, rest_idx = train_test_split(idx, train_size=0.1, random_state=seed, stratify=labels)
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
    return load_local_split(data, dataset, split_id, seed)


def data_sanity(dataset: str, split_id: int, seed: int) -> Dict[str, Any]:
    data = load_dataset(dataset)
    train, val, test = load_split(data, dataset, split_id, seed)
    return {
        "mode": "data_sanity",
        "dataset": dataset,
        "split_id": int(split_id),
        "seed": int(seed),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "num_classes": int(data.y.max().item() + 1),
        "train_size": int(train.sum().item()),
        "val_size": int(val.sum().item()),
        "test_size": int(test.sum().item()),
        "uses_ground_truth_labels_for_eval": True,
        "uses_labels_for_training": False,
    }


def classification_metrics(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, prefix: str) -> Dict[str, float]:
    pred = logits.detach().cpu().argmax(dim=1).numpy()
    y_np = y.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy().astype(bool)
    return {
        f"{prefix}_acc": float(accuracy_score(y_np[mask_np], pred[mask_np])),
        f"{prefix}_macro_f1": float(f1_score(y_np[mask_np], pred[mask_np], average="macro")),
    }


def feature_cosine_scores(x: torch.Tensor, edge_index: torch.Tensor, selector: str) -> torch.Tensor:
    src, dst = edge_index.cpu()
    x_cpu = x.detach().cpu().float()
    x_norm = F.normalize(x_cpu, dim=1)
    raw_sim = (x_norm[src] * x_norm[dst]).sum(dim=1)
    if selector == "raw":
        return raw_sim
    deg = torch.bincount(dst, minlength=x_cpu.size(0)).float()
    deg_src = torch.log1p(deg[src])
    deg_dst = torch.log1p(deg[dst])
    structural_gap = (deg_src - deg_dst).abs()
    if structural_gap.numel() > 0:
        structural_gap = structural_gap / structural_gap.max().clamp_min(1.0)
    if selector == "degree_hybrid":
        return raw_sim - 0.25 * structural_gap
    if selector == "residual":
        num_nodes = x_cpu.size(0)
        agg = torch.zeros_like(x_cpu)
        counts = torch.zeros((num_nodes, 1), dtype=x_cpu.dtype)
        agg.index_add_(0, dst, x_cpu[src])
        counts.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=x_cpu.dtype))
        neigh = agg / counts.clamp_min(1.0)
        residual = F.normalize(x_cpu - neigh, dim=1)
        return (residual[src] * residual[dst]).sum(dim=1)
    raise ValueError(f"Unsupported selector: {selector}")


def variant_budget(variant: str, default_k: int) -> int:
    if variant.endswith("_k2") or variant == "bpmc_k2":
        return 2
    if variant.endswith("_k8") or variant == "bpmc_k8":
        return 8
    if variant.endswith("_k4") or variant == "bpmc_k4":
        return 4
    return int(default_k)


def variant_policy(variant: str) -> str:
    if variant in {"full_attention_ego", "matched_params"}:
        return "all"
    if "random_merge" in variant:
        return "random"
    if "no_boundary" in variant or "consensus_only" in variant:
        return "consensus"
    if "boundary_only" in variant:
        return "boundary"
    if variant.startswith("bpmc"):
        return "full"
    raise ValueError(f"No BPMC policy for variant {variant}")


def build_budget_edges(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    variant: str,
    k: int,
    seed: int,
    selector: str,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    policy = variant_policy(variant)
    edge_cpu = edge_index.detach().cpu()
    num_edges = int(edge_cpu.size(1))
    if policy == "all":
        return edge_cpu, torch.zeros(num_edges, dtype=torch.long), {
            "budget_policy": "all_messages",
            "selected_edges": num_edges,
            "edge_budget_k": None,
            "selector": selector,
        }

    scores = feature_cosine_scores(x, edge_cpu, selector)
    src = edge_cpu[0]
    dst = edge_cpu[1]
    incoming: List[List[int]] = [[] for _ in range(int(x.size(0)))]
    for pos, node in enumerate(dst.tolist()):
        incoming[node].append(pos)

    rng = np.random.default_rng(seed)
    selected: List[int] = []
    types: List[int] = []
    duplicate_edges = 0
    k = max(1, int(k))
    for positions in incoming:
        if not positions:
            continue
        pos_tensor = torch.tensor(positions, dtype=torch.long)
        local_scores = scores[pos_tensor]
        if policy == "random":
            take = rng.permutation(len(positions))[: min(k, len(positions))]
            for local_idx in take.tolist():
                selected.append(positions[int(local_idx)])
                types.append(0)
            continue
        if policy == "consensus":
            take = torch.topk(local_scores, k=min(k, len(positions)), largest=True).indices
            for local_idx in take.tolist():
                selected.append(positions[int(local_idx)])
                types.append(0)
            continue
        if policy == "boundary":
            take = torch.topk(local_scores, k=min(k, len(positions)), largest=False).indices
            for local_idx in take.tolist():
                selected.append(positions[int(local_idx)])
                types.append(1)
            continue
        if policy == "full":
            k_consensus = max(1, k // 2)
            k_boundary = max(1, k - k_consensus)
            take_c = torch.topk(local_scores, k=min(k_consensus, len(positions)), largest=True).indices
            chosen_c = {int(local_idx) for local_idx in take_c.tolist()}
            boundary_order = torch.argsort(local_scores, descending=False).tolist()
            take_b_list: List[int] = []
            for local_idx in boundary_order:
                if int(local_idx) in chosen_c:
                    continue
                take_b_list.append(int(local_idx))
                if len(take_b_list) >= min(k_boundary, max(0, len(positions) - len(chosen_c))):
                    break
            for local_idx in take_c.tolist():
                selected.append(positions[int(local_idx)])
                types.append(0)
            for local_idx in take_b_list:
                selected.append(positions[int(local_idx)])
                types.append(1)
            continue
        raise ValueError(f"Unsupported policy {policy}")

    if not selected:
        return edge_cpu[:, :0], torch.zeros(0, dtype=torch.long), {
            "budget_policy": policy,
            "selected_edges": 0,
            "edge_budget_k": k,
            "selector": selector,
        }
    selected_tensor = torch.tensor(selected, dtype=torch.long)
    type_tensor = torch.tensor(types, dtype=torch.long)
    selected_edge = edge_cpu[:, selected_tensor]
    duplicate_edges = int(len(selected) - len(set(selected)))
    type_counts = {
        "consensus_edges": int((type_tensor == 0).sum().item()),
        "boundary_edges": int((type_tensor == 1).sum().item()),
    }
    return selected_edge, type_tensor, {
        "budget_policy": policy,
        "selected_edges": int(selected_edge.size(1)),
        "edge_budget_k": k,
        "selector": selector,
        "selection_ratio": float(selected_edge.size(1) / max(num_edges, 1)),
        "duplicate_selected_edges": duplicate_edges,
        **type_counts,
    }


class SupervisedGNN(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.kind = kind
        self.dropout = dropout
        if kind == "gcn":
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, out_dim)
        elif kind == "graphsage":
            self.conv1 = SAGEConv(in_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, out_dim)
        elif kind == "gat":
            heads = 2
            head_dim = max(1, hidden_dim // heads)
            self.conv1 = GATConv(in_dim, head_dim, heads=heads, dropout=dropout)
            self.conv2 = GATConv(head_dim * heads, out_dim, heads=1, concat=False, dropout=dropout)
        else:
            raise ValueError(f"Unsupported GNN kind: {kind}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


class MessageBudgetClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        heads = 2
        head_dim = max(1, hidden_dim // heads)
        self.conv1 = GATConv(in_dim, head_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(head_dim * heads, out_dim, heads=1, concat=False, dropout=dropout)
        self.center_skip = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.center_skip(x)
        h = self.conv1(x, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index) + self.center_skip(x)


def code_hash() -> str:
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def evaluate_logits(logits: torch.Tensor, y: torch.Tensor, train: torch.Tensor, val: torch.Tensor, test: torch.Tensor) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out.update(classification_metrics(logits, y, train, "train"))
    out.update(classification_metrics(logits, y, val, "val"))
    test_metrics = classification_metrics(logits, y, test, "test")
    out["test_acc"] = test_metrics.pop("test_acc")
    out["test_macro_f1"] = test_metrics.pop("test_macro_f1")
    return out


def train_model(args: argparse.Namespace, data: Data, train: torch.Tensor, val: torch.Tensor, test: torch.Tensor) -> Tuple[Dict[str, Any], bool]:
    device = choose_device(args.device)
    data = data.to(device)
    train = train.to(device)
    val = val.to(device)
    test = test.to(device)
    num_classes = int(data.y.max().item() + 1)

    edge_index = data.edge_index
    edge_type = None
    selection_stats: Dict[str, Any] = {}
    if args.variant in GNN_VARIANTS:
        model: nn.Module = SupervisedGNN(args.variant, data.x.size(1), args.hidden_dim, num_classes, args.dropout)
    else:
        budget_k = variant_budget(args.variant, args.edge_budget)
        selected_edge, selected_type, selection_stats = build_budget_edges(
            data.x.cpu(),
            data.edge_index.cpu(),
            args.variant,
            budget_k,
            args.seed + args.split_id * 1000 + 17,
            args.selector,
        )
        edge_index = selected_edge.to(device)
        edge_type = selected_type.to(device)
        model = MessageBudgetClassifier(data.x.size(1), args.hidden_dim, num_classes, args.dropout)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = -1.0
    best_epoch = 0
    best_state = None
    loss_history: List[float] = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        if args.variant in GNN_VARIANTS:
            logits = model(data.x, edge_index)
        else:
            assert edge_type is not None
            logits = model(data.x, edge_index, edge_type)
        loss = F.cross_entropy(logits[train], data.y[train])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        loss_history.append(float(loss.detach().item()))

        model.eval()
        with torch.no_grad():
            if args.variant in GNN_VARIANTS:
                eval_logits_now = model(data.x, edge_index)
            else:
                eval_logits_now = model(data.x, edge_index, edge_type)
            val_acc = classification_metrics(eval_logits_now, data.y, val, "val")["val_acc"]
        if val_acc > best_val:
            best_val = float(val_acc)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        if args.variant in GNN_VARIANTS:
            logits = model(data.x, edge_index)
        else:
            assert edge_type is not None
            logits = model(data.x, edge_index, edge_type)
        metrics = evaluate_logits(logits, data.y, train, val, test)
        nan_detected = bool(torch.isnan(logits).any().item() or torch.isinf(logits).any().item())

    stats = {
        "variant_family": "gnn_control" if args.variant in GNN_VARIANTS else "message_budget",
        "uses_ground_truth_labels_for_eval": True,
        "uses_labels_for_training": True,
        "uses_labels_for_model_selection": True,
        "true_label_usage": "train labels for supervised loss; val labels for early stopping; test labels for final accuracy only",
        "epochs_ran": int(len(loss_history)),
        "best_epoch": int(best_epoch),
        "final_loss": float(loss_history[-1]) if loss_history else None,
        "min_loss": float(min(loss_history)) if loss_history else None,
        "elapsed_sec": float(time.perf_counter() - start),
        "hidden_dim": int(args.hidden_dim),
        "dropout": float(args.dropout),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        **selection_stats,
        **metrics,
    }
    return stats, nan_detected


def run_direct_variant(args: argparse.Namespace, data: Data, train: torch.Tensor, val: torch.Tensor, test: torch.Tensor) -> Tuple[Dict[str, Any], bool]:
    blocks = build_basis_blocks(data, args.ppr_steps, args.ppr_alpha)
    basis = concat_basis(blocks)
    y = data.y.cpu()
    train_cpu = train.cpu()
    val_cpu = val.cpu()
    test_cpu = test.cpu()
    start = time.perf_counter()
    if args.variant == "raw_x_lr":
        z = normalize(data.x.cpu())
        stats = {"control_family": "direct_raw"}
    elif args.variant == "basis_concat_lr":
        z = basis
        stats = {"control_family": "basis_concat", "basis_dim": int(basis.size(1))}
    elif args.variant == "best_single_basis_block_lr":
        z, block_stats = evaluate_best_single_block(blocks, y, train_cpu, val_cpu, test_cpu)
        stats = {
            "control_family": "best_single_basis_block",
            "basis_dim": int(basis.size(1)),
            **block_stats,
        }
    else:
        raise ValueError(f"Not a direct variant: {args.variant}")
    eval_metrics = linear_eval(z, y, train_cpu, val_cpu, test_cpu)
    nan_detected = bool(torch.isnan(z).any().item() or torch.isinf(z).any().item())
    return {
        "variant_family": "direct_control",
        "uses_ground_truth_labels_for_eval": True,
        "uses_labels_for_training": True,
        "uses_labels_for_model_selection": bool(args.variant == "best_single_basis_block_lr"),
        "true_label_usage": (
            "train labels for logistic regression; val labels select basis block; test labels for final accuracy only"
            if args.variant == "best_single_basis_block_lr"
            else "train labels for logistic regression; test labels for final accuracy only"
        ),
        "embedding_dim": int(z.size(1)),
        "elapsed_sec": float(time.perf_counter() - start),
        **stats,
        **eval_metrics,
    }, nan_detected


def run_variant(args: argparse.Namespace) -> Dict[str, Any]:
    reset_seed(args.seed + args.split_id * 1000)
    data = load_dataset(args.dataset)
    train, val, test = load_split(data, args.dataset, args.split_id, args.seed)
    if args.variant in DIRECT_VARIANTS:
        stats, nan_detected = run_direct_variant(args, data, train, val, test)
        epochs = 0
    else:
        stats, nan_detected = train_model(args, data, train, val, test)
        epochs = int(stats.get("epochs_ran", args.epochs) or args.epochs)
    return {
        "mode": "train",
        "run_id": args.run_id,
        "dataset": args.dataset,
        "variant": args.variant,
        "split_id": int(args.split_id),
        "seed": int(args.seed),
        "epochs": int(epochs),
        "device": str(choose_device(args.device)),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "num_classes": int(data.y.max().item() + 1),
        "method": "BPMC",
        "code_hash": code_hash(),
        "nan_detected": nan_detected,
        **stats,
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
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--edge_budget", type=int, default=4)
    parser.add_argument("--selector", choices=["raw", "degree_hybrid", "residual"], default="raw")
    parser.add_argument("--ppr_steps", type=int, default=8)
    parser.add_argument("--ppr_alpha", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "data_sanity":
        result = data_sanity(args.dataset, args.split_id, args.seed)
        result["run_id"] = args.run_id
        result["code_hash"] = code_hash()
    else:
        result = run_variant(args)
    result.setdefault("run_id", args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output is not None:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
