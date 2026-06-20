#!/usr/bin/env python3
"""Minimal ACR-GCL pilot implementation for M0/M1 bridge runs."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch_geometric import datasets
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import dropout_edge, remove_self_loops, to_undirected


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINES_ROOT = PROJECT_ROOT / "baselines"
DATA_ROOT = BASELINES_ROOT / "EDA-GCL" / "datasets"
SPLIT_ROOT = BASELINES_ROOT / "dataset_splits" / "heterophily" / "geom-gcn"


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


def load_cora_from_npz() -> Data:
    path = DATA_ROOT / "cora.npz"
    raw = np.load(path, allow_pickle=True)
    x_csr = sp.csr_matrix(
        (raw["attr_data"], raw["attr_indices"], raw["attr_indptr"]),
        shape=tuple(raw["attr_shape"]),
    )
    adj_csr = sp.csr_matrix(
        (raw["adj_data"], raw["adj_indices"], raw["adj_indptr"]),
        shape=tuple(raw["adj_shape"]),
    )
    x = torch.from_numpy(x_csr.toarray()).float()
    x = row_normalize_dense(x)
    y = torch.from_numpy(raw["labels"].astype(np.int64)).long()
    coo = adj_csr.tocoo()
    edge_index = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    edge_index = to_undirected(edge_index, num_nodes=x.size(0))
    edge_index, _ = remove_self_loops(edge_index)
    return Data(x=x, edge_index=edge_index, y=y)


def load_dataset(name: str) -> Data:
    name = name.lower()
    if name == "cora":
        return load_cora_from_npz()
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
        raise ValueError(f"Unsupported pilot dataset: {name}")
    data = dataset[0]
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    data.edge_index, _ = remove_self_loops(data.edge_index)
    return data


def load_split(data: Data, dataset: str, split_id: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = dataset.lower()
    n = data.num_nodes
    if dataset == "cora":
        labels = data.y.cpu().numpy()
        idx = np.arange(n)
        train_idx, rest_idx = train_test_split(
            idx,
            train_size=0.1,
            random_state=seed,
            stratify=labels,
        )
        rest_labels = labels[rest_idx]
        val_idx, test_idx = train_test_split(
            rest_idx,
            train_size=(0.1 / 0.9),
            random_state=seed,
            stratify=rest_labels,
        )
        train = torch.zeros(n, dtype=torch.bool)
        val = torch.zeros(n, dtype=torch.bool)
        test = torch.zeros(n, dtype=torch.bool)
        train[torch.from_numpy(train_idx)] = True
        val[torch.from_numpy(val_idx)] = True
        test[torch.from_numpy(test_idx)] = True
        return train, val, test

    split_path = SPLIT_ROOT / f"{dataset}_split_0.6_0.2_{split_id}.npz"
    raw = np.load(split_path)
    train = torch.from_numpy(raw["train_mask"].astype(bool))
    val = torch.from_numpy(raw["val_mask"].astype(bool))
    test = torch.from_numpy(raw["test_mask"].astype(bool))
    return train, val, test


def drop_undirected_edges(edge_index: torch.Tensor, drop_rate: float, num_nodes: int, seed: int) -> torch.Tensor:
    if drop_rate <= 0:
        return edge_index
    row, col = edge_index.cpu()
    keep_upper = row < col
    pairs = torch.stack([row[keep_upper], col[keep_upper]], dim=0)
    generator = torch.Generator().manual_seed(seed)
    keep = torch.rand(pairs.size(1), generator=generator) >= drop_rate
    pairs = pairs[:, keep]
    out = torch.cat([pairs, pairs.flip(0)], dim=1)
    out, _ = remove_self_loops(out)
    return to_undirected(out, num_nodes=num_nodes)


def sparse_norm_adj(edge_index: torch.Tensor, num_nodes: int, device: torch.device) -> torch.Tensor:
    row, col = edge_index.to(device)
    loops = torch.arange(num_nodes, device=device)
    row = torch.cat([row, loops])
    col = torch.cat([col, loops])
    deg = torch.bincount(row, minlength=num_nodes).float().clamp_min(1.0)
    val = deg[row].pow(-0.5) * deg[col].pow(-0.5)
    return torch.sparse_coo_tensor(torch.stack([row, col]), val, (num_nodes, num_nodes)).coalesce()


def normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=1, eps=1e-12)


@torch.no_grad()
def structure_teacher(edge_index: torch.Tensor, num_nodes: int, dim: int, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed + 17)
    q = torch.randn((num_nodes, dim), generator=generator, device=device)
    adj = sparse_norm_adj(edge_index, num_nodes, device)
    z = q
    for _ in range(2):
        z = torch.sparse.mm(adj, z)
    return normalize(z)


@torch.no_grad()
def knn_edges(repr_tensor: torch.Tensor, k: int) -> torch.Tensor:
    z = normalize(repr_tensor)
    sim = z @ z.t()
    sim.fill_diagonal_(-float("inf"))
    idx = sim.topk(k=k, dim=1).indices
    src = torch.arange(z.size(0), device=z.device).repeat_interleave(k)
    dst = idx.reshape(-1)
    return torch.stack([src, dst], dim=0)


def unique_directed(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    edge_index, _ = remove_self_loops(edge_index)
    key = edge_index[0] * num_nodes + edge_index[1]
    key = torch.unique(key)
    return torch.stack([key // num_nodes, key % num_nodes], dim=0)


def sym_unique(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    return unique_directed(edge_index, num_nodes)


def edge_dot_scores(z: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, chunk_size: int = 50000) -> torch.Tensor:
    scores = torch.empty(src.numel(), dtype=torch.float32, device=z.device)
    for start in range(0, src.numel(), chunk_size):
        end = min(start + chunk_size, src.numel())
        scores[start:end] = (z[src[start:end]] * z[dst[start:end]]).sum(dim=1)
    return scores


def percentile_by_source(src: torch.Tensor, scores: torch.Tensor, num_nodes: int) -> torch.Tensor:
    order = torch.argsort(src)
    src_s = src[order]
    score_s = scores[order]
    out_s = torch.empty_like(score_s)
    unique, counts = torch.unique_consecutive(src_s, return_counts=True)
    offset = 0
    for count in counts.tolist():
        seg = score_s[offset : offset + count]
        seg_order = torch.argsort(seg, descending=False)
        ranks = torch.empty(count, device=scores.device)
        if count == 1:
            ranks[seg_order] = 1.0
        else:
            ranks[seg_order] = torch.linspace(1.0 / count, 1.0, count, device=scores.device)
        out_s[offset : offset + count] = ranks
        offset += count
    out = torch.empty_like(out_s)
    out[order] = out_s
    return out


def limit_per_source(edges: torch.Tensor, weights: torch.Tensor, num_nodes: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if edges.numel() == 0:
        return edges, weights
    src = edges[0]
    order = torch.argsort(src)
    edges_s = edges[:, order]
    weights_s = weights[order]
    keep_parts: List[torch.Tensor] = []
    unique, counts = torch.unique_consecutive(edges_s[0], return_counts=True)
    offset = 0
    for count in counts.tolist():
        seg_w = weights_s[offset : offset + count]
        take = min(k, count)
        local = torch.topk(seg_w, k=take).indices + offset
        keep_parts.append(local)
        offset += count
    keep = torch.cat(keep_parts) if keep_parts else torch.empty(0, dtype=torch.long, device=edges.device)
    kept_edges = edges_s[:, keep]
    kept_weights = weights_s[keep]
    return sym_unique(kept_edges, num_nodes), kept_weights


def random_undirected_edges(num_nodes: int, target_directed_edges: int, seed: int, device: torch.device) -> torch.Tensor:
    if target_directed_edges <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    target_pairs = max(1, (target_directed_edges + 1) // 2)
    generator = torch.Generator(device=device).manual_seed(seed)
    keys = torch.empty(0, dtype=torch.long, device=device)
    attempts = 0
    while keys.numel() < target_pairs and attempts < 8:
        draw = max((target_pairs - keys.numel()) * 4, 128)
        src = torch.randint(0, num_nodes, (draw,), generator=generator, device=device)
        dst = torch.randint(0, num_nodes, (draw,), generator=generator, device=device)
        mask = src != dst
        lo = torch.minimum(src[mask], dst[mask])
        hi = torch.maximum(src[mask], dst[mask])
        new_keys = lo * num_nodes + hi
        keys = torch.unique(torch.cat([keys, new_keys]))[:target_pairs]
        attempts += 1
    if keys.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    src = keys // num_nodes
    dst = keys % num_nodes
    return sym_unique(torch.stack([src, dst], dim=0), num_nodes)


def teacher_overlap(knn_x: torch.Tensor, knn_g: torch.Tensor, num_nodes: int) -> float:
    if knn_x.numel() == 0:
        return 0.0
    key_x = knn_x[0] * num_nodes + knn_x[1]
    key_g = knn_g[0] * num_nodes + knn_g[1]
    return float(torch.isin(key_x, key_g).float().mean().item())


def adaptive_global_alpha(
    x_repr: torch.Tensor,
    g_repr: torch.Tensor,
    knn_x: torch.Tensor,
    knn_g: torch.Tensor,
    alpha_min: float,
    alpha_max: float,
) -> float:
    if knn_x.numel() == 0 or knn_g.numel() == 0:
        return 0.5
    x_conf = edge_dot_scores(x_repr, knn_x[0], knn_x[1]).mean().clamp_min(0.0)
    g_conf = edge_dot_scores(g_repr, knn_g[0], knn_g[1]).mean().clamp_min(0.0)
    alpha = x_conf / (x_conf + g_conf + 1e-12)
    return float(alpha.clamp(alpha_min, alpha_max).item())


@torch.no_grad()
def score_bin_label_stats(
    edges: torch.Tensor,
    scores: torch.Tensor,
    y: torch.Tensor,
    num_bins: int = 5,
) -> List[Dict[str, Any]]:
    """Diagnostic-only label consistency by score bin; never used for training."""
    if edges.numel() == 0 or scores.numel() == 0:
        return []
    labels = y.to(edges.device)
    same = labels[edges[0]] == labels[edges[1]]
    clipped = scores.float().clamp(0.0, 1.0)
    bin_ids = torch.clamp((clipped * num_bins).long(), max=num_bins - 1)
    rows: List[Dict[str, Any]] = []
    for bin_id in range(num_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum().item())
        lo = bin_id / num_bins
        hi = (bin_id + 1) / num_bins
        rows.append(
            {
                "bin": bin_id,
                "score_range": [float(lo), float(hi)],
                "edge_count": count,
                "label_consistency": float(same[mask].float().mean().item()) if count else None,
            }
        )
    return rows


@dataclass
class EdgeBuildResult:
    semantic_edges: torch.Tensor
    far_edges: torch.Tensor
    mix_edges: torch.Tensor
    num_candidate_edges: int
    num_semantic_edges: int
    num_far_edges: int
    num_suspicious_edges: int
    effective_fusion_alpha: float
    teacher_overlap: float
    far_mode: str
    sem_select_mode: str
    tau_soft: float
    label_consistency: Optional[float]
    diagnostics: Dict[str, Any]


@torch.no_grad()
def build_semantic_edges(
    variant: str,
    data: Data,
    x_repr: torch.Tensor,
    g_repr: torch.Tensor,
    embeddings: Optional[torch.Tensor],
    k: int,
    k_sem: int,
    tau_plus: float,
    tau_minus: float,
    fusion_alpha: float,
    fusion_alpha_mode: str,
    adaptive_alpha_min: float,
    adaptive_alpha_max: float,
    candidate_floor: float,
    sem_select_mode: str,
    tau_soft: float,
    k_far: int,
    far_mode: str,
    seed: int,
    device: torch.device,
) -> EdgeBuildResult:
    num_nodes = data.num_nodes
    edge_index = data.edge_index.to(device)
    original = sym_unique(edge_index, num_nodes)
    if variant == "base":
        empty = torch.empty((2, 0), dtype=torch.long, device=device)
        return EdgeBuildResult(
            semantic_edges=empty,
            far_edges=empty,
            mix_edges=original,
            num_candidate_edges=0,
            num_semantic_edges=0,
            num_far_edges=0,
            num_suspicious_edges=0,
            effective_fusion_alpha=float(fusion_alpha),
            teacher_overlap=0.0,
            far_mode=far_mode,
            sem_select_mode=sem_select_mode,
            tau_soft=float(tau_soft),
            label_consistency=None,
            diagnostics={},
        )
    knn_x_directed = knn_edges(x_repr, k)
    knn_g_directed = knn_edges(g_repr, k)
    knn_x = sym_unique(knn_x_directed, num_nodes)
    knn_g = sym_unique(knn_g_directed, num_nodes)
    overlap = teacher_overlap(knn_x, knn_g, num_nodes)
    effective_alpha = float(fusion_alpha)
    if fusion_alpha_mode == "adaptive_global":
        effective_alpha = adaptive_global_alpha(
            x_repr,
            g_repr,
            knn_x,
            knn_g,
            adaptive_alpha_min,
            adaptive_alpha_max,
        )

    if variant == "single_x":
        far_edges = torch.empty((2, 0), dtype=torch.long, device=device)
        weights = torch.ones(knn_x.size(1), device=device)
        semantic, _ = limit_per_source(knn_x, weights, num_nodes, k_sem)
        candidate_count = knn_x.size(1)
        suspicious = torch.empty((2, 0), dtype=torch.long, device=device)
    elif variant == "single_g":
        far_edges = torch.empty((2, 0), dtype=torch.long, device=device)
        weights = torch.ones(knn_g.size(1), device=device)
        semantic, _ = limit_per_source(knn_g, weights, num_nodes, k_sem)
        candidate_count = knn_g.size(1)
        suspicious = torch.empty((2, 0), dtype=torch.long, device=device)
    elif variant == "emb_knn":
        far_edges = torch.empty((2, 0), dtype=torch.long, device=device)
        if embeddings is None:
            embeddings = x_repr
        emb_edges = sym_unique(knn_edges(embeddings, k_sem), num_nodes)
        semantic = emb_edges
        candidate_count = emb_edges.size(1)
        suspicious = torch.empty((2, 0), dtype=torch.long, device=device)
    else:
        diagnostics: Dict[str, Any] = {}
        candidate = unique_directed(torch.cat([original, knn_x, knn_g], dim=1), num_nodes)
        src, dst = candidate
        sx = edge_dot_scores(x_repr, src, dst)
        sg = edge_dot_scores(g_repr, src, dst)
        rx = percentile_by_source(src, sx, num_nodes)
        rg = percentile_by_source(src, sg, num_nodes)
        soft_score = effective_alpha * rx + (1.0 - effective_alpha) * rg
        diagnostics["candidate_soft_score_bins"] = score_bin_label_stats(candidate, soft_score, data.y)
        if sem_select_mode == "consensus":
            sem_mask = (torch.maximum(rx, rg) >= tau_plus) & (torch.minimum(rx, rg) >= candidate_floor)
        elif sem_select_mode == "soft_gate":
            sem_mask = (soft_score >= tau_soft) & (torch.minimum(rx, rg) >= candidate_floor)
        elif sem_select_mode == "soft_topk":
            sem_mask = torch.minimum(rx, rg) >= candidate_floor
        else:
            raise ValueError(f"Unsupported sem_select_mode: {sem_select_mode}")
        if int(sem_mask.sum().item()) == 0:
            sem_mask = soft_score >= tau_minus
        susp_mask = (rg >= tau_plus) & (rx <= tau_minus)
        sem_edges = candidate[:, sem_mask]
        sem_weights = soft_score[sem_mask]
        diagnostics["semantic_pre_limit_edges"] = int(sem_edges.size(1))
        diagnostics["semantic_pre_limit_soft_score_bins"] = score_bin_label_stats(sem_edges, sem_weights, data.y)
        semantic, _ = limit_per_source(sem_edges, sem_weights, num_nodes, k_sem)

        original_key = original[0] * num_nodes + original[1]
        candidate_key = candidate[0] * num_nodes + candidate[1]
        non_original = ~torch.isin(candidate_key, original_key)
        far_mask = (rx >= tau_plus) & (rg <= tau_minus) & non_original
        if far_mode == "mutual_x":
            x_directed_key = knn_x_directed[0] * num_nodes + knn_x_directed[1]
            reverse_key = candidate[1] * num_nodes + candidate[0]
            far_mask = far_mask & torch.isin(candidate_key, x_directed_key) & torch.isin(reverse_key, x_directed_key)
        elif far_mode == "off":
            far_mask = far_mask & torch.zeros_like(far_mask, dtype=torch.bool)
        far_edges_raw = candidate[:, far_mask]
        far_weights = (rx[far_mask] - rg[far_mask]).clamp_min(0.0)
        far_edges, _ = limit_per_source(far_edges_raw, far_weights, num_nodes, k_far)
        suspicious = candidate[:, susp_mask]
        candidate_count = candidate.size(1)

        if variant == "random_same":
            semantic = random_undirected_edges(num_nodes, semantic.size(1), seed + 97, device)
            far_edges = torch.empty((2, 0), dtype=torch.long, device=device)
            diagnostics["random_same_replaced_semantic_edges"] = True
    if variant in {"single_x", "single_g", "emb_knn"}:
        diagnostics = {}

    mix = sym_unique(torch.cat([original, semantic], dim=1), num_nodes)
    return EdgeBuildResult(
        semantic_edges=semantic,
        far_edges=far_edges,
        mix_edges=mix,
        num_candidate_edges=int(candidate_count),
        num_semantic_edges=int(semantic.size(1)),
        num_far_edges=int(far_edges.size(1)),
        num_suspicious_edges=int(suspicious.size(1)),
        effective_fusion_alpha=float(effective_alpha),
        teacher_overlap=float(overlap),
        far_mode=far_mode,
        sem_select_mode=sem_select_mode,
        tau_soft=float(tau_soft),
        label_consistency=None,
        diagnostics=diagnostics,
    )


@torch.no_grad()
def edge_label_consistency(edges: torch.Tensor, y: torch.Tensor) -> Optional[float]:
    if edges.numel() == 0:
        return None
    labels = y.to(edges.device)
    return float((labels[edges[0]] == labels[edges[1]]).float().mean().item())


@torch.no_grad()
def edge_label_diagnostics(edges: torch.Tensor, y: torch.Tensor, prefix: str) -> Dict[str, Any]:
    consistency = edge_label_consistency(edges, y)
    out: Dict[str, Any] = {
        f"{prefix}_label_consistency": consistency,
        f"{prefix}_cross_class_rate": None if consistency is None else float(1.0 - consistency),
    }
    if edges.numel() == 0:
        out.update(
            {
                f"{prefix}_source_degree_by_class": [],
                f"{prefix}_source_degree_cv": None,
                f"{prefix}_source_degree_max_min_ratio": None,
                f"{prefix}_empty_source_class_count": None,
            }
        )
        return out

    labels = y.to(edges.device)
    num_classes = int(labels.max().item() + 1)
    source_classes = labels[edges[0]]
    node_class_counts = torch.bincount(labels, minlength=num_classes).float().clamp_min(1.0)
    edge_class_counts = torch.bincount(source_classes, minlength=num_classes).float()
    degree_by_class = edge_class_counts / node_class_counts
    mean_degree = degree_by_class.mean()
    std_degree = degree_by_class.std(unbiased=False)
    positive = degree_by_class[degree_by_class > 0]
    out.update(
        {
            f"{prefix}_source_degree_by_class": [float(x) for x in degree_by_class.detach().cpu().tolist()],
            f"{prefix}_source_edge_count_by_class": [int(x) for x in edge_class_counts.long().detach().cpu().tolist()],
            f"{prefix}_source_degree_cv": float((std_degree / mean_degree).item()) if float(mean_degree.item()) > 0 else None,
            f"{prefix}_source_degree_max_min_ratio": (
                float((positive.max() / positive.min()).item()) if positive.numel() > 0 else None
            ),
            f"{prefix}_empty_source_class_count": int((degree_by_class == 0).sum().item()),
        }
    )
    return out


@torch.no_grad()
def sampled_cosine_gap(
    z: torch.Tensor,
    y: torch.Tensor,
    max_pairs: int,
    seed: int,
) -> Dict[str, Optional[float]]:
    if max_pairs <= 0 or z.size(0) < 2:
        return {"cosine_same_label_mean": None, "cosine_diff_label_mean": None, "cosine_gap": None}
    device = z.device
    generator = torch.Generator(device=device).manual_seed(seed)
    src = torch.randint(0, z.size(0), (max_pairs,), generator=generator, device=device)
    dst = torch.randint(0, z.size(0), (max_pairs,), generator=generator, device=device)
    mask = src != dst
    src = src[mask]
    dst = dst[mask]
    labels = y.to(device)
    same = labels[src] == labels[dst]
    zn = normalize(z)
    cos = (zn[src] * zn[dst]).sum(dim=1)
    same_mean = float(cos[same].mean().item()) if int(same.sum().item()) else None
    diff_mean = float(cos[~same].mean().item()) if int((~same).sum().item()) else None
    return {
        "cosine_same_label_mean": same_mean,
        "cosine_diff_label_mean": diff_mean,
        "cosine_gap": None if same_mean is None or diff_mean is None else float(same_mean - diff_mean),
    }


@torch.no_grad()
def edge_endpoint_cosine_diagnostics(
    z: torch.Tensor,
    y: torch.Tensor,
    edges: torch.Tensor,
    max_edges: int,
    seed: int,
    prefix: str,
) -> Dict[str, Optional[float]]:
    if edges.numel() == 0:
        return {
            f"{prefix}_same_edge_cosine_mean": None,
            f"{prefix}_diff_edge_cosine_mean": None,
            f"{prefix}_edge_cosine_gap": None,
        }
    src, dst = edges
    if src.numel() > max_edges:
        generator = torch.Generator(device=z.device).manual_seed(seed)
        keep = torch.randperm(src.numel(), generator=generator, device=z.device)[:max_edges]
        src = src[keep]
        dst = dst[keep]
    labels = y.to(z.device)
    same = labels[src] == labels[dst]
    zn = normalize(z)
    cos = (zn[src] * zn[dst]).sum(dim=1)
    same_mean = float(cos[same].mean().item()) if int(same.sum().item()) else None
    diff_mean = float(cos[~same].mean().item()) if int((~same).sum().item()) else None
    return {
        f"{prefix}_same_edge_cosine_mean": same_mean,
        f"{prefix}_diff_edge_cosine_mean": diff_mean,
        f"{prefix}_edge_cosine_gap": None if same_mean is None or diff_mean is None else float(same_mean - diff_mean),
    }


@torch.no_grad()
def embedding_diagnostics(
    z: torch.Tensor,
    y: torch.Tensor,
    semantic_edges: torch.Tensor,
    k: int,
    pair_sample: int,
    edge_sample: int,
    seed: int,
) -> Dict[str, Any]:
    knn = sym_unique(knn_edges(z, k), z.size(0))
    knn_purity = edge_label_consistency(knn, y)
    out: Dict[str, Any] = {
        "embedding_knn_label_purity": knn_purity,
        "embedding_knn_cross_class_rate": None if knn_purity is None else float(1.0 - knn_purity),
    }
    out.update(sampled_cosine_gap(z, y, pair_sample, seed))
    out.update(edge_endpoint_cosine_diagnostics(z, y, semantic_edges, edge_sample, seed + 1, "semantic_endpoint"))
    return out


class Encoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class ContrastiveModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, proj_dim: int, dropout: float):
        super().__init__()
        self.encoder = Encoder(in_dim, hidden_dim, out_dim, dropout)
        self.projector = nn.Sequential(
            nn.Linear(out_dim, proj_dim),
            nn.ELU(),
            nn.Linear(proj_dim, out_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.projector(z)


def drop_features(x: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0:
        return x
    mask = torch.rand(x.size(1), device=x.device) < p
    out = x.clone()
    out[:, mask] = 0
    return out


def contrastive_loss(h1: torch.Tensor, h2: torch.Tensor, tau: float) -> Tuple[torch.Tensor, torch.Tensor]:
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
    return (loss1.mean() + loss2.mean()) * 0.5, sim12


def semantic_loss(sim12: torch.Tensor, edges: torch.Tensor, max_edges: int, seed: int) -> torch.Tensor:
    if edges.numel() == 0:
        return sim12.new_tensor(0.0)
    src, dst = edges
    if src.numel() > max_edges:
        generator = torch.Generator(device=sim12.device).manual_seed(seed)
        idx = torch.randperm(src.numel(), generator=generator, device=sim12.device)[:max_edges]
        src = src[idx]
        dst = dst[idx]
    denom = sim12.sum(dim=1).clamp_min(1e-12)
    return -torch.log(sim12[src, dst] / denom[src]).mean()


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
    val_pred = clf.predict(x_np[val_np])
    test_pred = clf.predict(x_np[test_np])
    return {
        "val_acc": float(accuracy_score(y_np[val_np], val_pred)),
        "test_acc": float(accuracy_score(y_np[test_np], test_pred)),
        "test_macro_f1": float(f1_score(y_np[test_np], test_pred, average="macro")),
    }


@torch.no_grad()
def self_confirmation_rate(semantic_edges: torch.Tensor, embeddings: torch.Tensor, k: int, num_nodes: int) -> float:
    if semantic_edges.numel() == 0:
        return 0.0
    emb_edges = sym_unique(knn_edges(embeddings, k), num_nodes)
    sem_key = semantic_edges[0] * num_nodes + semantic_edges[1]
    emb_key = emb_edges[0] * num_nodes + emb_edges[1]
    isin = torch.isin(sem_key, emb_key)
    return float(isin.float().mean().item())


def data_sanity(dataset: str, split_id: int, seed: int, edge_drop: float = 0.0) -> Dict:
    data = load_dataset(dataset)
    data.edge_index = drop_undirected_edges(data.edge_index, edge_drop, data.num_nodes, seed)
    train, val, test = load_split(data, dataset, split_id, seed)
    y = data.y
    return {
        "dataset": dataset,
        "split_id": split_id,
        "seed": seed,
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "num_classes": int(y.max().item() + 1),
        "train_size": int(train.sum().item()),
        "val_size": int(val.sum().item()),
        "test_size": int(test.sum().item()),
        "edge_drop": float(edge_drop),
    }


def candidate_sanity(
    dataset: str,
    variant: str,
    split_id: int,
    seed: int,
    edge_drop: float,
    device: str,
    k: int,
    k_sem: int,
    fusion_alpha: float,
    fusion_alpha_mode: str,
    adaptive_alpha_min: float,
    adaptive_alpha_max: float,
    candidate_floor: float,
    sem_select_mode: str,
    tau_soft: float,
    k_far: int,
    far_mode: str,
) -> Dict:
    dev = torch.device(device if torch.cuda.is_available() and device.startswith("cuda") else "cpu")
    data = load_dataset(dataset)
    data.edge_index = drop_undirected_edges(data.edge_index, edge_drop, data.num_nodes, seed)
    data = data.to(dev)
    x_repr = normalize(data.x)
    g_repr = structure_teacher(data.edge_index, data.num_nodes, dim=128, seed=seed, device=dev)
    result = build_semantic_edges(
        variant,
        data,
        x_repr,
        g_repr,
        None,
        k,
        k_sem,
        0.8,
        0.2,
        fusion_alpha,
        fusion_alpha_mode,
        adaptive_alpha_min,
        adaptive_alpha_max,
        candidate_floor,
        sem_select_mode,
        tau_soft,
        k_far,
        far_mode,
        seed,
        dev,
    )
    original = sym_unique(data.edge_index, data.num_nodes)
    out: Dict[str, Any] = {
        "dataset": dataset,
        "variant": variant,
        "split_id": split_id,
        "seed": seed,
        "num_nodes": int(data.num_nodes),
        "original_edges": int(data.edge_index.size(1)),
        "candidate_edges": result.num_candidate_edges,
        "semantic_edges": result.num_semantic_edges,
        "far_edges": result.num_far_edges,
        "suspicious_edges": result.num_suspicious_edges,
        "effective_fusion_alpha": result.effective_fusion_alpha,
        "teacher_overlap": result.teacher_overlap,
        "far_mode": result.far_mode,
        "sem_select_mode": result.sem_select_mode,
        "tau_soft": result.tau_soft,
        "avg_semantic_degree": float(result.num_semantic_edges / max(data.num_nodes, 1)),
        "avg_far_degree": float(result.num_far_edges / max(data.num_nodes, 1)),
        "diagnostic_only_uses_labels": True,
    }
    out.update(edge_label_diagnostics(original, data.y, "original"))
    out.update(edge_label_diagnostics(result.semantic_edges, data.y, "semantic"))
    out.update(edge_label_diagnostics(result.far_edges, data.y, "far"))
    out.update(result.diagnostics)
    return out


def train_variant(args: argparse.Namespace) -> Dict:
    set_seed(args.seed + args.split_id * 1000)
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    data = load_dataset(args.dataset)
    data.edge_index = drop_undirected_edges(data.edge_index, args.edge_drop, data.num_nodes, args.seed)
    train_mask, val_mask, test_mask = load_split(data, args.dataset, args.split_id, args.seed)
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    data = data.to(device)

    x_repr = normalize(data.x)
    g_repr = structure_teacher(data.edge_index, data.num_nodes, dim=args.teacher_dim, seed=args.seed, device=device)

    model = ContrastiveModel(
        in_dim=data.x.size(1),
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    semantic_info = build_semantic_edges(
        args.variant,
        data,
        x_repr,
        g_repr,
        None,
        args.k,
        args.k_sem,
        args.tau_plus,
        args.tau_minus,
        args.fusion_alpha,
        args.fusion_alpha_mode,
        args.adaptive_alpha_min,
        args.adaptive_alpha_max,
        args.candidate_floor,
        args.sem_select_mode,
        args.tau_soft,
        args.k_far,
        args.far_mode,
        args.seed,
        device,
    )
    semantic_edges = semantic_info.semantic_edges
    far_edges = semantic_info.far_edges
    mix_edges = semantic_info.mix_edges
    semantic_graph_enabled = args.semantic_usage_mode in {"both", "graph_only"} and args.variant != "base"
    semantic_loss_enabled = args.semantic_usage_mode in {"both", "loss_only"} and args.variant != "base"
    far_loss_enabled = (
        semantic_loss_enabled
        and args.variant == "acr_min"
        and args.far_mode != "off"
        and args.lambda_far > 0.0
    )
    effective_lambda_far = args.lambda_far
    if args.lambda_far_mode == "overlap_scaled":
        scale = min(1.0, semantic_info.teacher_overlap / max(args.lambda_far_overlap_target, 1e-12))
        effective_lambda_far = args.lambda_far * scale
    start = time.perf_counter()
    loss_history: List[float] = []
    loss_node_history: List[float] = []
    loss_sem_history: List[float] = []
    loss_far_history: List[float] = []
    diagnostic_history: List[Dict[str, Any]] = []
    if args.diagnostic_every > 0:
        model.eval()
        with torch.no_grad():
            z_diag = model(data.x, data.edge_index)
            diag = embedding_diagnostics(
                z_diag,
                data.y,
                semantic_edges,
                args.k_sem,
                args.diagnostic_pair_sample,
                args.diagnostic_edge_sample,
                args.seed,
            )
            diag["epoch"] = 0
            diagnostic_history.append(diag)
        model.train()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.variant == "emb_knn" and (epoch == 1 or epoch % args.refresh_epochs == 0):
            model.eval()
            with torch.no_grad():
                z_now = model(data.x, data.edge_index)
            semantic_info = build_semantic_edges(
                args.variant,
                data,
                x_repr,
                g_repr,
                z_now.detach(),
                args.k,
                args.k_sem,
                args.tau_plus,
                args.tau_minus,
                args.fusion_alpha,
                args.fusion_alpha_mode,
                args.adaptive_alpha_min,
                args.adaptive_alpha_max,
                args.candidate_floor,
                args.sem_select_mode,
                args.tau_soft,
                args.k_far,
                args.far_mode,
                args.seed + epoch,
                device,
            )
            semantic_edges = semantic_info.semantic_edges
            far_edges = semantic_info.far_edges
            mix_edges = semantic_info.mix_edges
            model.train()

        opt.zero_grad()
        e1, _ = dropout_edge(data.edge_index, p=args.drop_edge_1, force_undirected=True, training=True)
        e2_base = mix_edges if semantic_graph_enabled else data.edge_index
        e2, _ = dropout_edge(e2_base, p=args.drop_edge_2, force_undirected=True, training=True)
        x1 = drop_features(data.x, args.drop_feat_1)
        x2 = drop_features(data.x, args.drop_feat_2)
        z1 = model(x1, e1)
        z2 = model(x2, e2)
        h1 = model.project(z1)
        h2 = model.project(z2)
        loss_node, sim12 = contrastive_loss(h1, h2, args.temperature)
        if semantic_loss_enabled:
            loss_sem = semantic_loss(sim12, semantic_edges, args.max_sem_edges_loss, args.seed + epoch)
        else:
            loss_sem = sim12.new_tensor(0.0)
        if far_loss_enabled:
            loss_far = semantic_loss(sim12, far_edges, args.max_far_edges_loss, args.seed + epoch + 100_000)
        else:
            loss_far = sim12.new_tensor(0.0)
        loss = loss_node + args.lambda_sem * loss_sem + effective_lambda_far * loss_far
        loss.backward()
        opt.step()
        loss_history.append(float(loss.item()))
        loss_node_history.append(float(loss_node.item()))
        loss_sem_history.append(float(loss_sem.item()))
        loss_far_history.append(float(loss_far.item()))
        if args.diagnostic_every > 0 and (epoch % args.diagnostic_every == 0 or epoch == args.epochs):
            model.eval()
            with torch.no_grad():
                z_diag = model(data.x, data.edge_index)
                diag = embedding_diagnostics(
                    z_diag,
                    data.y,
                    semantic_edges,
                    args.k_sem,
                    args.diagnostic_pair_sample,
                    args.diagnostic_edge_sample,
                    args.seed + epoch,
                )
                diag["epoch"] = epoch
                diagnostic_history.append(diag)
            model.train()

    elapsed = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        z = model(data.x, data.edge_index)
    eval_metrics = linear_eval(z, data.y, data.train_mask, data.val_mask, data.test_mask)
    scr = self_confirmation_rate(semantic_edges, z.detach(), args.k_sem, data.num_nodes) if args.variant != "base" else 0.0
    final_diag = embedding_diagnostics(
        z.detach(),
        data.y,
        semantic_edges,
        args.k_sem,
        args.diagnostic_pair_sample,
        args.diagnostic_edge_sample,
        args.seed + args.epochs + 1,
    )
    result = {
        "run_id": args.run_id,
        "dataset": args.dataset,
        "variant": args.variant,
        "split_id": args.split_id,
        "seed": args.seed,
        "epochs": args.epochs,
        "edge_drop": args.edge_drop,
        "device": str(device),
        "num_nodes": int(data.num_nodes),
        "num_edges": int(data.edge_index.size(1)),
        "num_features": int(data.x.size(1)),
        "num_classes": int(data.y.max().item() + 1),
        "candidate_edges": semantic_info.num_candidate_edges,
        "semantic_edges": semantic_info.num_semantic_edges,
        "far_edges": semantic_info.num_far_edges,
        "suspicious_edges": semantic_info.num_suspicious_edges,
        "effective_fusion_alpha": semantic_info.effective_fusion_alpha,
        "teacher_overlap": semantic_info.teacher_overlap,
        "far_mode": semantic_info.far_mode,
        "sem_select_mode": semantic_info.sem_select_mode,
        "tau_soft": semantic_info.tau_soft,
        "semantic_usage_mode": args.semantic_usage_mode,
        "semantic_graph_enabled": bool(semantic_graph_enabled),
        "semantic_loss_enabled": bool(semantic_loss_enabled),
        "far_loss_enabled": bool(far_loss_enabled),
        "lambda_far": float(args.lambda_far),
        "lambda_far_mode": args.lambda_far_mode,
        "effective_lambda_far": float(effective_lambda_far),
        "self_confirmation_rate": scr,
        "diagnostic_only_uses_labels": True,
        "final_loss": loss_history[-1] if loss_history else None,
        "final_loss_node": loss_node_history[-1] if loss_node_history else None,
        "final_loss_sem": loss_sem_history[-1] if loss_sem_history else None,
        "final_loss_far": loss_far_history[-1] if loss_far_history else None,
        "min_loss": min(loss_history) if loss_history else None,
        "elapsed_sec": float(elapsed),
        **eval_metrics,
    }
    original = sym_unique(data.edge_index, data.num_nodes)
    result.update(edge_label_diagnostics(original, data.y, "original"))
    result.update(edge_label_diagnostics(semantic_edges, data.y, "semantic"))
    result.update(edge_label_diagnostics(far_edges, data.y, "far"))
    result.update({f"final_{k}": v for k, v in final_diag.items()})
    result.update(semantic_info.diagnostics)
    result["diagnostic_history"] = diagnostic_history
    return result


def write_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["data_sanity", "candidate_sanity", "train"], required=True)
    parser.add_argument("--run_id", default="manual")
    parser.add_argument("--dataset", default="cora")
    parser.add_argument("--variant", default="base", choices=["base", "single_x", "single_g", "emb_knn", "random_same", "acr_min"])
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--edge_drop", type=float, default=0.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--out_dim", type=int, default=128)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--teacher_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--drop_edge_1", type=float, default=0.2)
    parser.add_argument("--drop_edge_2", type=float, default=0.3)
    parser.add_argument("--drop_feat_1", type=float, default=0.2)
    parser.add_argument("--drop_feat_2", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--lambda_sem", type=float, default=0.2)
    parser.add_argument("--semantic_usage_mode", choices=["both", "loss_only", "graph_only", "off"], default="both")
    parser.add_argument("--lambda_far", type=float, default=0.1)
    parser.add_argument("--lambda_far_mode", choices=["fixed", "overlap_scaled"], default="fixed")
    parser.add_argument("--lambda_far_overlap_target", type=float, default=0.05)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--k_sem", type=int, default=10)
    parser.add_argument("--k_far", type=int, default=5)
    parser.add_argument("--tau_plus", type=float, default=0.8)
    parser.add_argument("--tau_minus", type=float, default=0.2)
    parser.add_argument("--fusion_alpha", type=float, default=0.5)
    parser.add_argument("--fusion_alpha_mode", choices=["fixed", "adaptive_global"], default="adaptive_global")
    parser.add_argument("--adaptive_alpha_min", type=float, default=0.2)
    parser.add_argument("--adaptive_alpha_max", type=float, default=0.8)
    parser.add_argument("--candidate_floor", type=float, default=0.2)
    parser.add_argument("--sem_select_mode", choices=["consensus", "soft_gate", "soft_topk"], default="soft_topk")
    parser.add_argument("--tau_soft", type=float, default=0.7)
    parser.add_argument("--far_mode", choices=["base", "mutual_x", "off"], default="mutual_x")
    parser.add_argument("--refresh_epochs", type=int, default=20)
    parser.add_argument("--max_sem_edges_loss", type=int, default=20000)
    parser.add_argument("--max_far_edges_loss", type=int, default=10000)
    parser.add_argument("--diagnostic_every", type=int, default=0)
    parser.add_argument("--diagnostic_pair_sample", type=int, default=20000)
    parser.add_argument("--diagnostic_edge_sample", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "data_sanity":
        result = data_sanity(args.dataset, args.split_id, args.seed, args.edge_drop)
    elif args.mode == "candidate_sanity":
        candidate_variant = "acr_min" if args.variant == "base" else args.variant
        result = candidate_sanity(
            args.dataset,
            candidate_variant,
            args.split_id,
            args.seed,
            args.edge_drop,
            args.device,
            args.k,
            args.k_sem,
            args.fusion_alpha,
            args.fusion_alpha_mode,
            args.adaptive_alpha_min,
            args.adaptive_alpha_max,
            args.candidate_floor,
            args.sem_select_mode,
            args.tau_soft,
            args.k_far,
            args.far_mode,
        )
    else:
        result = train_variant(args)
    result.setdefault("run_id", args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output is not None:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
