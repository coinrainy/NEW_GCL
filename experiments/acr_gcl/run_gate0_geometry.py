#!/usr/bin/env python3
"""Run ACR-GCL Gate 0 geometry diagnostics G0-R010 to G0-R015 only."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / "acr_gcl_pilot.py"


CONFIGS = {
    "single_x": ["--variant", "single_x"],
    "single_g": ["--variant", "single_g"],
    "emb_knn": ["--variant", "emb_knn"],
    "soft_topk_far005": [
        "--variant",
        "acr_min",
        "--fusion_alpha_mode",
        "adaptive_global",
        "--sem_select_mode",
        "soft_topk",
        "--far_mode",
        "mutual_x",
        "--lambda_far",
        "0.05",
    ],
    "soft_gate_far005": [
        "--variant",
        "acr_min",
        "--fusion_alpha_mode",
        "adaptive_global",
        "--sem_select_mode",
        "soft_gate",
        "--tau_soft",
        "0.7",
        "--far_mode",
        "mutual_x",
        "--lambda_far",
        "0.05",
    ],
}


RUN_GROUPS = {
    ("actor", "single_x"): "G0-R010_actor_controls",
    ("actor", "single_g"): "G0-R010_actor_controls",
    ("actor", "emb_knn"): "G0-R010_actor_controls",
    ("actor", "soft_topk_far005"): "G0-R011_actor_soft_topk",
    ("actor", "soft_gate_far005"): "G0-R012_actor_soft_gate",
    ("chameleon", "single_x"): "G0-R013_chameleon_controls",
    ("chameleon", "single_g"): "G0-R013_chameleon_controls",
    ("chameleon", "emb_knn"): "G0-R013_chameleon_controls",
    ("chameleon", "soft_topk_far005"): "G0-R014_chameleon_soft_topk",
    ("chameleon", "soft_gate_far005"): "G0-R015_chameleon_soft_gate",
}


SCALAR_FIELDS = [
    "run_id",
    "run_group",
    "config_name",
    "dataset",
    "variant",
    "split_id",
    "seed",
    "epochs",
    "num_nodes",
    "num_edges",
    "candidate_edges",
    "semantic_edges",
    "far_edges",
    "semantic_edges_per_node",
    "far_edges_per_node",
    "effective_fusion_alpha",
    "teacher_overlap",
    "far_mode",
    "sem_select_mode",
    "tau_soft",
    "lambda_far",
    "lambda_far_mode",
    "effective_lambda_far",
    "semantic_label_consistency",
    "semantic_cross_class_rate",
    "far_label_consistency",
    "far_cross_class_rate",
    "self_confirmation_rate",
    "final_embedding_knn_label_purity",
    "final_embedding_knn_cross_class_rate",
    "final_cosine_same_label_mean",
    "final_cosine_diff_label_mean",
    "final_cosine_gap",
    "final_semantic_endpoint_same_edge_cosine_mean",
    "final_semantic_endpoint_diff_edge_cosine_mean",
    "final_semantic_endpoint_edge_cosine_gap",
    "test_acc",
    "test_macro_f1",
    "val_acc",
    "final_loss",
    "final_loss_node",
    "final_loss_sem",
    "final_loss_far",
    "min_loss",
    "elapsed_sec",
    "returncode",
    "wall_sec",
]


HISTORY_METRICS = [
    "embedding_knn_label_purity",
    "embedding_knn_cross_class_rate",
    "cosine_same_label_mean",
    "cosine_diff_label_mean",
    "cosine_gap",
    "semantic_endpoint_same_edge_cosine_mean",
    "semantic_endpoint_diff_edge_cosine_mean",
    "semantic_endpoint_edge_cosine_gap",
]


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def run_command(cmd: List[str], output: Path, run_group: str, config_name: str, resume: bool = False) -> Dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if resume and output.exists():
        try:
            old = json.loads(output.read_text())
            if old.get("returncode") == 0:
                old["skipped_existing"] = True
                old.setdefault("run_group", run_group)
                old.setdefault("config_name", config_name)
                return old
        except Exception:
            pass

    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.perf_counter() - start
    data = json.loads(output.read_text()) if output.exists() else {}
    data.setdefault("run_id", output.stem)
    data.update(
        {
            "run_group": run_group,
            "config_name": config_name,
            "returncode": proc.returncode,
            "command": " ".join(cmd),
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-80:]),
            "wall_sec": elapsed,
        }
    )
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{data['stdout_tail']}")
    return data


def history_rows(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    history = row.get("diagnostic_history")
    if not isinstance(history, list):
        return rows
    for item in history:
        if not isinstance(item, dict):
            continue
        out = {
            "run_id": row.get("run_id"),
            "run_group": row.get("run_group"),
            "config_name": row.get("config_name"),
            "dataset": row.get("dataset"),
            "variant": row.get("variant"),
            "split_id": row.get("split_id"),
            "epoch": item.get("epoch"),
        }
        for metric in HISTORY_METRICS:
            out[metric] = item.get(metric)
        rows.append(out)
    return rows


def first_history_value(row: Dict[str, Any], metric: str) -> Optional[float]:
    history = row.get("diagnostic_history")
    if not isinstance(history, list) or not history:
        return None
    valid = [x for x in history if isinstance(x, dict) and x.get(metric) is not None]
    if not valid:
        return None
    epoch0 = [x for x in valid if x.get("epoch") == 0]
    first = epoch0[0] if epoch0 else min(valid, key=lambda x: int(x.get("epoch", 10**9)))
    return float(first[metric])


def final_key_for_history_metric(metric: str) -> Optional[str]:
    if metric.startswith("semantic_endpoint_"):
        return "final_" + metric
    if metric in {
        "embedding_knn_label_purity",
        "embedding_knn_cross_class_rate",
        "cosine_same_label_mean",
        "cosine_diff_label_mean",
        "cosine_gap",
    }:
        return "final_" + metric
    return None


def scalar_summary_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {field: row.get(field) for field in SCALAR_FIELDS if field in row}
    num_nodes = row.get("num_nodes") or 0
    if num_nodes:
        out["semantic_edges_per_node"] = float(row.get("semantic_edges", 0)) / float(num_nodes)
        out["far_edges_per_node"] = float(row.get("far_edges", 0)) / float(num_nodes)
    for metric in HISTORY_METRICS:
        first_value = first_history_value(row, metric)
        out[f"epoch0_{metric}"] = first_value
        final_key = final_key_for_history_metric(metric)
        final_value = None if final_key is None else row.get(final_key)
        if first_value is not None and final_value is not None:
            out[f"delta_{metric}"] = float(final_value) - first_value
    return out


def safe_corr(df: pd.DataFrame, x: str, y: str) -> Optional[float]:
    if x not in df or y not in df:
        return None
    sub = df[[x, y]].dropna()
    if len(sub) < 3 or sub[x].nunique() < 2 or sub[y].nunique() < 2:
        return None
    return float(sub[x].corr(sub[y], method="spearman"))


def corr_with_n(df: pd.DataFrame, x: str, y: str) -> Dict[str, Optional[float]]:
    sub = df[[x, y]].dropna() if x in df and y in df else pd.DataFrame()
    return {"spearman": safe_corr(df, x, y), "n": int(len(sub))}


def analyze(summary_df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols = [
        "semantic_label_consistency",
        "semantic_cross_class_rate",
        "semantic_edges_per_node",
        "self_confirmation_rate",
        "final_embedding_knn_label_purity",
        "final_cosine_gap",
        "final_semantic_endpoint_edge_cosine_gap",
        "final_semantic_endpoint_diff_edge_cosine_mean",
        "delta_embedding_knn_label_purity",
        "delta_cosine_gap",
        "delta_semantic_endpoint_diff_edge_cosine_mean",
        "delta_semantic_endpoint_edge_cosine_gap",
        "test_acc",
        "test_macro_f1",
        "final_loss_sem",
    ]
    group_summary = (
        summary_df.groupby(["dataset", "run_group", "config_name"], dropna=False)[numeric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    group_summary.columns = ["_".join([str(x) for x in col if str(x)]) for col in group_summary.columns.to_flat_index()]

    verdicts: Dict[str, Any] = {}
    for dataset in ["actor", "chameleon"]:
        ds = group_summary[group_summary["dataset"] == dataset]
        if ds.empty:
            continue
        best_acc = ds.loc[ds["test_acc_mean"].idxmax()].to_dict()
        best_knn = ds.loc[ds["final_embedding_knn_label_purity_mean"].idxmax()].to_dict()
        soft_gate = ds[ds["config_name"] == "soft_gate_far005"]
        soft_topk = ds[ds["config_name"] == "soft_topk_far005"]
        controls = ds[ds["config_name"].isin(["single_x", "single_g", "emb_knn"])]
        best_control_acc = None if controls.empty else controls.loc[controls["test_acc_mean"].idxmax()].to_dict()
        verdicts[dataset] = {
            "highest_accuracy_config": best_acc.get("config_name"),
            "highest_accuracy_mean": best_acc.get("test_acc_mean"),
            "highest_knn_purity_config": best_knn.get("config_name"),
            "highest_knn_purity_mean": best_knn.get("final_embedding_knn_label_purity_mean"),
            "best_control_accuracy_config": None if best_control_acc is None else best_control_acc.get("config_name"),
            "best_control_accuracy_mean": None if best_control_acc is None else best_control_acc.get("test_acc_mean"),
            "soft_gate_accuracy_mean": None if soft_gate.empty else float(soft_gate["test_acc_mean"].iloc[0]),
            "soft_gate_knn_purity_mean": None if soft_gate.empty else float(soft_gate["final_embedding_knn_label_purity_mean"].iloc[0]),
            "soft_gate_self_confirmation_mean": None if soft_gate.empty else float(soft_gate["self_confirmation_rate_mean"].iloc[0]),
            "soft_gate_endpoint_diff_cosine_mean": (
                None if soft_gate.empty else float(soft_gate["final_semantic_endpoint_diff_edge_cosine_mean_mean"].iloc[0])
            ),
            "soft_topk_accuracy_mean": None if soft_topk.empty else float(soft_topk["test_acc_mean"].iloc[0]),
            "soft_topk_knn_purity_mean": None if soft_topk.empty else float(soft_topk["final_embedding_knn_label_purity_mean"].iloc[0]),
            "soft_topk_self_confirmation_mean": None if soft_topk.empty else float(soft_topk["self_confirmation_rate_mean"].iloc[0]),
            "soft_topk_endpoint_diff_cosine_mean": (
                None if soft_topk.empty else float(soft_topk["final_semantic_endpoint_diff_edge_cosine_mean_mean"].iloc[0])
            ),
        }

    correlations = {
        "self_confirmation_vs_semantic_purity": corr_with_n(summary_df, "self_confirmation_rate", "semantic_label_consistency"),
        "self_confirmation_vs_test_acc": corr_with_n(summary_df, "self_confirmation_rate", "test_acc"),
        "semantic_purity_vs_test_acc": corr_with_n(summary_df, "semantic_label_consistency", "test_acc"),
        "semantic_purity_vs_final_knn_purity": corr_with_n(
            summary_df,
            "semantic_label_consistency",
            "final_embedding_knn_label_purity",
        ),
        "endpoint_diff_cosine_vs_test_acc": corr_with_n(
            summary_df,
            "final_semantic_endpoint_diff_edge_cosine_mean",
            "test_acc",
        ),
    }
    per_dataset_correlations = {
        dataset: {
            "self_confirmation_vs_semantic_purity": corr_with_n(ds, "self_confirmation_rate", "semantic_label_consistency"),
            "self_confirmation_vs_test_acc": corr_with_n(ds, "self_confirmation_rate", "test_acc"),
            "semantic_purity_vs_test_acc": corr_with_n(ds, "semantic_label_consistency", "test_acc"),
            "semantic_purity_vs_final_knn_purity": corr_with_n(
                ds,
                "semantic_label_consistency",
                "final_embedding_knn_label_purity",
            ),
            "endpoint_diff_cosine_vs_test_acc": corr_with_n(
                ds,
                "final_semantic_endpoint_diff_edge_cosine_mean",
                "test_acc",
            ),
        }
        for dataset, ds in summary_df.groupby("dataset")
    }
    return {
        "group_summary": group_summary,
        "dataset_verdicts": verdicts,
        "correlations_spearman": correlations,
        "per_dataset_correlations_spearman": per_dataset_correlations,
        "note": (
            "标签只用于训练后诊断和 linear eval，不参与边构造、对比损失或配置自动选择。"
            " final_semantic_endpoint_diff_edge_cosine_mean 越高表示跨类语义边端点在表示空间越近，通常是负向信号。"
            " 本批次按用户要求只跑 Actor/Chameleon，Squirrel 正例参照暂缓。"
            " emb_knn 的 epoch0 endpoint 诊断使用 x_repr 初始边，最终指标仍使用刷新后的 embedding 边。"
        ),
    }


def write_progress(results_dir: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    pd.DataFrame([scalar_summary_row(r) for r in rows]).to_csv(results_dir / "summary.csv", index=False)
    hist = [item for row in rows for item in history_rows(row)]
    pd.DataFrame(hist).to_csv(results_dir / "history.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--diagnostic_every", type=int, default=10)
    parser.add_argument("--splits", default="0,1,2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "acr_gcl" / "results" / f"gate0_geometry_{stamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    split_ids = [int(x) for x in args.splits.split(",") if x.strip()]
    rows: List[Dict[str, Any]] = []

    def record(dataset: str, config_name: str, split_id: int) -> None:
        run_group = RUN_GROUPS[(dataset, config_name)]
        run_id = f"{run_group}_{config_name}_s{split_id}"
        out = results_dir / f"{run_id}.json"
        cmd_args = [
            "--mode",
            "train",
            "--dataset",
            dataset,
            "--split_id",
            str(split_id),
            "--seed",
            str(split_id),
            "--epochs",
            str(args.epochs),
            "--diagnostic_every",
            str(args.diagnostic_every),
        ]
        cmd = py_cmd(cmd_args + CONFIGS[config_name] + ["--output", str(out), "--device", args.device, "--run_id", run_id])
        print(f"[run] {run_id}: {' '.join(cmd)}", flush=True)
        row = run_command(cmd, out, run_group=run_group, config_name=config_name, resume=args.resume)
        rows.append(row)
        write_progress(results_dir, rows)

    for split_id in split_ids:
        for dataset in ["actor", "chameleon"]:
            for config_name in ["single_x", "single_g", "emb_knn", "soft_topk_far005", "soft_gate_far005"]:
                record(dataset, config_name, split_id)

    summary_df = pd.DataFrame([scalar_summary_row(r) for r in rows])
    analysis = analyze(summary_df)
    analysis["group_summary"].to_csv(results_dir / "group_summary.csv", index=False)
    analysis_json = {
        "run_id": "G0-R010_to_G0-R015_analysis",
        "scope": "Gate 0 geometry diagnostics only: G0-R010 to G0-R015",
        "results_dir": str(results_dir),
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "dataset_verdicts": analysis["dataset_verdicts"],
        "correlations_spearman": analysis["correlations_spearman"],
        "per_dataset_correlations_spearman": analysis["per_dataset_correlations_spearman"],
        "note": analysis["note"],
    }
    (results_dir / "G0-R010_to_G0-R015_analysis.json").write_text(
        json.dumps(analysis_json, indent=2, ensure_ascii=False) + "\n"
    )
    bridge_summary = {
        "results_dir": str(results_dir),
        "scope": "Gate 0 G0-R010 to G0-R015 only; no G0-R016+, no M2/M3 main experiments",
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "summary_csv": str(results_dir / "summary.csv"),
        "history_csv": str(results_dir / "history.csv"),
        "group_summary_csv": str(results_dir / "group_summary.csv"),
        "analysis_json": str(results_dir / "G0-R010_to_G0-R015_analysis.json"),
        "squirrel_reference": "deferred_by_user_scope",
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(bridge_summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(bridge_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
