#!/usr/bin/env python3
"""Run ACR-GCL Gate 0 semantic loss/message-passing decoupling smoke G0-R016 to G0-R019 only."""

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


BASE_ACR_CONFIG = [
    "--variant",
    "acr_min",
    "--fusion_alpha_mode",
    "adaptive_global",
    "--sem_select_mode",
    "soft_topk",
    "--far_mode",
    "off",
    "--lambda_far",
    "0.0",
]


MODES = [
    ("G0-R016_current_both", "both", "Current both"),
    ("G0-R017_loss_only", "loss_only", "Loss-only"),
    ("G0-R018_graph_only", "graph_only", "Graph-only"),
    ("G0-R019_original_only", "off", "Original-only"),
]


SCALAR_FIELDS = [
    "run_id",
    "run_group",
    "config_name",
    "mode_label",
    "dataset",
    "variant",
    "split_id",
    "seed",
    "epochs",
    "semantic_usage_mode",
    "semantic_graph_enabled",
    "semantic_loss_enabled",
    "far_loss_enabled",
    "candidate_edges",
    "semantic_edges",
    "far_edges",
    "semantic_edges_per_node",
    "semantic_label_consistency",
    "semantic_cross_class_rate",
    "self_confirmation_rate",
    "final_embedding_knn_label_purity",
    "final_cosine_gap",
    "final_semantic_endpoint_edge_cosine_gap",
    "final_semantic_endpoint_diff_edge_cosine_mean",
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
    "cosine_gap",
    "semantic_endpoint_edge_cosine_gap",
    "semantic_endpoint_diff_edge_cosine_mean",
]


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def run_command(
    cmd: List[str],
    output: Path,
    run_group: str,
    config_name: str,
    mode_label: str,
    resume: bool = False,
) -> Dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if resume and output.exists():
        try:
            old = json.loads(output.read_text())
            if old.get("returncode") == 0:
                old["skipped_existing"] = True
                old.setdefault("run_group", run_group)
                old.setdefault("config_name", config_name)
                old.setdefault("mode_label", mode_label)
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
            "mode_label": mode_label,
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
            "mode_label": row.get("mode_label"),
            "dataset": row.get("dataset"),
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
    if metric in {"embedding_knn_label_purity", "embedding_knn_cross_class_rate", "cosine_gap"}:
        return "final_" + metric
    return None


def scalar_summary_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {field: row.get(field) for field in SCALAR_FIELDS if field in row}
    num_nodes = row.get("num_nodes") or 0
    if num_nodes:
        out["semantic_edges_per_node"] = float(row.get("semantic_edges", 0)) / float(num_nodes)
    for metric in HISTORY_METRICS:
        first_value = first_history_value(row, metric)
        out[f"epoch0_{metric}"] = first_value
        final_key = final_key_for_history_metric(metric)
        final_value = None if final_key is None else row.get(final_key)
        if first_value is not None and final_value is not None:
            out[f"delta_{metric}"] = float(final_value) - first_value
    return out


def analyze(summary_df: pd.DataFrame) -> Dict[str, Any]:
    by_mode = summary_df.set_index("config_name").to_dict(orient="index")

    def metric(mode: str, name: str) -> Optional[float]:
        value = by_mode.get(mode, {}).get(name)
        return None if pd.isna(value) else float(value)

    both_acc = metric("both", "test_acc")
    loss_acc = metric("loss_only", "test_acc")
    graph_acc = metric("graph_only", "test_acc")
    off_acc = metric("off", "test_acc")
    comparisons = {
        "loss_only_minus_both_acc": None if loss_acc is None or both_acc is None else loss_acc - both_acc,
        "graph_only_minus_both_acc": None if graph_acc is None or both_acc is None else graph_acc - both_acc,
        "off_minus_both_acc": None if off_acc is None or both_acc is None else off_acc - both_acc,
        "loss_only_minus_off_acc": None if loss_acc is None or off_acc is None else loss_acc - off_acc,
        "graph_only_minus_off_acc": None if graph_acc is None or off_acc is None else graph_acc - off_acc,
    }
    rows = summary_df.sort_values("test_acc", ascending=False).to_dict(orient="records")
    return {
        "ranked_by_accuracy": rows,
        "comparisons": comparisons,
        "note": (
            "本 smoke 关闭 E_far，用于隔离 semantic loss 与 semantic graph message passing。"
            " 标签只用于训练后诊断和 linear eval，不参与边构造、对比损失或配置选择。"
            " final_semantic_endpoint_diff_edge_cosine_mean 越高表示跨类语义边端点越近，通常是负向信号。"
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
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (
        PROJECT_ROOT / "experiments" / "acr_gcl" / "results" / f"gate0_decouple_smoke_{stamp}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for run_group, mode, mode_label in MODES:
        run_id = run_group
        out = results_dir / f"{run_id}.json"
        cmd_args = [
            "--mode",
            "train",
            "--dataset",
            "actor",
            "--split_id",
            "0",
            "--seed",
            "0",
            "--epochs",
            str(args.epochs),
            "--diagnostic_every",
            str(args.diagnostic_every),
            "--semantic_usage_mode",
            mode,
        ]
        cmd = py_cmd(cmd_args + BASE_ACR_CONFIG + ["--output", str(out), "--device", args.device, "--run_id", run_id])
        print(f"[run] {run_id}: {' '.join(cmd)}", flush=True)
        row = run_command(cmd, out, run_group=run_group, config_name=mode, mode_label=mode_label, resume=args.resume)
        rows.append(row)
        write_progress(results_dir, rows)

    summary_df = pd.DataFrame([scalar_summary_row(r) for r in rows])
    summary_df.to_csv(results_dir / "summary.csv", index=False)
    analysis = analyze(summary_df)
    analysis_json = {
        "run_id": "G0-R016_to_G0-R019_analysis",
        "scope": "Gate 0 decoupling smoke only: G0-R016 to G0-R019, Actor split0",
        "results_dir": str(results_dir),
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "analysis": analysis,
    }
    (results_dir / "G0-R016_to_G0-R019_analysis.json").write_text(
        json.dumps(analysis_json, indent=2, ensure_ascii=False) + "\n"
    )
    bridge_summary = {
        "results_dir": str(results_dir),
        "scope": "Gate 0 G0-R016 to G0-R019 only; no G0-R020+, no M2/M3 main experiments",
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "summary_csv": str(results_dir / "summary.csv"),
        "history_csv": str(results_dir / "history.csv"),
        "analysis_json": str(results_dir / "G0-R016_to_G0-R019_analysis.json"),
        "far_setting": "off_for_isolation",
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(bridge_summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(bridge_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
