#!/usr/bin/env python3
"""Run ACR-GCL Gate 0 offline edge-quality audit G0-R004 to G0-R009 only."""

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


CONTROL_CONFIGS = {
    "single_x": ["--variant", "single_x"],
    "single_g": ["--variant", "single_g"],
    "emb_knn": ["--variant", "emb_knn"],
}

ACR_CONFIGS = {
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
    "soft_topk_no_far": [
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
    ],
}


SCALAR_FIELDS = [
    "run_id",
    "run_group",
    "config_name",
    "dataset",
    "variant",
    "split_id",
    "seed",
    "num_nodes",
    "original_edges",
    "candidate_edges",
    "semantic_edges",
    "far_edges",
    "suspicious_edges",
    "effective_fusion_alpha",
    "teacher_overlap",
    "far_mode",
    "sem_select_mode",
    "tau_soft",
    "avg_semantic_degree",
    "avg_far_degree",
    "original_label_consistency",
    "original_cross_class_rate",
    "semantic_label_consistency",
    "semantic_cross_class_rate",
    "far_label_consistency",
    "far_cross_class_rate",
    "semantic_source_degree_cv",
    "semantic_source_degree_max_min_ratio",
    "semantic_empty_source_class_count",
    "semantic_pre_limit_edges",
    "returncode",
    "wall_sec",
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
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-60:]),
            "wall_sec": elapsed,
        }
    )
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{data['stdout_tail']}")
    return data


def bin_value(row: Dict[str, Any], key: str, bin_id: int, value_key: str) -> Optional[float]:
    bins = row.get(key)
    if not isinstance(bins, list):
        return None
    for item in bins:
        if isinstance(item, dict) and item.get("bin") == bin_id:
            value = item.get(value_key)
            return None if value is None else float(value)
    return None


def scalar_summary_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = {field: row.get(field) for field in SCALAR_FIELDS if field in row}
    out["candidate_bin4_label_consistency"] = bin_value(row, "candidate_soft_score_bins", 4, "label_consistency")
    out["candidate_bin4_edge_count"] = bin_value(row, "candidate_soft_score_bins", 4, "edge_count")
    out["semantic_pre_limit_bin4_label_consistency"] = bin_value(
        row,
        "semantic_pre_limit_soft_score_bins",
        4,
        "label_consistency",
    )
    out["semantic_pre_limit_bin4_edge_count"] = bin_value(row, "semantic_pre_limit_soft_score_bins", 4, "edge_count")
    candidate_edges = row.get("candidate_edges")
    if candidate_edges and out.get("candidate_bin4_edge_count") is not None:
        out["candidate_bin4_fraction"] = float(out["candidate_bin4_edge_count"]) / float(candidate_edges)
    return out


def score_bin_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        for source_key, source_name in [
            ("candidate_soft_score_bins", "candidate"),
            ("semantic_pre_limit_soft_score_bins", "semantic_pre_limit"),
        ]:
            bins = row.get(source_key)
            if not isinstance(bins, list):
                continue
            for item in bins:
                if not isinstance(item, dict):
                    continue
                score_range = item.get("score_range") or [None, None]
                out.append(
                    {
                        "run_id": row.get("run_id"),
                        "run_group": row.get("run_group"),
                        "config_name": row.get("config_name"),
                        "dataset": row.get("dataset"),
                        "split_id": row.get("split_id"),
                        "source": source_name,
                        "bin": item.get("bin"),
                        "score_min": score_range[0],
                        "score_max": score_range[1],
                        "edge_count": item.get("edge_count"),
                        "label_consistency": item.get("label_consistency"),
                    }
                )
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
        "original_label_consistency",
        "semantic_label_consistency",
        "semantic_cross_class_rate",
        "far_label_consistency",
        "teacher_overlap",
        "effective_fusion_alpha",
        "avg_semantic_degree",
        "semantic_source_degree_cv",
        "semantic_source_degree_max_min_ratio",
        "candidate_bin4_fraction",
        "candidate_bin4_label_consistency",
    ]
    group_summary = (
        summary_df.groupby(["dataset", "run_group", "config_name"], dropna=False)[numeric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    group_summary.columns = ["_".join([str(x) for x in col if str(x)]) for col in group_summary.columns.to_flat_index()]

    verdicts: Dict[str, Any] = {}
    control_group_by_dataset = {
        "actor": "G0-R004_actor_controls",
        "chameleon": "G0-R006_chameleon_controls",
    }
    acr_group_by_dataset = {
        "actor": "G0-R005_actor_acr",
        "chameleon": "G0-R007_chameleon_acr",
    }
    for dataset in ["actor", "chameleon"]:
        ds = group_summary[group_summary["dataset"] == dataset]
        if ds.empty:
            continue
        control = ds[ds["run_group"] == control_group_by_dataset[dataset]]
        acr = ds[ds["run_group"] == acr_group_by_dataset[dataset]]
        original_mean = float(summary_df[summary_df["dataset"] == dataset]["original_label_consistency"].mean())
        best_control = None
        if not control.empty:
            idx = control["semantic_label_consistency_mean"].idxmax()
            best_control = control.loc[idx].to_dict()
        best_acr = None
        if not acr.empty:
            idx = acr["semantic_label_consistency_mean"].idxmax()
            best_acr = acr.loc[idx].to_dict()
        best_acr_mean = None if best_acr is None else best_acr.get("semantic_label_consistency_mean")
        best_control_mean = None if best_control is None else best_control.get("semantic_label_consistency_mean")
        verdicts[dataset] = {
            "original_label_consistency_mean": original_mean,
            "highest_purity_control_config_diagnostic": None if best_control is None else best_control.get("config_name"),
            "highest_purity_control_semantic_label_consistency_mean": best_control_mean,
            "highest_purity_acr_config_diagnostic": None if best_acr is None else best_acr.get("config_name"),
            "highest_purity_acr_semantic_label_consistency_mean": best_acr_mean,
            "best_acr_minus_original": None if best_acr_mean is None else float(best_acr_mean - original_mean),
            "best_acr_minus_best_control": (
                None if best_acr_mean is None or best_control_mean is None else float(best_acr_mean - best_control_mean)
            ),
            "highest_purity_control_avg_semantic_degree_mean": (
                None if best_control is None else best_control.get("avg_semantic_degree_mean")
            ),
            "best_acr_avg_semantic_degree_mean": None if best_acr is None else best_acr.get("avg_semantic_degree_mean"),
            "best_acr_degree_cv_mean": None if best_acr is None else best_acr.get("semantic_source_degree_cv_mean"),
        }

    main_acr = summary_df[
        (summary_df["dataset"].isin(["actor", "chameleon"]))
        & (summary_df["config_name"].isin(ACR_CONFIGS.keys()))
    ]
    proxy_correlations = {
        proxy: corr_with_n(main_acr, proxy, "semantic_label_consistency")
        for proxy in [
            "teacher_overlap",
            "effective_fusion_alpha",
            "avg_semantic_degree",
            "semantic_source_degree_cv",
            "candidate_bin4_fraction",
        ]
    }

    return {
        "group_summary": group_summary,
        "dataset_verdicts": verdicts,
        "proxy_correlations_spearman": proxy_correlations,
        "note": "所有 label consistency 只用于离线诊断，不参与边构造、训练或配置自动选择。",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--splits", default="0,1,2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "acr_gcl" / "results" / f"gate0_edge_audit_{stamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    split_ids = [int(x) for x in args.splits.split(",") if x.strip()]
    rows: List[Dict[str, Any]] = []

    def record(run_id: str, run_group: str, config_name: str, dataset: str, split_id: int, config_args: List[str]) -> None:
        out = results_dir / f"{run_id}.json"
        cmd_args = [
            "--mode",
            "candidate_sanity",
            "--dataset",
            dataset,
            "--split_id",
            str(split_id),
            "--seed",
            str(split_id),
        ]
        cmd = py_cmd(cmd_args + config_args + ["--output", str(out), "--device", args.device, "--run_id", run_id])
        print(f"[run] {run_id}: {' '.join(cmd)}", flush=True)
        row = run_command(cmd, out, run_group=run_group, config_name=config_name, resume=args.resume)
        rows.append(row)
        pd.DataFrame([scalar_summary_row(r) for r in rows]).to_csv(results_dir / "summary.csv", index=False)
        pd.DataFrame(score_bin_rows(rows)).to_csv(results_dir / "score_bins.csv", index=False)

    for split_id in split_ids:
        for config_name, config_args in CONTROL_CONFIGS.items():
            record(
                f"G0-R004_actor_{config_name}_s{split_id}",
                "G0-R004_actor_controls",
                config_name,
                "actor",
                split_id,
                config_args,
            )
        for config_name, config_args in ACR_CONFIGS.items():
            record(
                f"G0-R005_actor_{config_name}_s{split_id}",
                "G0-R005_actor_acr",
                config_name,
                "actor",
                split_id,
                config_args,
            )
        for config_name, config_args in CONTROL_CONFIGS.items():
            record(
                f"G0-R006_chameleon_{config_name}_s{split_id}",
                "G0-R006_chameleon_controls",
                config_name,
                "chameleon",
                split_id,
                config_args,
            )
        for config_name, config_args in ACR_CONFIGS.items():
            record(
                f"G0-R007_chameleon_{config_name}_s{split_id}",
                "G0-R007_chameleon_acr",
                config_name,
                "chameleon",
                split_id,
                config_args,
            )
        for config_name in ["soft_topk_far005", "soft_gate_far005"]:
            record(
                f"G0-R008_squirrel_{config_name}_s{split_id}",
                "G0-R008_squirrel_reference",
                config_name,
                "squirrel",
                split_id,
                ACR_CONFIGS[config_name],
            )

    summary_df = pd.DataFrame([scalar_summary_row(r) for r in rows])
    analysis = analyze(summary_df)
    analysis["group_summary"].to_csv(results_dir / "group_summary.csv", index=False)
    analysis_json = {
        "run_id": "G0-R009",
        "scope": "Gate 0 offline edge-quality audit only: G0-R004 to G0-R009",
        "results_dir": str(results_dir),
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "dataset_verdicts": analysis["dataset_verdicts"],
        "proxy_correlations_spearman": analysis["proxy_correlations_spearman"],
        "note": analysis["note"],
    }
    (results_dir / "G0-R009_analysis.json").write_text(json.dumps(analysis_json, indent=2, ensure_ascii=False) + "\n")
    bridge_summary = {
        "results_dir": str(results_dir),
        "scope": "Gate 0 G0-R004 to G0-R009 only; no M2/M3",
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "summary_csv": str(results_dir / "summary.csv"),
        "group_summary_csv": str(results_dir / "group_summary.csv"),
        "score_bins_csv": str(results_dir / "score_bins.csv"),
        "analysis_json": str(results_dir / "G0-R009_analysis.json"),
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(bridge_summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(bridge_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
