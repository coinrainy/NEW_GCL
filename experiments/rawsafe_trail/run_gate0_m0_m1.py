#!/usr/bin/env python3
"""Run RawSafe TRAIL-SSL Gate 0 M0/M1 pilot."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / "rawsafe_trail_pilot.py"
REFINE_DIR = PROJECT_ROOT / "refine-logs"

NO_TRAIN_VARIANTS = [
    "raw_x",
    "prop_x1",
    "sign_x012",
    "trail_x0_4",
    "trail_plus_diff",
    "raw_plus_trail_diff",
]
M0_VARIANTS = NO_TRAIN_VARIANTS + ["raw_mae", "rawsafe_trail"]
M1_VARIANTS = NO_TRAIN_VARIANTS + ["raw_mae", "graphmae_lite", "learned_prop_coeff", "rawsafe_trail"]
CANONICAL_DATASETS = ["cora", "citeseer", "actor", "chameleon", "squirrel"]
CANONICAL_SEEDS = [0, 1, 2]
HETERO_DATASETS = {"actor", "chameleon", "squirrel"}


def split_csv(value: str) -> List[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def run_command(cmd: List[str], output: Path, resume: bool) -> Dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if resume and output.exists():
        try:
            old = json.loads(output.read_text())
            complete_train = old.get("returncode", 0) == 0 and "test_acc" in old
            complete_sanity = old.get("returncode", 0) == 0 and old.get("mode") == "data_sanity"
            if complete_train or complete_sanity:
                old["skipped_existing"] = True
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
    data: Dict[str, Any] = {}
    if output.exists():
        try:
            data = json.loads(output.read_text())
        except Exception:
            data = {}
    data.update(
        {
            "returncode": proc.returncode,
            "command": " ".join(cmd),
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-120:]),
            "wall_sec": elapsed,
        }
    )
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{data['stdout_tail']}")
    return data


def load_existing_rows(results_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name in {"bridge_summary.json", "gate_verdict.json"}:
            continue
        try:
            data = json.loads(path.read_text())
            data.setdefault("run_id", path.stem)
            rows.append(data)
        except Exception:
            continue
    return rows


def record(
    rows: List[Dict[str, Any]],
    results_dir: Path,
    run_id: str,
    cmd_args: List[str],
    device: str,
    resume: bool,
) -> None:
    out = results_dir / f"{run_id}.json"
    cmd = py_cmd(cmd_args + ["--output", str(out), "--device", device, "--run_id", run_id])
    print(f"[run] {run_id}: {' '.join(cmd)}", flush=True)
    row = run_command(cmd, out, resume=resume)
    row["run_id"] = run_id
    rows.append(row)
    pd.DataFrame(rows).to_csv(results_dir / "summary.csv", index=False)


def run_data_sanity(
    rows: List[Dict[str, Any]],
    results_dir: Path,
    args: argparse.Namespace,
    datasets: Iterable[str],
    seeds: Iterable[int],
    prefix: str,
) -> None:
    for dataset in datasets:
        for seed in seeds:
            record(
                rows,
                results_dir,
                f"{prefix}_SANITY_{dataset}_s{seed}",
                [
                    "--mode",
                    "data_sanity",
                    "--dataset",
                    dataset,
                    "--split_id",
                    str(seed),
                    "--seed",
                    str(seed),
                ],
                args.device,
                args.resume,
            )


def run_train_grid(
    rows: List[Dict[str, Any]],
    results_dir: Path,
    args: argparse.Namespace,
    datasets: Iterable[str],
    seeds: Iterable[int],
    variants: Iterable[str],
    prefix: str,
    epochs: int,
) -> None:
    for dataset in datasets:
        for seed in seeds:
            split_id = seed
            for variant in variants:
                cmd_args = [
                    "--mode",
                    "train",
                    "--dataset",
                    dataset,
                    "--variant",
                    variant,
                    "--split_id",
                    str(split_id),
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(epochs),
                    "--trail_project_dim",
                    str(args.trail_project_dim),
                ]
                record(
                    rows,
                    results_dir,
                    f"{prefix}_{dataset}_s{seed}_{variant}",
                    cmd_args,
                    args.device,
                    args.resume,
                )


def run_m0(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace) -> None:
    run_data_sanity(rows, results_dir, args, ["cora", "actor"], [0], "RST-M0")
    run_train_grid(rows, results_dir, args, ["cora", "actor"], [0], M0_VARIANTS, "RST-M0", args.m0_epochs)


def run_m1(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, seeds: Iterable[int]) -> None:
    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    seed_list = list(seeds)
    run_data_sanity(rows, results_dir, args, datasets, seed_list, "RST-M1")
    run_train_grid(rows, results_dir, args, datasets, seed_list, M1_VARIANTS, "RST-M1", args.epochs)


def result_complete(row: Dict[str, Any], min_epochs: int) -> bool:
    if row.get("returncode", 0) != 0 or "test_acc" not in row:
        return False
    variant = row.get("variant")
    if variant in NO_TRAIN_VARIANTS:
        return True
    return int(row.get("epochs", 0)) >= min_epochs


def m0_sanity_verdict(rows: List[Dict[str, Any]], min_epochs: int) -> Dict[str, Any]:
    sanity_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("RST-M0_SANITY_")
        and r.get("returncode", 0) == 0
        and r.get("mode") == "data_sanity"
    ]
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("RST-M0_") and result_complete(r, min_epochs)
    ]
    expected_sanity = 2
    expected_train = 2 * len(M0_VARIANTS)
    if len(sanity_rows) >= expected_sanity and len(train_rows) >= expected_train:
        return {
            "verdict": "M0-SANITY-PASS",
            "reason": f"M0 completed {len(sanity_rows)}/{expected_sanity} data checks and {len(train_rows)}/{expected_train} train/eval runs.",
            "dataset_summary": [],
            "pairs": [],
        }
    return {
        "verdict": "M0-SANITY-BLOCKED",
        "reason": f"M0 has only {len(sanity_rows)}/{expected_sanity} data checks and {len(train_rows)}/{expected_train} train/eval runs.",
        "dataset_summary": [],
        "pairs": [],
    }


def analyze_rows(rows: List[Dict[str, Any]], min_epochs: int, expected_datasets: List[str], expected_seeds: List[int]) -> Dict[str, Any]:
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("RST-M1_")
        and not r.get("run_id", "").startswith("RST-M1_SANITY_")
        and result_complete(r, min_epochs)
    ]
    by_key: Dict[tuple, Dict[str, Dict[str, Any]]] = {}
    for row in train_rows:
        key = (row["dataset"], int(row["split_id"]), int(row["seed"]))
        by_key.setdefault(key, {})[row["variant"]] = row
    expected_keys = [(dataset, seed, seed) for dataset in expected_datasets for seed in expected_seeds]
    missing: List[str] = []
    for dataset, split_id, seed in expected_keys:
        variants = by_key.get((dataset, split_id, seed), {})
        missing_variants = [variant for variant in M1_VARIANTS if variant not in variants or "test_acc" not in variants[variant]]
        if missing_variants:
            missing.append(f"{dataset}/split{split_id}/seed{seed}: {','.join(missing_variants)}")
    if missing:
        return {
            "verdict": "M1-INCOMPLETE",
            "reason": f"Missing required M1 results for {len(missing)} dataset/split/seed cells. No Gate0 PASS/FAIL is allowed.",
            "expected_train_runs": len(expected_keys) * len(M1_VARIANTS),
            "completed_train_runs": len(train_rows),
            "missing_cells": missing,
            "dataset_summary": [],
            "pairs": [],
        }

    per_run: List[Dict[str, Any]] = []
    for dataset, split_id, seed in expected_keys:
        variants = by_key[(dataset, split_id, seed)]
        direct_best = max(float(variants[v]["test_acc"]) for v in NO_TRAIN_VARIANTS)
        direct_best_name = max(NO_TRAIN_VARIANTS, key=lambda v: float(variants[v]["test_acc"]))
        ssl_best = max(float(variants[v]["test_acc"]) for v in ["raw_mae", "graphmae_lite"])
        rawsafe = variants["rawsafe_trail"]
        learned_prop = variants["learned_prop_coeff"]
        raw_x = variants["raw_x"]
        h_raw_only = rawsafe.get("h_raw_only_test_acc")
        actor_raw_ref = max(float(raw_x["test_acc"]), float(h_raw_only if h_raw_only is not None else raw_x["test_acc"]))
        per_run.append(
            {
                "dataset": dataset,
                "split_id": split_id,
                "seed": seed,
                "rawsafe_acc": float(rawsafe["test_acc"]),
                "direct_best_acc": direct_best,
                "direct_best_variant": direct_best_name,
                "raw_x_acc": float(raw_x["test_acc"]),
                "raw_mae_acc": float(variants["raw_mae"]["test_acc"]),
                "graphmae_lite_acc": float(variants["graphmae_lite"]["test_acc"]),
                "learned_prop_coeff_acc": float(learned_prop["test_acc"]),
                "h_raw_only_acc": h_raw_only,
                "h_trail_only_acc": rawsafe.get("h_trail_only_test_acc"),
                "delta_vs_direct_best_pp": 100.0 * (float(rawsafe["test_acc"]) - direct_best),
                "delta_vs_ssl_best_pp": 100.0 * (float(rawsafe["test_acc"]) - ssl_best),
                "delta_vs_learned_prop_pp": 100.0 * (float(rawsafe["test_acc"]) - float(learned_prop["test_acc"])),
                "actor_delta_vs_raw_ref_pp": 100.0 * (float(rawsafe["test_acc"]) - actor_raw_ref) if dataset == "actor" else None,
            }
        )

    df = pd.DataFrame(per_run)
    dataset_rows: List[Dict[str, Any]] = []
    for dataset in expected_datasets:
        rows_for_dataset = [r for r in train_rows if r["dataset"] == dataset]
        means = {
            variant: float(np.mean([float(r["test_acc"]) for r in rows_for_dataset if r["variant"] == variant]))
            for variant in M1_VARIANTS
        }
        direct_best_variant = max(NO_TRAIN_VARIANTS, key=lambda v: means[v])
        ssl_best_variant = max(["raw_mae", "graphmae_lite"], key=lambda v: means[v])
        rawsafe_rows = [r for r in rows_for_dataset if r["variant"] == "rawsafe_trail"]
        h_raw_values = [float(r["h_raw_only_test_acc"]) for r in rawsafe_rows if r.get("h_raw_only_test_acc") is not None]
        h_trail_values = [float(r["h_trail_only_test_acc"]) for r in rawsafe_rows if r.get("h_trail_only_test_acc") is not None]
        h_raw_mean = float(np.mean(h_raw_values)) if h_raw_values else float("nan")
        h_trail_mean = float(np.mean(h_trail_values)) if h_trail_values else float("nan")
        actor_ref = max(means["raw_x"], h_raw_mean) if dataset == "actor" else float("nan")
        dataset_rows.append(
            {
                "dataset": dataset,
                "runs": len([r for r in rows_for_dataset if r["variant"] == "rawsafe_trail"]),
                "rawsafe_acc": means["rawsafe_trail"],
                "direct_best_acc": means[direct_best_variant],
                "direct_best_variant": direct_best_variant,
                "ssl_best_acc": means[ssl_best_variant],
                "ssl_best_variant": ssl_best_variant,
                "raw_x_acc": means["raw_x"],
                "raw_mae_acc": means["raw_mae"],
                "graphmae_lite_acc": means["graphmae_lite"],
                "learned_prop_coeff_acc": means["learned_prop_coeff"],
                "h_raw_only_acc": h_raw_mean,
                "h_trail_only_acc": h_trail_mean,
                "delta_vs_direct_best_pp": 100.0 * (means["rawsafe_trail"] - means[direct_best_variant]),
                "delta_vs_ssl_best_pp": 100.0 * (means["rawsafe_trail"] - means[ssl_best_variant]),
                "delta_vs_learned_prop_pp": 100.0 * (means["rawsafe_trail"] - means["learned_prop_coeff"]),
                "actor_delta_vs_raw_ref_pp": 100.0 * (means["rawsafe_trail"] - actor_ref) if dataset == "actor" else None,
            }
        )
    ds = pd.DataFrame(dataset_rows)
    dataset_summary = ds.to_dict(orient="records")
    mean_vs_direct = float(ds["delta_vs_direct_best_pp"].mean())
    mean_vs_ssl = float(ds["delta_vs_ssl_best_pp"].mean())
    mean_vs_prop = float(ds["delta_vs_learned_prop_pp"].mean())
    datasets_not_worse = int((ds["delta_vs_direct_best_pp"] >= -0.3).sum())
    min_vs_direct = float(ds["delta_vs_direct_best_pp"].min())
    actor_rows = ds[ds["dataset"] == "actor"]
    actor_delta_raw = float(actor_rows["actor_delta_vs_raw_ref_pp"].iloc[0]) if not actor_rows.empty else float("nan")
    hetero = ds[ds["dataset"].isin(HETERO_DATASETS)]
    hetero_positive = int((hetero["delta_vs_direct_best_pp"] > 0.0).sum())

    pass_gate = (
        mean_vs_direct >= 1.0
        and datasets_not_worse >= 4
        and actor_delta_raw >= -0.3
        and mean_vs_ssl >= 1.0
    )
    if pass_gate:
        verdict = "Gate0-PASS"
        reason = "RawSafe TRAIL passed strict accuracy Gate0 versus direct and MAE controls."
    else:
        verdict = "Gate0-FAIL"
        fail_bits = []
        if mean_vs_direct < 1.0:
            fail_bits.append(f"mean vs direct best {mean_vs_direct:.3f} pp < +1.0")
        if datasets_not_worse < 4:
            fail_bits.append(f"only {datasets_not_worse}/5 datasets within -0.3 pp of direct best")
        if actor_delta_raw < -0.3:
            fail_bits.append(f"Actor raw-safe condition failed ({actor_delta_raw:.3f} pp)")
        if mean_vs_ssl < 1.0:
            fail_bits.append(f"mean vs raw/GraphMAE-lite {mean_vs_ssl:.3f} pp < +1.0")
        reason = "Strict Gate0 failed: " + "; ".join(fail_bits)

    return {
        "verdict": verdict,
        "reason": reason,
        "num_runs": len(per_run),
        "num_datasets": int(ds.shape[0]),
        "mean_delta_vs_direct_best_pp": mean_vs_direct,
        "mean_delta_vs_ssl_best_pp": mean_vs_ssl,
        "mean_delta_vs_learned_prop_pp": mean_vs_prop,
        "datasets_not_worse_than_direct_minus_0_3pp": datasets_not_worse,
        "min_dataset_delta_vs_direct_best_pp": min_vs_direct,
        "actor_delta_vs_raw_or_hraw_pp": actor_delta_raw,
        "hetero_positive_datasets_vs_direct": hetero_positive,
        "pairs": per_run,
        "dataset_summary": dataset_summary,
    }


def format_float(value: Any, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def next_command(verdict: str, results_dir: Path, device: str) -> str:
    if verdict == "M0-SANITY-PASS":
        return f"python experiments/rawsafe_trail/run_gate0_m0_m1.py --stage m1 --results_dir {results_dir} --device {device} --resume"
    if verdict in {"M0-SANITY-BLOCKED", "M1-INCOMPLETE"}:
        return f"python experiments/rawsafe_trail/run_gate0_m0_m1.py --stage auto --results_dir {results_dir} --device {device} --resume"
    if verdict == "Gate0-PASS":
        return (
            "[$result-to-claim](/root/aris_repo/skills/skills-codex/result-to-claim/SKILL.md) "
            "基于 RawSafe TRAIL-SSL Gate 0 结果判断正向方法 claims 是否被支持，并决定是否进入 M1-Abl。"
        )
    if verdict == "Gate0-FAIL":
        return (
            "[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) "
            "RawSafe TRAIL-SSL Gate 0 失败后，停止该路线并切换到新的图节点分类正向方法 idea。"
        )
    return f"python experiments/rawsafe_trail/run_gate0_m0_m1.py --stage m0 --results_dir {results_dir} --device {device} --resume"


def write_results(verdict: Dict[str, Any], results_dir: Path, command: str) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    (results_dir / "gate_verdict.json").write_text(json.dumps({**verdict, "next_command": command}, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# RawSafe TRAIL-SSL Gate 0 Results",
        "",
        "**Date**: 2026-06-20",
        f"**Results dir**: `{results_dir}`",
        f"**Verdict**: **{verdict['verdict']}**",
        f"**Reason**: {verdict['reason']}",
        "",
        "## Accuracy Gate Summary",
        "",
        "| Dataset | Runs | RawSafe | Direct Best | Best Direct Variant | Delta Direct (pp) | Raw X | RawMAE | GraphMAE-lite | Learned PROP | h_raw only | h_trail only |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in verdict.get("dataset_summary", []):
        lines.append(
            "| {dataset} | {runs} | {rawsafe} | {direct} | {direct_variant} | {delta_direct} | {raw_x} | {raw_mae} | {graphmae} | {prop} | {h_raw} | {h_trail} |".format(
                dataset=row["dataset"],
                runs=int(row["runs"]),
                rawsafe=format_float(row.get("rawsafe_acc")),
                direct=format_float(row.get("direct_best_acc")),
                direct_variant=row.get("direct_best_variant", "NA"),
                delta_direct=format_float(row.get("delta_vs_direct_best_pp"), 3),
                raw_x=format_float(row.get("raw_x_acc")),
                raw_mae=format_float(row.get("raw_mae_acc")),
                graphmae=format_float(row.get("graphmae_lite_acc")),
                prop=format_float(row.get("learned_prop_coeff_acc")),
                h_raw=format_float(row.get("h_raw_only_acc")),
                h_trail=format_float(row.get("h_trail_only_acc")),
            )
        )
    lines.extend(
        [
            "",
            "## Strict Gate Rule",
            "",
            "- PASS requires macro mean RawSafe minus per-dataset direct best >= +1.0 pp.",
            "- At least 4/5 datasets must be no worse than direct best by more than -0.3 pp.",
            "- Actor RawSafe must not fall below `raw_x` or trained `h_raw_only` by more than -0.3 pp.",
            "- Macro mean must beat `raw_mae` / `graphmae_lite` by >= +1.0 pp.",
            "- `learned_prop_coeff` is reported as a PROP-style pressure test but is not a hard PASS condition in the written M1 criteria.",
            "- `test_acc` is decisive; mechanism metrics cannot override this gate.",
            "",
            "## Decision",
            "",
        ]
    )
    if verdict["verdict"] == "Gate0-FAIL":
        lines.append("RawSafe TRAIL-SSL stops here under the current project rule. Do not run full main experiments, strong baseline matrices, or diagnostic/negative-result supplements.")
    elif verdict["verdict"] == "Gate0-PASS":
        lines.append("RawSafe TRAIL-SSL passed the Gate0 pilot. Run result-to-claim before any M1-Abl or larger validation.")
    elif verdict["verdict"] == "M0-SANITY-PASS":
        lines.append("M0 sanity passed. This is not a Gate0 accuracy verdict; proceed to M1.")
    elif verdict["verdict"] == "M1-INCOMPLETE":
        lines.append("M1 is incomplete. Resume the runner; no PASS/FAIL decision is valid yet.")
    else:
        lines.append("M0 is blocked. Fix implementation/evaluator issues before M1.")
    lines.extend(["", "## 下一步命令", "", "```text", command, "```", ""])
    content = "\n".join(lines)
    (REFINE_DIR / f"EXPERIMENT_RESULTS_{stamp}.md").write_text(content)
    (REFINE_DIR / "EXPERIMENT_RESULTS.md").write_text(content)


def write_tracker(verdict: Dict[str, Any], results_dir: Path, device: str) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    done_gate = verdict["verdict"] in {"Gate0-PASS", "Gate0-FAIL"}
    m0_done = verdict["verdict"] in {"M0-SANITY-PASS", "M1-INCOMPLETE"} or done_gate
    m0_status = "DONE" if m0_done else "BLOCKED"
    m1_status = "DONE" if done_gate else ("PENDING" if m0_done else "BLOCKED")
    decision_status = "DONE" if done_gate else "PENDING"
    command = next_command(verdict["verdict"], results_dir, device)
    lines = [
        "# Experiment Tracker: RawSafe TRAIL-SSL Gate 0",
        "",
        "**Date**: 2026-06-20",
        f"**Current verdict**: {verdict['verdict']}",
        "",
        "| Run ID | Block | Dataset | Variant | Status | Notes |",
        "|---|---|---|---|---|---|",
        f"| RST-M0 | M0 sanity | Cora/Actor | {len(M0_VARIANTS)} systems | {m0_status} | sanity-first stage |",
        f"| RST-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | {len(M1_VARIANTS)} systems | {m1_status} | {verdict['reason']} |",
        f"| RST-M1-DECISION | decision | aggregate | all | {decision_status} | mean vs direct {format_float(verdict.get('mean_delta_vs_direct_best_pp'), 3)} pp |",
        "| RST-M1-ABL | novelty ablation | conditional | branch/bottleneck variants | NOT-RUN | outside requested M0/M1 pilot; only after PASS/result-to-claim |",
        "",
        "## 下一步命令",
        "",
        "```text",
        command,
        "```",
    ]
    content = "\n".join(lines) + "\n"
    (REFINE_DIR / f"EXPERIMENT_TRACKER_{stamp}.md").write_text(content)
    (REFINE_DIR / "EXPERIMENT_TRACKER.md").write_text(content)


def write_bridge_summary(results_dir: Path, rows: List[Dict[str, Any]], verdict: Dict[str, Any], command: str) -> None:
    summary = {
        "results_dir": str(results_dir),
        "summary_csv": str(results_dir / "summary.csv"),
        "num_result_files": len(rows),
        "verdict": verdict["verdict"],
        "reason": verdict["reason"],
        "mean_delta_vs_direct_best_pp": verdict.get("mean_delta_vs_direct_best_pp"),
        "mean_delta_vs_ssl_best_pp": verdict.get("mean_delta_vs_ssl_best_pp"),
        "mean_delta_vs_learned_prop_pp": verdict.get("mean_delta_vs_learned_prop_pp"),
        "next_command": command,
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["auto", "m0", "m1"], default="auto")
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", default="cora,citeseer,actor,chameleon,squirrel")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--m0_epochs", type=int, default=5)
    parser.add_argument("--trail_project_dim", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "rawsafe_trail" / "results" / f"gate0_{stamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(results_dir) if args.resume else []
    seeds = split_csv(args.seeds)
    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]

    if args.stage in {"auto", "m0"}:
        run_m0(rows, results_dir, args)
        rows = load_existing_rows(results_dir)
        m0_verdict = m0_sanity_verdict(rows, args.m0_epochs)
        if args.stage == "m0" or m0_verdict["verdict"] != "M0-SANITY-PASS":
            command = next_command(m0_verdict["verdict"], results_dir, args.device)
            write_results(m0_verdict, results_dir, command)
            write_tracker(m0_verdict, results_dir, args.device)
            write_bridge_summary(results_dir, rows, m0_verdict, command)
            return

    if args.stage in {"auto", "m1"}:
        run_m1(rows, results_dir, args, seeds)

    rows = load_existing_rows(results_dir)
    if args.stage == "m0":
        verdict = m0_sanity_verdict(rows, args.m0_epochs)
    else:
        verdict = analyze_rows(rows, args.epochs, datasets, seeds)
    command = next_command(verdict["verdict"], results_dir, args.device)
    write_results(verdict, results_dir, command)
    write_tracker(verdict, results_dir, args.device)
    write_bridge_summary(results_dir, rows, verdict, command)


if __name__ == "__main__":
    main()
