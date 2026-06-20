#!/usr/bin/env python3
"""Run BPMC Gate0 M0/M1 pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / "bpmc_gate0.py"
REFINE_DIR = PROJECT_ROOT / "refine-logs"

DEFAULT_DATASETS = ["cora", "citeseer", "actor", "chameleon", "squirrel"]
HETEROPHILY_DATASETS = {"actor", "chameleon", "squirrel"}
M0_VARIANTS = [
    "raw_x_lr",
    "basis_concat_lr",
    "gcn",
    "gat",
    "full_attention_ego",
    "bpmc_random_merge_k4",
    "bpmc_no_boundary_k4",
    "bpmc_full_k4",
]
M1_VARIANTS = [
    "raw_x_lr",
    "basis_concat_lr",
    "best_single_basis_block_lr",
    "gcn",
    "gat",
    "graphsage",
    "full_attention_ego",
    "bpmc_random_merge",
    "bpmc_no_boundary",
    "bpmc_consensus_only",
    "bpmc_boundary_only",
    "bpmc_full",
    "bpmc_k2",
    "bpmc_k4",
    "bpmc_k8",
]
NO_TRAIN_VARIANTS = {"raw_x_lr", "basis_concat_lr", "best_single_basis_block_lr"}


def split_str(value: str) -> List[str]:
    return [x.strip().lower() for x in value.split(",") if x.strip()]


def split_int(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def current_code_hash() -> str:
    h = hashlib.sha256()
    h.update(SCRIPT.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def result_complete(row: Dict[str, Any], min_epochs: int) -> bool:
    if row.get("returncode", 0) != 0 or "test_acc" not in row:
        return False
    if bool(row.get("nan_detected", False)):
        return False
    if row.get("variant") in NO_TRAIN_VARIANTS:
        return True
    return int(row.get("epochs", 0) or 0) >= min_epochs or int(row.get("epochs", 0) or 0) > 0


def finite_acc(row: Dict[str, Any]) -> bool:
    try:
        return bool(np.isfinite(float(row["test_acc"])))
    except Exception:
        return False


def run_command(cmd: List[str], output: Path, resume: bool) -> Dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if resume and output.exists():
        try:
            old = json.loads(output.read_text())
            complete_train = old.get("returncode", 0) == 0 and "test_acc" in old
            complete_sanity = old.get("returncode", 0) == 0 and old.get("mode") == "data_sanity"
            command_matches = old.get("command") == " ".join(cmd)
            hash_matches = old.get("runner_code_hash") == current_code_hash()
            clean = not bool(old.get("nan_detected", False))
            if (complete_train or complete_sanity) and command_matches and hash_matches and clean:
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
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-160:]),
            "wall_sec": float(elapsed),
            "runner_code_hash": current_code_hash(),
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
            row = json.loads(path.read_text())
            if bool(row.get("nan_detected", False)):
                continue
            row.setdefault("run_id", path.stem)
            rows.append(row)
        except Exception:
            continue
    return rows


def common_args(args: argparse.Namespace, epochs: int, selector: str) -> List[str]:
    return [
        "--epochs",
        str(epochs),
        "--patience",
        str(args.patience),
        "--hidden_dim",
        str(args.hidden_dim),
        "--dropout",
        str(args.dropout),
        "--lr",
        str(args.lr),
        "--weight_decay",
        str(args.weight_decay),
        "--grad_clip",
        str(args.grad_clip),
        "--edge_budget",
        str(args.edge_budget),
        "--selector",
        selector,
        "--ppr_steps",
        str(args.ppr_steps),
        "--ppr_alpha",
        str(args.ppr_alpha),
    ]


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
    rows[:] = [old for old in rows if old.get("run_id") != run_id]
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
                ["--mode", "data_sanity", "--dataset", dataset, "--split_id", str(seed), "--seed", str(seed)],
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
    selector: str,
) -> None:
    hparams = common_args(args, epochs, selector)
    for dataset in datasets:
        for seed in seeds:
            for variant in variants:
                record(
                    rows,
                    results_dir,
                    f"{prefix}_{dataset}_s{seed}_{variant}",
                    [
                        "--mode",
                        "train",
                        "--dataset",
                        dataset,
                        "--variant",
                        variant,
                        "--split_id",
                        str(seed),
                        "--seed",
                        str(seed),
                        *hparams,
                    ],
                    args.device,
                    args.resume,
                )


def run_m0(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, datasets: List[str]) -> None:
    run_data_sanity(rows, results_dir, args, datasets, [0], "BPMC-M0")
    run_train_grid(rows, results_dir, args, datasets, [0], M0_VARIANTS, "BPMC-M0", args.m0_epochs, args.selector)


def run_m1(
    rows: List[Dict[str, Any]],
    results_dir: Path,
    args: argparse.Namespace,
    datasets: List[str],
    seeds: List[int],
    selector: str,
    prefix: str,
) -> None:
    run_data_sanity(rows, results_dir, args, datasets, seeds, prefix)
    run_train_grid(rows, results_dir, args, datasets, seeds, M1_VARIANTS, prefix, args.epochs, selector)


def rows_by_dataset_seed_variant(
    rows: List[Dict[str, Any]],
    prefix: str,
    variants: List[str],
) -> Dict[tuple, Dict[str, Dict[str, Any]]]:
    out: Dict[tuple, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        rid = row.get("run_id", "")
        if not rid.startswith(prefix + "_") or "_SANITY_" in rid:
            continue
        if row.get("variant") not in variants or not finite_acc(row):
            continue
        key = (row["dataset"], int(row.get("split_id", 0)), int(row.get("seed", 0)))
        out.setdefault(key, {})[row["variant"]] = row
    return out


def rows_by_dataset_variant(rows: List[Dict[str, Any]], prefix: str, variants: List[str]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    by_key = rows_by_dataset_seed_variant(rows, prefix, variants)
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for (dataset, _split_id, _seed), present in by_key.items():
        out[dataset] = present
    return out


def m0_verdict(rows: List[Dict[str, Any]], datasets: List[str]) -> Dict[str, Any]:
    by_ds = rows_by_dataset_variant(rows, "BPMC-M0", M0_VARIANTS)
    missing: List[str] = []
    summary: List[Dict[str, Any]] = []
    for dataset in datasets:
        present = by_ds.get(dataset, {})
        miss = [variant for variant in M0_VARIANTS if variant not in present]
        if miss:
            missing.append(f"{dataset}: {','.join(miss)}")
            continue
        full = float(present["bpmc_full_k4"]["test_acc"])
        gcn = float(present["gcn"]["test_acc"])
        gat = float(present["gat"]["test_acc"])
        random_merge = float(present["bpmc_random_merge_k4"]["test_acc"])
        no_boundary = float(present["bpmc_no_boundary_k4"]["test_acc"])
        summary.append(
            {
                "dataset": dataset,
                "raw_x_lr": float(present["raw_x_lr"]["test_acc"]),
                "basis_concat_lr": float(present["basis_concat_lr"]["test_acc"]),
                "gcn": gcn,
                "gat": gat,
                "full_attention_ego": float(present["full_attention_ego"]["test_acc"]),
                "bpmc_random_merge_k4": random_merge,
                "bpmc_no_boundary_k4": no_boundary,
                "bpmc_full_k4": full,
                "delta_full_vs_best_gcn_gat_pp": 100.0 * (full - max(gcn, gat)),
                "delta_full_vs_random_pp": 100.0 * (full - random_merge),
                "delta_full_vs_no_boundary_pp": 100.0 * (full - no_boundary),
            }
        )
    if missing:
        return {"verdict": "M0-INCOMPLETE", "reason": "Missing M0 rows: " + "; ".join(missing), "dataset_summary": summary}
    df = pd.DataFrame(summary)
    full_not_worse = bool((df["delta_full_vs_best_gcn_gat_pp"] >= -0.5).all())
    mechanism = bool(((df["delta_full_vs_random_pp"] > 0.0) | (df["delta_full_vs_no_boundary_pp"] > 0.0)).all())
    if full_not_worse and mechanism:
        verdict = "M0-PASS"
        reason = "M0 passed: BPMC full is within -0.5pp of best GCN/GAT and beats at least one killer ablation."
    else:
        verdict = "M0-GATE-MISS"
        reason = (
            "M0 gate miss: "
            f"full_not_worse={full_not_worse}, mechanism_signal={mechanism}. "
            "Run Gate miss triage before deciding whether to stop."
        )
    return {"verdict": verdict, "reason": reason, "dataset_summary": summary}


def analyze_m1(rows: List[Dict[str, Any]], datasets: List[str], seeds: List[int], prefix: str = "BPMC-M1") -> Dict[str, Any]:
    by_key = rows_by_dataset_seed_variant(rows, prefix, M1_VARIANTS)
    missing: List[str] = []
    dataset_summary: List[Dict[str, Any]] = []
    macro_values: Dict[str, List[float]] = {variant: [] for variant in M1_VARIANTS}
    for dataset in datasets:
        seed_values: Dict[str, List[float]] = {variant: [] for variant in M1_VARIANTS}
        for seed in seeds:
            present = by_key.get((dataset, seed, seed), {})
            miss = [variant for variant in M1_VARIANTS if variant not in present]
            if miss:
                missing.append(f"{dataset}/split{seed}: {','.join(miss)}")
                continue
            for variant in M1_VARIANTS:
                seed_values[variant].append(float(present[variant]["test_acc"]))
        if any(len(vals) != len(seeds) for vals in seed_values.values()):
            continue
        values = {variant: float(np.mean(vals)) for variant, vals in seed_values.items()}
        for variant, value in values.items():
            macro_values[variant].append(value)
        direct_best = max(values["raw_x_lr"], values["basis_concat_lr"], values["best_single_basis_block_lr"])
        best_direct_name = max(["raw_x_lr", "basis_concat_lr", "best_single_basis_block_lr"], key=lambda v: values[v])
        full = values["bpmc_full"]
        row = {
            "dataset": dataset,
            "runs": len(seeds),
            "raw_x_lr": values["raw_x_lr"],
            "basis_concat_lr": values["basis_concat_lr"],
            "best_single_basis_block_lr": values["best_single_basis_block_lr"],
            "best_direct": direct_best,
            "best_direct_name": best_direct_name,
            "gcn": values["gcn"],
            "gat": values["gat"],
            "graphsage": values["graphsage"],
            "full_attention_ego": values["full_attention_ego"],
            "bpmc_full": full,
            "bpmc_k2": values["bpmc_k2"],
            "bpmc_k4": values["bpmc_k4"],
            "bpmc_k8": values["bpmc_k8"],
            "bpmc_random_merge": values["bpmc_random_merge"],
            "bpmc_no_boundary": values["bpmc_no_boundary"],
            "bpmc_consensus_only": values["bpmc_consensus_only"],
            "bpmc_boundary_only": values["bpmc_boundary_only"],
            "delta_full_vs_direct_best_pp": 100.0 * (full - direct_best),
            "delta_full_vs_full_attention_pp": 100.0 * (full - values["full_attention_ego"]),
            "delta_full_vs_random_pp": 100.0 * (full - values["bpmc_random_merge"]),
            "delta_full_vs_no_boundary_pp": 100.0 * (full - values["bpmc_no_boundary"]),
            "delta_full_vs_consensus_only_pp": 100.0 * (full - values["bpmc_consensus_only"]),
            "delta_full_vs_boundary_only_pp": 100.0 * (full - values["bpmc_boundary_only"]),
            "best_k_variant": max(["bpmc_k2", "bpmc_k4", "bpmc_k8"], key=lambda v: values[v]),
        }
        dataset_summary.append(row)
    if missing:
        return {
            "verdict": "M1-INCOMPLETE",
            "reason": f"Missing required M1 results for {len(missing)} datasets.",
            "missing_cells": missing,
            "dataset_summary": dataset_summary,
        }

    macro = {variant: float(np.mean(values)) for variant, values in macro_values.items()}
    df = pd.DataFrame(dataset_summary)
    macro_direct_best = float(df["best_direct"].mean())
    macro_full = float(macro["bpmc_full"])
    macro_delta_direct = 100.0 * (macro_full - macro_direct_best)
    improved = int((df["delta_full_vs_direct_best_pp"] > 0.0).sum())
    hetero_df = df[df["dataset"].isin(HETEROPHILY_DATASETS)]
    hetero_improved = int((hetero_df["delta_full_vs_direct_best_pp"] > 0.0).sum())
    full_beats_random = bool(macro_full > macro["bpmc_random_merge"])
    full_beats_no_boundary = bool(macro_full > macro["bpmc_no_boundary"])
    full_beats_attention = bool(macro_full > macro["full_attention_ego"])
    enough_datasets = improved >= (4 if len(datasets) >= 5 else max(1, len(datasets) - 1))
    enough_hetero = hetero_improved >= 2 if len(hetero_df) >= 3 else True

    pass_bits = [
        macro_delta_direct >= 0.5,
        enough_datasets,
        enough_hetero,
        full_beats_random,
        full_beats_no_boundary,
        full_beats_attention,
    ]
    formal_gate = len(seeds) >= 3 and "pubmed" in set(datasets)
    if all(pass_bits) and formal_gate:
        verdict = "Gate0-PASS"
        reason = "BPMC passed expanded Gate0."
    elif all(pass_bits):
        verdict = "M1-SMOKE-POSITIVE"
        reason = "BPMC split0 smoke is positive; expand to PubMed plus at least 3 splits/seeds before result-to-claim."
    else:
        fixable_signals: List[str] = []
        if full_beats_random or full_beats_no_boundary:
            fixable_signals.append("full BPMC beats at least one killer ablation")
        if macro_delta_direct >= -1.0:
            fixable_signals.append("macro mean is within 1pp of direct-control target")
        if improved >= 2:
            fixable_signals.append(f"{improved}/{len(datasets)} datasets beat direct best")
        if full_beats_attention:
            fixable_signals.append("full BPMC beats full-attention control")
        if fixable_signals:
            verdict = "Gate0-MISS-RESCUE-CANDIDATE"
            reason = "Gate0 missed, but bounded rescue is justified: " + "; ".join(fixable_signals)
        else:
            verdict = "Gate0-MISS-STOP"
            reason = (
                "Gate0 missed with no concrete fixable signal: full BPMC does not beat direct/full-attention/"
                "killer-ablation controls enough to justify rescue."
            )
    return {
        "verdict": verdict,
        "reason": reason,
        "datasets": datasets,
        "seeds": seeds,
        "macro_means": macro,
        "macro_direct_best": macro_direct_best,
        "macro_delta_full_vs_direct_best_pp": macro_delta_direct,
        "datasets_improved_vs_direct_best": improved,
        "heterophily_datasets_improved_vs_direct_best": hetero_improved,
        "macro_full_beats_random": full_beats_random,
        "macro_full_beats_no_boundary": full_beats_no_boundary,
        "macro_full_beats_full_attention": full_beats_attention,
        "dataset_summary": dataset_summary,
        "gate_policy": "Gate miss triggers bounded triage, max 2 minimal rescue iterations.",
    }


def next_command(
    verdict: str,
    results_dir: Path,
    device: str,
    datasets: List[str] | None = None,
    seeds: List[int] | None = None,
) -> str:
    dataset_arg = f"--datasets {','.join(datasets)}" if datasets else ""
    seed_arg = f"--seeds {','.join(str(s) for s in seeds)}" if seeds else ""
    if verdict == "M0-PASS":
        return f"python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage m1 --results_dir {results_dir} --device {device} --resume"
    if verdict == "M0-GATE-MISS":
        return "M0 missed. Run bounded triage/rescue before any M1 launch; do not auto-continue to M1."
    if verdict in {"M0-INCOMPLETE", "M1-INCOMPLETE"}:
        return f"python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage auto --results_dir {results_dir} --device {device} --resume"
    if verdict == "Gate0-PASS":
        return (
            "[$result-to-claim](/root/aris_repo/skills/skills-codex/result-to-claim/SKILL.md) "
            "基于 BPMC Gate0 结果判断正向方法 claims 是否被支持。"
        )
    if verdict == "M1-SMOKE-POSITIVE":
        return (
            f"python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage m1 "
            f"--results_dir {results_dir} --device {device} --include_pubmed --seeds 0,1,2 --resume"
        )
    if verdict == "Gate0-MISS-RESCUE-CANDIDATE":
        extra = " ".join(x for x in [dataset_arg, seed_arg] if x)
        return (
            f"python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage rescue1 "
            f"--results_dir {results_dir} --device {device} {extra} --resume"
        )
    return (
        "[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) "
        "BPMC Gate0/rescue 后仍无正向方法信号，停止或 pivot 到新的节点分类方法 idea。"
    )


def table_block(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```csv\n" + df.to_csv(index=False).strip() + "\n```"


def write_results(verdict: Dict[str, Any], results_dir: Path, command: str) -> None:
    payload = {**verdict, "next_command": command, "results_dir": str(results_dir)}
    (results_dir / "gate_verdict.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    title = "BPMC Gate0 Results"
    lines = [
        f"# {title}",
        "",
        f"**Date**: {time.strftime('%Y-%m-%d', time.localtime())}",
        f"**Results dir**: `{results_dir}`",
        f"**Verdict**: **{verdict['verdict']}**",
        "",
        "## Reason",
        "",
        verdict["reason"],
        "",
    ]
    if verdict.get("dataset_summary"):
        lines.extend(["## Dataset Summary", ""])
        lines.append(table_block(pd.DataFrame(verdict["dataset_summary"])))
        lines.append("")
    if verdict.get("macro_means"):
        lines.extend(["## Macro Means", ""])
        rows = [{"variant": k, "mean_test_acc": v} for k, v in sorted(verdict["macro_means"].items())]
        lines.append(table_block(pd.DataFrame(rows)))
        lines.append("")
    lines.extend(
        [
            "## Gate Miss Triage",
            "",
            verdict.get("gate_policy", "M0/M1 gate policy from EXPERIMENT_PLAN.md."),
            "",
            "## Next Command",
            "",
            "```text",
            command,
            "```",
            "",
        ]
    )
    result_md = "\n".join(lines)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    ts_path = REFINE_DIR / f"EXPERIMENT_RESULTS_{stamp}.md"
    latest_path = REFINE_DIR / "EXPERIMENT_RESULTS.md"
    ts_path.write_text(result_md, encoding="utf-8")
    latest_path.write_text(result_md, encoding="utf-8")
    (results_dir / "bridge_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["m0", "m1", "auto", "rescue1", "rescue2"], default="auto")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--include_pubmed", action="store_true")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--m0_epochs", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=300)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--edge_budget", type=int, default=4)
    parser.add_argument("--selector", choices=["raw", "degree_hybrid", "residual"], default="raw")
    parser.add_argument("--ppr_steps", type=int, default=8)
    parser.add_argument("--ppr_alpha", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = split_str(args.datasets)
    seeds = split_int(args.seeds)
    if args.include_pubmed and "pubmed" not in datasets:
        datasets.append("pubmed")
    if args.results_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        args.results_dir = Path("experiments/bpmc_message_coarsening/results") / f"gate0_{stamp}"
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(results_dir) if args.resume else []

    if args.stage in {"m0", "auto"}:
        run_m0(rows, results_dir, args, ["cora"])
        verdict = m0_verdict(rows, ["cora"])
        if args.stage == "m0" or verdict["verdict"] != "M0-PASS":
            command = next_command(verdict["verdict"], results_dir, args.device, ["cora"], [0])
            write_results(verdict, results_dir, command)
            print(json.dumps(verdict, indent=2, ensure_ascii=False))
            return
    if args.stage in {"m1", "auto"}:
        run_m1(rows, results_dir, args, datasets, seeds, args.selector, "BPMC-M1")
        verdict = analyze_m1(rows, datasets, seeds, "BPMC-M1")
        command = next_command(verdict["verdict"], results_dir, args.device, datasets, seeds)
        write_results(verdict, results_dir, command)
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
        return
    if args.stage == "rescue1":
        # Hypothesis: raw-feature cosine under-detects structural boundary evidence.
        run_m1(rows, results_dir, args, datasets, seeds, "degree_hybrid", "BPMC-RESCUE1")
        verdict = analyze_m1(rows, datasets, seeds, "BPMC-RESCUE1")
        verdict["rescue_iteration"] = 1
        verdict["rescue_hypothesis"] = "Raw cosine boundary scoring misses structural degree-discrepancy boundary messages."
        verdict["rescue_minimal_change"] = "Use degree_hybrid selector for the same BPMC Gate0 comparison set."
        verdict["rescue_expected_outcome"] = "BPMC full should beat no-boundary/random and improve macro accuracy without dataset-specific K tuning."
        command = next_command(verdict["verdict"], results_dir, args.device, datasets, seeds)
        if verdict["verdict"] == "Gate0-MISS-RESCUE-CANDIDATE":
            command = f"python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage rescue2 --results_dir {results_dir} --device {args.device} --resume"
        write_results(verdict, results_dir, command)
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
        return
    if args.stage == "rescue2":
        # Hypothesis: boundary evidence is in residual-to-neighborhood disagreement.
        run_m1(rows, results_dir, args, datasets, seeds, "residual", "BPMC-RESCUE2")
        verdict = analyze_m1(rows, datasets, seeds, "BPMC-RESCUE2")
        verdict["rescue_iteration"] = 2
        verdict["rescue_hypothesis"] = "Boundary messages are better captured by feature residual disagreement than raw cosine."
        verdict["rescue_minimal_change"] = "Use residual selector for the same BPMC Gate0 comparison set."
        verdict["rescue_expected_outcome"] = "Residual boundary selection should create a measurable full-vs-no-boundary gap and improve macro accuracy."
        if verdict["verdict"] == "Gate0-MISS-RESCUE-CANDIDATE":
            verdict["verdict"] = "Gate0-MISS-STOP"
            verdict["reason"] += " Rescue budget exhausted after 2 minimal iterations."
        command = next_command(verdict["verdict"], results_dir, args.device, datasets, seeds)
        write_results(verdict, results_dir, command)
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
