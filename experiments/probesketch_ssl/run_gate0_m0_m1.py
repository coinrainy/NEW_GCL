#!/usr/bin/env python3
"""Run ProbeSketch-SSL Gate0 M0/M1 pilot."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / "probesketch_ssl_pilot.py"
REFINE_DIR = PROJECT_ROOT / "refine-logs"

DATASETS = ["cora", "citeseer", "actor", "chameleon", "squirrel"]
SEEDS = [0, 1, 2]
M0_VARIANTS = [
    "raw_x_lr",
    "basis_concat_lr",
    "basis_pca_256_lr",
    "basis_pca_512_lr",
    "basis_random_proj_256_lr",
    "basis_autoencoder_256_lr",
    "best_single_basis_block_lr",
]
M1_METHOD_VARIANTS = [
    "probesketch_dim128",
    "probesketch_dim256",
    "probesketch_full",
    "probesketch_probe_only",
    "probesketch_rank_only",
    "probesketch_no_vicreg",
]
SSL_CONTROL_VARIANTS = ["grace_lite", "bgrl_lite", "graphmae_lite"]
NO_TRAIN_VARIANTS = {
    "raw_x_lr",
    "basis_concat_lr",
    "basis_pca_256_lr",
    "basis_pca_512_lr",
    "basis_random_proj_256_lr",
    "best_single_basis_block_lr",
}


def split_csv(value: str) -> List[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def split_str(value: str) -> List[str]:
    return [x.strip().lower() for x in value.split(",") if x.strip()]


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def result_complete(row: Dict[str, Any], min_epochs: int) -> bool:
    if row.get("returncode", 0) != 0 or "test_acc" not in row:
        return False
    if bool(row.get("nan_detected", False)):
        return False
    if row.get("variant") in NO_TRAIN_VARIANTS:
        return True
    return int(row.get("epochs", 0) or 0) >= min_epochs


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
            if (complete_train or complete_sanity) and command_matches:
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
            "wall_sec": float(elapsed),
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
            row.setdefault("run_id", path.stem)
            rows.append(row)
        except Exception:
            continue
    return rows


def common_args(args: argparse.Namespace, epochs: int) -> List[str]:
    return [
        "--epochs",
        str(epochs),
        "--ae_epochs",
        str(args.ae_epochs),
        "--hidden_dim",
        str(args.hidden_dim),
        "--final_dim",
        str(args.final_dim),
        "--ablation_dim",
        str(args.ablation_dim),
        "--probe_dim",
        str(args.probe_dim),
        "--num_anchors",
        str(args.num_anchors),
        "--num_blockdrop_views",
        str(args.num_blockdrop_views),
        "--min_keep_blocks",
        str(args.min_keep_blocks),
        "--proj_dim",
        str(args.proj_dim),
        "--dropout",
        str(args.dropout),
        "--lr",
        str(args.lr),
        "--weight_decay",
        str(args.weight_decay),
        "--ppr_steps",
        str(args.ppr_steps),
        "--ppr_alpha",
        str(args.ppr_alpha),
        "--lambda_probe",
        str(args.lambda_probe),
        "--lambda_rank",
        str(args.lambda_rank),
        "--lambda_vic",
        str(args.lambda_vic),
        "--lambda_var",
        str(args.lambda_var),
        "--lambda_cov",
        str(args.lambda_cov),
        "--rank_temp",
        str(args.rank_temp),
        "--grad_clip",
        str(args.grad_clip),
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


def run_data_sanity(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, datasets: Iterable[str], seeds: Iterable[int], prefix: str) -> None:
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
    hparams = common_args(args, epochs)
    for dataset in datasets:
        for seed in seeds:
            split_id = seed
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
                        str(split_id),
                        "--seed",
                        str(seed),
                        *hparams,
                    ],
                    args.device,
                    args.resume,
                )


def run_m0(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, datasets: List[str]) -> None:
    run_data_sanity(rows, results_dir, args, datasets, [0], "PROBESKETCH-M0")
    run_train_grid(rows, results_dir, args, datasets, [0], M0_VARIANTS, "PROBESKETCH-M0", args.m0_epochs)


def run_m1(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, datasets: List[str], seeds: List[int]) -> None:
    variants = [*M0_VARIANTS, *M1_METHOD_VARIANTS]
    if args.include_ssl_controls:
        variants.extend(SSL_CONTROL_VARIANTS)
    run_data_sanity(rows, results_dir, args, datasets, seeds, "PROBESKETCH-M1")
    run_train_grid(rows, results_dir, args, datasets, seeds, variants, "PROBESKETCH-M1", args.epochs)


def m0_verdict(rows: List[Dict[str, Any]], datasets: List[str]) -> Dict[str, Any]:
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("PROBESKETCH-M0_")
        and not r.get("run_id", "").startswith("PROBESKETCH-M0_SANITY_")
        and finite_acc(r)
    ]
    expected = len(datasets) * len(M0_VARIANTS)
    if len(train_rows) < expected:
        return {
            "verdict": "M0-INCOMPLETE",
            "reason": f"M0 has {len(train_rows)}/{expected} completed train/eval rows.",
            "dataset_summary": [],
        }
    by_dataset: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in train_rows:
        by_dataset.setdefault(row["dataset"], {})[row["variant"]] = row
    fail_bits: List[str] = []
    summary: List[Dict[str, Any]] = []
    compact_close_count = 0
    concat_values: List[float] = []
    pca512_values: List[float] = []
    ae_values: List[float] = []
    for dataset in datasets:
        variants = by_dataset.get(dataset, {})
        missing = [v for v in M0_VARIANTS if v not in variants]
        if missing:
            fail_bits.append(f"{dataset} missing {','.join(missing)}")
            continue
        raw = float(variants["raw_x_lr"]["test_acc"])
        concat = float(variants["basis_concat_lr"]["test_acc"])
        pca512 = float(variants["basis_pca_512_lr"]["test_acc"])
        ae = float(variants["basis_autoencoder_256_lr"]["test_acc"])
        best_block = float(variants["best_single_basis_block_lr"]["test_acc"])
        gap_pp = 100.0 * (concat - pca512)
        if gap_pp <= 0.3:
            compact_close_count += 1
        concat_values.append(concat)
        pca512_values.append(pca512)
        ae_values.append(ae)
        summary.append(
            {
                "dataset": dataset,
                "raw_x_lr": raw,
                "basis_concat_lr": concat,
                "basis_pca_512_lr": pca512,
                "basis_autoencoder_256_lr": ae,
                "best_single_basis_block_lr": best_block,
                "gap_concat_minus_pca512_pp": gap_pp,
                "gap_concat_minus_ae_pp": 100.0 * (concat - ae),
            }
        )
    if fail_bits:
        return {"verdict": "M0-INCOMPLETE", "reason": "; ".join(fail_bits), "dataset_summary": summary}
    macro_concat = float(np.mean(concat_values))
    macro_pca512 = float(np.mean(pca512_values))
    macro_ae = float(np.mean(ae_values))
    macro_gap_pp = 100.0 * (macro_concat - macro_pca512)
    ae_gap_pp = 100.0 * (macro_concat - macro_ae)
    if macro_gap_pp <= 0.3 and compact_close_count >= max(4, len(datasets) - 1):
        verdict = "M0-COMPACT-GAP-FAIL"
        reason = (
            f"`basis_pca_512_lr` is within {macro_gap_pp:.3f} pp macro of `basis_concat_lr` "
            f"and close on {compact_close_count}/{len(datasets)} datasets; no meaningful compact gap remains."
        )
    else:
        verdict = "M0-PASS"
        reason = (
            f"M0 completed. Macro concat={macro_concat:.4f}, pca512={macro_pca512:.4f} "
            f"(gap {macro_gap_pp:.3f} pp), ae256={macro_ae:.4f} (gap {ae_gap_pp:.3f} pp)."
        )
    return {
        "verdict": verdict,
        "reason": reason,
        "macro_basis_concat_lr": macro_concat,
        "macro_basis_pca_512_lr": macro_pca512,
        "macro_basis_autoencoder_256_lr": macro_ae,
        "macro_gap_concat_minus_pca512_pp": macro_gap_pp,
        "macro_gap_concat_minus_ae_pp": ae_gap_pp,
        "datasets_pca512_within_0_3pp": compact_close_count,
        "dataset_summary": summary,
    }


def analyze_m1(rows: List[Dict[str, Any]], datasets: List[str], seeds: List[int], include_ssl_controls: bool, min_epochs: int) -> Dict[str, Any]:
    variants = [*M0_VARIANTS, *M1_METHOD_VARIANTS]
    if include_ssl_controls:
        variants.extend(SSL_CONTROL_VARIANTS)
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("PROBESKETCH-M1_")
        and not r.get("run_id", "").startswith("PROBESKETCH-M1_SANITY_")
        and result_complete(r, min_epochs)
    ]
    by_key: Dict[tuple, Dict[str, Dict[str, Any]]] = {}
    for row in train_rows:
        by_key.setdefault((row["dataset"], int(row["split_id"]), int(row["seed"])), {})[row["variant"]] = row
    missing: List[str] = []
    for dataset in datasets:
        for seed in seeds:
            present = by_key.get((dataset, seed, seed), {})
            missing_variants = [variant for variant in variants if variant not in present or not finite_acc(present[variant])]
            if missing_variants:
                missing.append(f"{dataset}/split{seed}/seed{seed}: {','.join(missing_variants)}")
    if missing:
        return {
            "verdict": "M1-INCOMPLETE",
            "reason": f"Missing required M1 results for {len(missing)} cells.",
            "expected_train_runs": len(datasets) * len(seeds) * len(variants),
            "completed_train_runs": len(train_rows),
            "missing_cells": missing[:50],
            "dataset_summary": [],
        }

    dataset_summary: List[Dict[str, Any]] = []
    macro_values: Dict[str, List[float]] = {variant: [] for variant in variants}
    for dataset in datasets:
        ds_rows = [row for row in train_rows if row["dataset"] == dataset]
        means = {
            variant: float(np.mean([float(row["test_acc"]) for row in ds_rows if row["variant"] == variant]))
            for variant in variants
        }
        for variant, value in means.items():
            macro_values[variant].append(value)
        full = means["probesketch_full"]
        raw = means["raw_x_lr"]
        concat = means["basis_concat_lr"]
        pca512 = means["basis_pca_512_lr"]
        ae = means["basis_autoencoder_256_lr"]
        ablation_best_name = max(["probesketch_probe_only", "probesketch_rank_only", "probesketch_no_vicreg"], key=lambda v: means[v])
        row = {
            "dataset": dataset,
            "runs": len(seeds),
            "probesketch_full_acc": full,
            "raw_x_lr_acc": raw,
            "basis_concat_lr_acc": concat,
            "basis_pca_512_lr_acc": pca512,
            "basis_autoencoder_256_lr_acc": ae,
            "best_ablation": ablation_best_name,
            "best_ablation_acc": means[ablation_best_name],
            "delta_full_vs_concat_pp": 100.0 * (full - concat),
            "delta_full_vs_pca512_pp": 100.0 * (full - pca512),
            "delta_full_vs_ae_pp": 100.0 * (full - ae),
            "delta_full_vs_max_raw_concat_pp": 100.0 * (full - max(raw, concat)),
            "delta_full_vs_best_ablation_pp": 100.0 * (full - means[ablation_best_name]),
        }
        if include_ssl_controls:
            ssl_best_name = max(SSL_CONTROL_VARIANTS, key=lambda v: means[v])
            row["ssl_best_variant"] = ssl_best_name
            row["ssl_best_acc"] = means[ssl_best_name]
            row["delta_full_vs_ssl_best_pp"] = 100.0 * (full - means[ssl_best_name])
        dataset_summary.append(row)
    macro = {variant: float(np.mean(values)) for variant, values in macro_values.items()}
    full_dims = [
        int(row.get("embedding_dim", 0) or 0)
        for row in train_rows
        if row.get("variant") == "probesketch_full"
    ]
    max_full_dim = max(full_dims) if full_dims else 0
    full = macro["probesketch_full"]
    delta_concat = 100.0 * (full - macro["basis_concat_lr"])
    delta_pca512 = 100.0 * (full - macro["basis_pca_512_lr"])
    delta_ae = 100.0 * (full - macro["basis_autoencoder_256_lr"])
    best_ablation_name = max(["probesketch_probe_only", "probesketch_rank_only", "probesketch_no_vicreg"], key=lambda v: macro[v])
    delta_ablation = 100.0 * (full - macro[best_ablation_name])
    ds = pd.DataFrame(dataset_summary)
    datasets_not_worse = int((ds["delta_full_vs_max_raw_concat_pp"] >= -0.5).sum())
    actor_rows = ds[ds["dataset"] == "actor"]
    actor_delta_raw = None
    if not actor_rows.empty:
        actor_delta_raw = 100.0 * (
            float(actor_rows.iloc[0]["probesketch_full_acc"]) - float(actor_rows.iloc[0]["raw_x_lr_acc"])
        )
    fail_bits: List[str] = []
    if max_full_dim > 512:
        fail_bits.append(f"probesketch_full max embedding dim {max_full_dim} > 512")
    if delta_concat < 1.0:
        fail_bits.append(f"macro vs basis_concat {delta_concat:.3f} pp < +1.0")
    if delta_pca512 < 0.7:
        fail_bits.append(f"macro vs basis_pca_512 {delta_pca512:.3f} pp < +0.7")
    if datasets_not_worse < 4:
        fail_bits.append(f"only {datasets_not_worse}/5 datasets within -0.5 pp of max(raw,basis_concat)")
    if actor_delta_raw is not None and actor_delta_raw < -0.3:
        fail_bits.append(f"Actor vs raw_x {actor_delta_raw:.3f} pp < -0.3")
    if delta_ablation < 0.2:
        fail_bits.append(f"full vs best ablation ({best_ablation_name}) {delta_ablation:.3f} pp < +0.2")
    if delta_ae < 0.2:
        fail_bits.append(f"full vs basis_autoencoder_256_lr {delta_ae:.3f} pp < +0.2")
    if include_ssl_controls:
        ssl_best = max(SSL_CONTROL_VARIANTS, key=lambda v: macro[v])
        delta_ssl = 100.0 * (full - macro[ssl_best])
        if delta_ssl < 0.0:
            fail_bits.append(f"macro vs strongest SSL control ({ssl_best}) {delta_ssl:.3f} pp < 0")
    else:
        ssl_best = None
        delta_ssl = None
    verdict = "Gate0-PASS" if not fail_bits else "Gate0-FAIL"
    reason = "ProbeSketch passed strict Gate0." if not fail_bits else "Strict Gate0 failed: " + "; ".join(fail_bits)
    return {
        "verdict": verdict,
        "reason": reason,
        "expected_train_runs": len(datasets) * len(seeds) * len(variants),
        "completed_train_runs": len(train_rows),
        "macro_means": macro,
        "macro_delta_full_vs_basis_concat_pp": delta_concat,
        "macro_delta_full_vs_basis_pca_512_pp": delta_pca512,
        "macro_delta_full_vs_basis_autoencoder_256_pp": delta_ae,
        "macro_delta_full_vs_best_ablation_pp": delta_ablation,
        "best_ablation": best_ablation_name,
        "max_probesketch_full_dim": max_full_dim,
        "datasets_not_worse_than_max_raw_concat_minus_0_5pp": datasets_not_worse,
        "actor_delta_full_vs_raw_pp": actor_delta_raw,
        "ssl_controls_included": bool(include_ssl_controls),
        "ssl_macro_best_variant": ssl_best,
        "macro_delta_full_vs_ssl_best_pp": delta_ssl,
        "dataset_summary": dataset_summary,
    }


def next_command(verdict: str, results_dir: Path, device: str) -> str:
    if verdict == "M0-PASS":
        return f"python experiments/probesketch_ssl/run_gate0_m0_m1.py --stage m1 --results_dir {results_dir} --device {device} --resume"
    if verdict in {"M0-INCOMPLETE", "M1-INCOMPLETE"}:
        return f"python experiments/probesketch_ssl/run_gate0_m0_m1.py --stage auto --results_dir {results_dir} --device {device} --resume"
    if verdict == "Gate0-PASS":
        return (
            "[$result-to-claim](/root/aris_repo/skills/skills-codex/result-to-claim/SKILL.md) "
            "基于 ProbeSketch-SSL Gate0 结果判断正向方法 claims 是否被支持。"
        )
    return (
        "[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) "
        "ProbeSketch-SSL Gate0 失败后，停止该路线并切换到新的图节点分类正向方法 idea。"
    )


def fmt(value: Any, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def table_block(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return "```csv\n" + df.to_csv(index=False).strip() + "\n```"


def write_results(verdict: Dict[str, Any], results_dir: Path, command: str) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    payload = {**verdict, "next_command": command, "results_dir": str(results_dir)}
    (results_dir / "gate_verdict.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# ProbeSketch-SSL Gate0 Results",
        "",
        "**Date**: 2026-06-21",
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
        df = pd.DataFrame(verdict["dataset_summary"])
        lines.append(table_block(df))
        lines.append("")
    if verdict.get("macro_means"):
        lines.extend(["## Macro Means", ""])
        rows = [{"variant": k, "mean_test_acc": v} for k, v in sorted(verdict["macro_means"].items())]
        lines.append(table_block(pd.DataFrame(rows)))
        lines.append("")
    lines.extend(
        [
            "## Next Command",
            "",
            "```text",
            command,
            "```",
            "",
        ]
    )
    report = "\n".join(lines)
    ts_path = REFINE_DIR / f"EXPERIMENT_RESULTS_{stamp}.md"
    latest = REFINE_DIR / "EXPERIMENT_RESULTS.md"
    ts_path.write_text(report, encoding="utf-8")
    latest.write_text(report, encoding="utf-8")


def write_summary(results_dir: Path, rows: List[Dict[str, Any]], args: argparse.Namespace, verdict: Dict[str, Any], command: str) -> None:
    summary = {
        "results_dir": str(results_dir),
        "stage": args.stage,
        "device": args.device,
        "num_rows": len(rows),
        "verdict": verdict,
        "next_command": command,
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["m0", "m1", "auto"], default="auto")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip_ssl_controls", action="store_true", help="Skip GRACE/BGRL/GraphMAE lite controls for a basis-only rescue run.")
    parser.add_argument("--m0_epochs", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--ae_epochs", type=int, default=30)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--final_dim", type=int, default=512)
    parser.add_argument("--ablation_dim", type=int, default=512)
    parser.add_argument("--proj_dim", type=int, default=256)
    parser.add_argument("--probe_dim", type=int, default=256)
    parser.add_argument("--num_anchors", type=int, default=256)
    parser.add_argument("--num_blockdrop_views", type=int, default=8)
    parser.add_argument("--min_keep_blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--ppr_steps", type=int, default=8)
    parser.add_argument("--ppr_alpha", type=float, default=0.2)
    parser.add_argument("--lambda_probe", type=float, default=1.0)
    parser.add_argument("--lambda_rank", type=float, default=1.0)
    parser.add_argument("--lambda_vic", type=float, default=0.1)
    parser.add_argument("--lambda_var", type=float, default=1.0)
    parser.add_argument("--lambda_cov", type=float, default=0.04)
    parser.add_argument("--rank_temp", type=float, default=0.2)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    results_dir = args.results_dir
    if results_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        results_dir = PROJECT_ROOT / "experiments" / "probesketch_ssl" / "results" / f"gate0_{stamp}"
    results_dir.mkdir(parents=True, exist_ok=True)
    datasets = split_str(args.datasets)
    seeds = split_csv(args.seeds)
    rows = load_existing_rows(results_dir) if args.resume else []
    verdict: Dict[str, Any]
    if args.stage in {"m0", "auto"}:
        run_m0(rows, results_dir, args, datasets)
        verdict = m0_verdict(rows, datasets)
        command = next_command(verdict["verdict"], results_dir, args.device)
        write_results(verdict, results_dir, command)
        write_summary(results_dir, rows, args, verdict, command)
        if args.stage == "m0" or verdict["verdict"] != "M0-PASS":
            print(json.dumps({**verdict, "results_dir": str(results_dir), "next_command": command}, indent=2, ensure_ascii=False))
            return
    if args.stage in {"m1", "auto"}:
        args.include_ssl_controls = not args.skip_ssl_controls
        run_m1(rows, results_dir, args, datasets, seeds)
        verdict = analyze_m1(rows, datasets, seeds, args.include_ssl_controls, min(args.epochs, args.ae_epochs))
        command = next_command(verdict["verdict"], results_dir, args.device)
        write_results(verdict, results_dir, command)
        write_summary(results_dir, rows, args, verdict, command)
        print(json.dumps({**verdict, "results_dir": str(results_dir), "next_command": command}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
