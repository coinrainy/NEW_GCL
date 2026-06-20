#!/usr/bin/env python3
"""Run ELPA-GSSL Gate 0 M0/M1 pilot."""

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
SCRIPT = Path(__file__).resolve().parent / "elpa_gssl_pilot.py"
REFINE_DIR = PROJECT_ROOT / "refine-logs"

M0_VARIANTS = [
    "raw_x",
    "grace_lite",
    "bgrl_lite",
    "graphmae_lite",
    "pseudo_ce_bank",
    "ridge_no_grad",
    "naq_style_proto",
    "random_episode_labels",
    "elpa_content_only",
    "elpa_full",
]
M1_VARIANTS = [
    "raw_x",
    "grace_lite",
    "bgrl_lite",
    "graphmae_lite",
    "pseudo_ce_bank",
    "ridge_no_grad",
    "naq_style_proto",
    "random_episode_labels",
    "elpa_content_only",
    "elpa_ppr_only",
    "elpa_full",
]
NO_TRAIN_VARIANTS = {"raw_x"}
SSL_CONTROLS = ["grace_lite", "bgrl_lite", "graphmae_lite"]
NOVELTY_CONTROLS = ["pseudo_ce_bank", "ridge_no_grad", "naq_style_proto"]
SOURCE_ABLATIONS = ["elpa_content_only", "elpa_ppr_only"]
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


def common_hparams(args: argparse.Namespace, epochs: int) -> List[str]:
    return [
        "--epochs",
        str(epochs),
        "--hidden_dim",
        str(args.hidden_dim),
        "--final_dim",
        str(args.final_dim),
        "--proj_dim",
        str(args.proj_dim),
        "--episodes_per_epoch",
        str(args.episodes_per_epoch),
        "--pseudo_classes",
        str(args.pseudo_classes),
        "--k_way",
        str(args.k_way),
        "--n_support",
        str(args.n_support),
        "--n_query",
        str(args.n_query),
    ]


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
    hparams = common_hparams(args, epochs)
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
                    *hparams,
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
    run_data_sanity(rows, results_dir, args, ["cora", "actor"], [0], "ELPA-M0")
    run_train_grid(rows, results_dir, args, ["cora", "actor"], [0], M0_VARIANTS, "ELPA-M0", args.m0_epochs)


def run_m1(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, seeds: Iterable[int]) -> None:
    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    seed_list = list(seeds)
    run_data_sanity(rows, results_dir, args, datasets, seed_list, "ELPA-M1")
    run_train_grid(rows, results_dir, args, datasets, seed_list, M1_VARIANTS, "ELPA-M1", args.epochs)


def result_complete(row: Dict[str, Any], min_epochs: int) -> bool:
    if row.get("returncode", 0) != 0 or "test_acc" not in row:
        return False
    if bool(row.get("nan_detected", False)):
        return False
    variant = row.get("variant")
    if variant in NO_TRAIN_VARIANTS:
        return True
    return int(row.get("epochs", 0)) >= min_epochs


def finite_acc(row: Dict[str, Any]) -> bool:
    try:
        value = float(row["test_acc"])
        return bool(np.isfinite(value))
    except Exception:
        return False


def m0_sanity_verdict(rows: List[Dict[str, Any]], min_epochs: int) -> Dict[str, Any]:
    sanity_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("ELPA-M0_SANITY_")
        and r.get("returncode", 0) == 0
        and r.get("mode") == "data_sanity"
    ]
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("ELPA-M0_")
        and not r.get("run_id", "").startswith("ELPA-M0_SANITY_")
        and result_complete(r, min_epochs)
    ]
    expected_sanity = 2
    expected_train = 2 * len(M0_VARIANTS)
    if len(sanity_rows) < expected_sanity or len(train_rows) < expected_train:
        return {
            "verdict": "M0-SANITY-BLOCKED",
            "reason": f"M0 has only {len(sanity_rows)}/{expected_sanity} data checks and {len(train_rows)}/{expected_train} train/eval runs.",
            "dataset_summary": [],
            "pairs": [],
        }
    by_dataset: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in train_rows:
        by_dataset.setdefault(row["dataset"], {})[row["variant"]] = row
    fail_bits: List[str] = []
    dataset_summary: List[Dict[str, Any]] = []
    for dataset in ["cora", "actor"]:
        variants = by_dataset.get(dataset, {})
        missing = [v for v in M0_VARIANTS if v not in variants or not finite_acc(variants[v])]
        if missing:
            fail_bits.append(f"{dataset} missing/nonfinite: {','.join(missing)}")
            continue
        solver_failures = sum(int(variants[v].get("solver_failures", 0) or 0) for v in RIDGE_VARIANTS_FOR_REPORT())
        if solver_failures:
            fail_bits.append(f"{dataset} solver failures: {solver_failures}")
        raw = float(variants["raw_x"]["test_acc"])
        elpa = float(variants["elpa_full"]["test_acc"])
        random_acc = float(variants["random_episode_labels"]["test_acc"])
        real_episode_best = max(float(variants[v]["test_acc"]) for v in ["ridge_no_grad", "naq_style_proto", "elpa_content_only", "elpa_full"])
        if 100.0 * (elpa - raw) < -3.0:
            fail_bits.append(f"{dataset} elpa_full below raw_x by {100.0 * (elpa - raw):.3f} pp")
        if 100.0 * (real_episode_best - random_acc) < 0.5:
            fail_bits.append(f"{dataset} random_episode_labels within 0.5 pp of best real episode system")
        if 100.0 * (elpa - random_acc) < 0.5:
            fail_bits.append(f"{dataset} random_episode_labels not clearly worse than elpa_full")
        dataset_summary.append(
            {
                "dataset": dataset,
                "runs": 1,
                "elpa_full_acc": elpa,
                "raw_x_acc": raw,
                "random_episode_labels_acc": random_acc,
                "real_episode_best_acc": real_episode_best,
                "delta_elpa_vs_raw_pp": 100.0 * (elpa - raw),
                "delta_elpa_vs_random_pp": 100.0 * (elpa - random_acc),
                "solver_failures": solver_failures,
            }
        )
    if fail_bits:
        return {
            "verdict": "M0-SANITY-FAIL",
            "reason": "M0 sanity failed: " + "; ".join(fail_bits),
            "dataset_summary": dataset_summary,
            "pairs": [],
        }
    return {
        "verdict": "M0-SANITY-PASS",
        "reason": "M0 completed valid JSON/test_acc runs, no NaN or ridge solver failures, random labels did not dominate, and elpa_full avoided catastrophic raw_x collapse.",
        "dataset_summary": dataset_summary,
        "pairs": [],
    }


def RIDGE_VARIANTS_FOR_REPORT() -> List[str]:
    return ["ridge_no_grad", "random_episode_labels", "elpa_content_only", "elpa_full"]


def analyze_rows(rows: List[Dict[str, Any]], min_epochs: int, expected_datasets: List[str], expected_seeds: List[int]) -> Dict[str, Any]:
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("ELPA-M1_")
        and not r.get("run_id", "").startswith("ELPA-M1_SANITY_")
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
        ssl_best_name = max(SSL_CONTROLS, key=lambda v: float(variants[v]["test_acc"]))
        comparable = ["raw_x", *SSL_CONTROLS, *NOVELTY_CONTROLS, *SOURCE_ABLATIONS]
        comparable_best_name = max(comparable, key=lambda v: float(variants[v]["test_acc"]))
        elpa = float(variants["elpa_full"]["test_acc"])
        per_run.append(
            {
                "dataset": dataset,
                "split_id": split_id,
                "seed": seed,
                "elpa_full_acc": elpa,
                "ssl_best_acc": float(variants[ssl_best_name]["test_acc"]),
                "ssl_best_variant": ssl_best_name,
                "comparable_best_acc": float(variants[comparable_best_name]["test_acc"]),
                "comparable_best_variant": comparable_best_name,
                "random_episode_labels_acc": float(variants["random_episode_labels"]["test_acc"]),
                "delta_vs_ssl_best_pp": 100.0 * (elpa - float(variants[ssl_best_name]["test_acc"])),
                "delta_vs_comparable_best_pp": 100.0 * (elpa - float(variants[comparable_best_name]["test_acc"])),
                "delta_vs_random_pp": 100.0 * (elpa - float(variants["random_episode_labels"]["test_acc"])),
            }
        )

    dataset_rows: List[Dict[str, Any]] = []
    macro_means: Dict[str, List[float]] = {variant: [] for variant in M1_VARIANTS}
    for dataset in expected_datasets:
        rows_for_dataset = [r for r in train_rows if r["dataset"] == dataset]
        means = {
            variant: float(np.mean([float(r["test_acc"]) for r in rows_for_dataset if r["variant"] == variant]))
            for variant in M1_VARIANTS
        }
        for variant, value in means.items():
            macro_means[variant].append(value)
        ssl_best_name = max(SSL_CONTROLS, key=lambda v: means[v])
        comparable = ["raw_x", *SSL_CONTROLS, *NOVELTY_CONTROLS, *SOURCE_ABLATIONS]
        comparable_best_name = max(comparable, key=lambda v: means[v])
        row = {
            "dataset": dataset,
            "runs": len([r for r in rows_for_dataset if r["variant"] == "elpa_full"]),
            "elpa_full_acc": means["elpa_full"],
            "raw_x_acc": means["raw_x"],
            "grace_lite_acc": means["grace_lite"],
            "bgrl_lite_acc": means["bgrl_lite"],
            "graphmae_lite_acc": means["graphmae_lite"],
            "pseudo_ce_bank_acc": means["pseudo_ce_bank"],
            "ridge_no_grad_acc": means["ridge_no_grad"],
            "naq_style_proto_acc": means["naq_style_proto"],
            "random_episode_labels_acc": means["random_episode_labels"],
            "elpa_content_only_acc": means["elpa_content_only"],
            "elpa_ppr_only_acc": means["elpa_ppr_only"],
            "ssl_best_acc": means[ssl_best_name],
            "ssl_best_variant": ssl_best_name,
            "comparable_best_acc": means[comparable_best_name],
            "comparable_best_variant": comparable_best_name,
            "delta_vs_ssl_best_pp": 100.0 * (means["elpa_full"] - means[ssl_best_name]),
            "delta_vs_comparable_best_pp": 100.0 * (means["elpa_full"] - means[comparable_best_name]),
            "delta_vs_random_pp": 100.0 * (means["elpa_full"] - means["random_episode_labels"]),
        }
        dataset_rows.append(row)

    macro = {variant: float(np.mean(values)) for variant, values in macro_means.items()}
    ssl_macro_best_name = max(SSL_CONTROLS, key=lambda v: macro[v])
    novelty_deltas = {variant: 100.0 * (macro["elpa_full"] - macro[variant]) for variant in NOVELTY_CONTROLS}
    macro_delta_ssl_pp = 100.0 * (macro["elpa_full"] - macro[ssl_macro_best_name])
    macro_delta_random_pp = 100.0 * (macro["elpa_full"] - macro["random_episode_labels"])
    ds = pd.DataFrame(dataset_rows)
    datasets_not_worse = int((ds["delta_vs_comparable_best_pp"] >= -0.3).sum())
    hetero = ds[ds["dataset"].isin(HETERO_DATASETS)]
    hetero_nonneg_vs_ssl = int((hetero["delta_vs_ssl_best_pp"] >= 0.0).sum())
    pass_gate = (
        macro_delta_ssl_pp >= 1.0
        and all(delta >= 0.5 for delta in novelty_deltas.values())
        and datasets_not_worse >= 4
        and hetero_nonneg_vs_ssl >= 2
        and macro_delta_random_pp >= 0.5
    )
    if pass_gate:
        verdict = "Gate0-PASS"
        reason = "ELPA-GSSL passed strict accuracy Gate0 versus SSL, novelty, collapse, heterophily, and random-episode controls."
    else:
        fail_bits: List[str] = []
        if macro_delta_ssl_pp < 1.0:
            fail_bits.append(f"macro vs strongest SSL ({ssl_macro_best_name}) {macro_delta_ssl_pp:.3f} pp < +1.0")
        for variant, delta in novelty_deltas.items():
            if delta < 0.5:
                fail_bits.append(f"macro vs {variant} {delta:.3f} pp < +0.5")
        if datasets_not_worse < 4:
            fail_bits.append(f"only {datasets_not_worse}/5 datasets within -0.3 pp of strongest comparable control")
        if hetero_nonneg_vs_ssl < 2:
            fail_bits.append(f"only {hetero_nonneg_vs_ssl}/3 heterophily datasets non-negative vs strongest SSL")
        if macro_delta_random_pp < 0.5:
            fail_bits.append(f"macro vs random_episode_labels {macro_delta_random_pp:.3f} pp < +0.5")
        verdict = "Gate0-FAIL"
        reason = "Strict Gate0 failed: " + "; ".join(fail_bits)

    return {
        "verdict": verdict,
        "reason": reason,
        "num_runs": len(per_run),
        "num_datasets": int(ds.shape[0]),
        "macro_means": macro,
        "ssl_macro_best_variant": ssl_macro_best_name,
        "macro_delta_vs_ssl_best_pp": macro_delta_ssl_pp,
        "macro_delta_vs_random_pp": macro_delta_random_pp,
        "macro_delta_vs_pseudo_ce_bank_pp": novelty_deltas["pseudo_ce_bank"],
        "macro_delta_vs_ridge_no_grad_pp": novelty_deltas["ridge_no_grad"],
        "macro_delta_vs_naq_style_proto_pp": novelty_deltas["naq_style_proto"],
        "datasets_not_worse_than_comparable_minus_0_3pp": datasets_not_worse,
        "hetero_nonnegative_vs_ssl": hetero_nonneg_vs_ssl,
        "pairs": per_run,
        "dataset_summary": dataset_rows,
    }


def format_float(value: Any, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def next_command(verdict: str, results_dir: Path, device: str) -> str:
    if verdict == "M0-SANITY-PASS":
        return f"python experiments/elpa_gssl/run_gate0_m0_m1.py --stage m1 --results_dir {results_dir} --device {device} --resume"
    if verdict in {"M0-SANITY-BLOCKED", "M1-INCOMPLETE"}:
        return f"python experiments/elpa_gssl/run_gate0_m0_m1.py --stage auto --results_dir {results_dir} --device {device} --resume"
    if verdict == "M0-SANITY-FAIL":
        return (
            "[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) "
            "ELPA-GSSL M0 sanity 失败后，停止该路线并切换到新的图节点分类正向方法 idea。"
        )
    if verdict == "Gate0-PASS":
        return (
            "[$result-to-claim](/root/aris_repo/skills/skills-codex/result-to-claim/SKILL.md) "
            "基于 ELPA-GSSL Gate 0 结果判断正向方法 claims 是否被支持，并决定是否进入后续 ablation。"
        )
    if verdict == "Gate0-FAIL":
        return (
            "[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) "
            "ELPA-GSSL Gate 0 失败后，停止该路线并切换到新的图节点分类正向方法 idea。"
        )
    return f"python experiments/elpa_gssl/run_gate0_m0_m1.py --stage m0 --results_dir {results_dir} --device {device} --resume"


def write_results(verdict: Dict[str, Any], results_dir: Path, command: str) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    (results_dir / "gate_verdict.json").write_text(json.dumps({**verdict, "next_command": command}, indent=2, ensure_ascii=False) + "\n")
    lines = [
        "# ELPA-GSSL Gate 0 Results",
        "",
        "**Date**: 2026-06-20",
        f"**Results dir**: `{results_dir}`",
        f"**Verdict**: **{verdict['verdict']}**",
        f"**Reason**: {verdict['reason']}",
        "",
        "## Accuracy Gate Summary",
        "",
        "| Dataset | Runs | ELPA Full | SSL Best | Best SSL | Comparable Best | Best Comparable | Delta SSL (pp) | Delta Comparable (pp) | Random | Delta Random (pp) | Raw X | Pseudo CE | Ridge No Grad | NaQ Proto | Content | PPR |",
        "|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in verdict.get("dataset_summary", []):
        lines.append(
            "| {dataset} | {runs} | {elpa} | {ssl} | {ssl_name} | {comp} | {comp_name} | {delta_ssl} | {delta_comp} | {random} | {delta_random} | {raw} | {pce} | {rng} | {naq} | {content} | {ppr} |".format(
                dataset=row["dataset"],
                runs=int(row.get("runs", 0)),
                elpa=format_float(row.get("elpa_full_acc")),
                ssl=format_float(row.get("ssl_best_acc")),
                ssl_name=row.get("ssl_best_variant", "NA"),
                comp=format_float(row.get("comparable_best_acc")),
                comp_name=row.get("comparable_best_variant", "NA"),
                delta_ssl=format_float(row.get("delta_vs_ssl_best_pp"), 3),
                delta_comp=format_float(row.get("delta_vs_comparable_best_pp"), 3),
                random=format_float(row.get("random_episode_labels_acc")),
                delta_random=format_float(row.get("delta_vs_random_pp"), 3),
                raw=format_float(row.get("raw_x_acc")),
                pce=format_float(row.get("pseudo_ce_bank_acc")),
                rng=format_float(row.get("ridge_no_grad_acc")),
                naq=format_float(row.get("naq_style_proto_acc")),
                content=format_float(row.get("elpa_content_only_acc")),
                ppr=format_float(row.get("elpa_ppr_only_acc")),
            )
        )
    macro = verdict.get("macro_means", {})
    if macro:
        lines.extend(
            [
                "",
                "## Macro Criteria",
                "",
                f"- Macro ELPA full: `{format_float(macro.get('elpa_full'))}`",
                f"- Strongest SSL macro: `{verdict.get('ssl_macro_best_variant', 'NA')}` with delta `{format_float(verdict.get('macro_delta_vs_ssl_best_pp'), 3)}` pp.",
                f"- Delta vs `pseudo_ce_bank`: `{format_float(verdict.get('macro_delta_vs_pseudo_ce_bank_pp'), 3)}` pp.",
                f"- Delta vs `ridge_no_grad`: `{format_float(verdict.get('macro_delta_vs_ridge_no_grad_pp'), 3)}` pp.",
                f"- Delta vs `naq_style_proto`: `{format_float(verdict.get('macro_delta_vs_naq_style_proto_pp'), 3)}` pp.",
                f"- Delta vs `random_episode_labels`: `{format_float(verdict.get('macro_delta_vs_random_pp'), 3)}` pp.",
                f"- Datasets within -0.3 pp of strongest comparable control: `{verdict.get('datasets_not_worse_than_comparable_minus_0_3pp', 'NA')}/5`.",
                f"- Heterophily datasets non-negative vs strongest SSL: `{verdict.get('hetero_nonnegative_vs_ssl', 'NA')}/3`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Strict Gate Rule",
            "",
            "- PASS requires macro mean `elpa_full` minus strongest SSL control >= +1.0 pp.",
            "- `elpa_full` must beat `pseudo_ce_bank`, `ridge_no_grad`, and `naq_style_proto` by >= +0.5 pp macro mean.",
            "- At least 4/5 datasets must be no worse than strongest comparable control by more than -0.3 pp.",
            "- At least 2/3 heterophily datasets must be non-negative vs strongest SSL control.",
            "- `random_episode_labels` must be clearly worse than `elpa_full`.",
            "- Only frozen embedding + logistic regression `test_acc` decides PASS/FAIL.",
            "",
            "## Decision",
            "",
        ]
    )
    if verdict["verdict"] == "Gate0-FAIL":
        lines.append("ELPA-GSSL stops here under the project rule. Do not run full main experiments, strong baseline matrices, role probes, diagnostics, or negative-result supplements.")
    elif verdict["verdict"] == "Gate0-PASS":
        lines.append("ELPA-GSSL passed the Gate0 pilot. Run result-to-claim before any larger validation or ablation.")
    elif verdict["verdict"] == "M0-SANITY-PASS":
        lines.append("M0 sanity passed. This is not a Gate0 accuracy verdict; proceed to M1.")
    elif verdict["verdict"] == "M1-INCOMPLETE":
        lines.append("M1 is incomplete. Resume the runner; no PASS/FAIL decision is valid yet.")
    elif verdict["verdict"] == "M0-SANITY-FAIL":
        lines.append("ELPA-GSSL stops at M0 under the strict sanity gate. Do not run M1, role probes, full main experiments, diagnostics, or negative-result supplements.")
    else:
        lines.append("M0 sanity is blocked. Resume or fix implementation/evaluator issues before any M1 attempt.")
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
        "# Experiment Tracker: ELPA-GSSL Gate 0",
        "",
        "**Date**: 2026-06-20",
        f"**Current verdict**: {verdict['verdict']}",
        "",
        "| Run ID | Block | Dataset | Variant | Status | Notes |",
        "|---|---|---|---|---|---|",
        f"| ELPA-M0 | M0 sanity | Cora/Actor | {len(M0_VARIANTS)} systems | {m0_status} | implementation, solver, random-label sanity |",
        f"| ELPA-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | {len(M1_VARIANTS)} systems | {m1_status} | {verdict['reason']} |",
        f"| ELPA-M1-DECISION | decision | aggregate | all | {decision_status} | macro vs SSL {format_float(verdict.get('macro_delta_vs_ssl_best_pp'), 3)} pp |",
        "| ELPA-M1-OPTIONAL-ROLE | role episode probe | conditional | role variants | NOT-RUN | only after Gate0 PASS; forbidden after FAIL |",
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
        "macro_delta_vs_ssl_best_pp": verdict.get("macro_delta_vs_ssl_best_pp"),
        "macro_delta_vs_pseudo_ce_bank_pp": verdict.get("macro_delta_vs_pseudo_ce_bank_pp"),
        "macro_delta_vs_ridge_no_grad_pp": verdict.get("macro_delta_vs_ridge_no_grad_pp"),
        "macro_delta_vs_naq_style_proto_pp": verdict.get("macro_delta_vs_naq_style_proto_pp"),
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
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--m0_epochs", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--final_dim", type=int, default=128)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--episodes_per_epoch", type=int, default=32)
    parser.add_argument("--pseudo_classes", type=int, default=16)
    parser.add_argument("--k_way", type=int, default=8)
    parser.add_argument("--n_support", type=int, default=8)
    parser.add_argument("--n_query", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "elpa_gssl" / "results" / f"gate0_{stamp}")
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
        if args.stage == "m1":
            m0_verdict = m0_sanity_verdict(rows, args.m0_epochs)
            if m0_verdict["verdict"] != "M0-SANITY-PASS":
                command = next_command(m0_verdict["verdict"], results_dir, args.device)
                write_results(m0_verdict, results_dir, command)
                write_tracker(m0_verdict, results_dir, args.device)
                write_bridge_summary(results_dir, rows, m0_verdict, command)
                return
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
