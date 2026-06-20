#!/usr/bin/env python3
"""Run GateMix-GCL Gate 0 M0/M1 and emit an accuracy-first verdict."""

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
SCRIPT = Path(__file__).resolve().parent / "gatemix_gcl_pilot.py"
REFINE_DIR = PROJECT_ROOT / "refine-logs"
VARIANTS = ["base_grace", "feature_only", "graph_only", "concat", "global_mix", "gatemix"]
HETERO_DATASETS = {"actor", "chameleon", "squirrel"}
CANONICAL_M1_DATASETS = ["cora", "citeseer", "actor", "chameleon", "squirrel"]
CANONICAL_M1_SEEDS = [0, 1, 2]
CANONICAL_EXTENSION_SEEDS = [3, 4]


def split_csv(value: str) -> List[int]:
    return [int(x) for x in value.split(",") if x.strip()]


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
    if output.exists():
        data = json.loads(output.read_text())
    else:
        data = {}
    data.update(
        {
            "returncode": proc.returncode,
            "command": " ".join(cmd),
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-100:]),
            "wall_sec": elapsed,
        }
    )
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{data['stdout_tail']}")
    return data


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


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


def variant_acc(variants: Dict[str, Dict[str, Any]], name: str) -> Optional[float]:
    row = variants.get(name)
    if row is None or "test_acc" not in row:
        return None
    return float(row["test_acc"])


def analyze_rows(
    rows: List[Dict[str, Any]],
    min_epochs: int,
    expected_datasets: List[str],
    expected_seeds: List[int],
) -> Dict[str, Any]:
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("GM-M1_")
        and r.get("returncode", 0) == 0
        and "test_acc" in r
        and int(r.get("epochs", 0)) >= min_epochs
    ]
    by_key: Dict[tuple, Dict[str, Dict[str, Any]]] = {}
    for row in train_rows:
        key = (row["dataset"], int(row["split_id"]), int(row["seed"]))
        by_key.setdefault(key, {})[row["variant"]] = row

    expected_keys = [(dataset, seed, seed) for dataset in expected_datasets for seed in expected_seeds]
    missing: List[str] = []
    for dataset, split_id, seed in expected_keys:
        variants = by_key.get((dataset, split_id, seed), {})
        missing_variants = [variant for variant in VARIANTS if variant_acc(variants, variant) is None]
        if missing_variants:
            missing.append(f"{dataset}/split{split_id}/seed{seed}: {','.join(missing_variants)}")
    if missing:
        return {
            "verdict": "M1-INCOMPLETE",
            "reason": (
                f"Missing required M1 results: {len(missing)} dataset/split/seed cells incomplete. "
                "No Gate0 verdict is allowed until every required variant, including concat/global_mix controls, is present."
            ),
            "expected_train_runs": len(expected_keys) * len(VARIANTS),
            "completed_train_runs": len(train_rows),
            "missing_cells": missing,
            "pairs": [],
            "dataset_summary": [],
        }

    pairs: List[Dict[str, Any]] = []
    for dataset, split_id, seed in expected_keys:
        variants = by_key[(dataset, split_id, seed)]
        base = variant_acc(variants, "base_grace")
        gate = variant_acc(variants, "gatemix")
        concat = variant_acc(variants, "concat")
        global_mix = variant_acc(variants, "global_mix")
        pairs.append(
            {
                "dataset": dataset,
                "split_id": split_id,
                "seed": seed,
                "base_grace_acc": base,
                "feature_only_acc": variant_acc(variants, "feature_only"),
                "graph_only_acc": variant_acc(variants, "graph_only"),
                "concat_acc": concat,
                "global_mix_acc": global_mix,
                "gatemix_acc": gate,
                "delta_vs_base_pp": 100.0 * (gate - base),
                "delta_vs_concat_pp": None if concat is None else 100.0 * (gate - concat),
                "delta_vs_global_mix_pp": None if global_mix is None else 100.0 * (gate - global_mix),
                "gatemix_gate_mean": variants["gatemix"].get("gate_mean"),
                "gatemix_gate_std": variants["gatemix"].get("gate_std"),
            }
        )

    if not pairs:
        return {
            "verdict": "BLOCKED",
            "reason": "No completed base_grace/gatemix M1 pairs found.",
            "pairs": [],
            "dataset_summary": [],
        }

    df = pd.DataFrame(pairs)
    ds = (
        df.groupby("dataset")
        .agg(
            runs=("delta_vs_base_pp", "count"),
            base_grace_acc=("base_grace_acc", "mean"),
            gatemix_acc=("gatemix_acc", "mean"),
            concat_acc=("concat_acc", "mean"),
            global_mix_acc=("global_mix_acc", "mean"),
            delta_vs_base_pp=("delta_vs_base_pp", "mean"),
            delta_vs_base_std_pp=("delta_vs_base_pp", "std"),
            delta_vs_concat_pp=("delta_vs_concat_pp", "mean"),
            delta_vs_global_mix_pp=("delta_vs_global_mix_pp", "mean"),
            gate_mean=("gatemix_gate_mean", "mean"),
            gate_std=("gatemix_gate_std", "mean"),
        )
        .reset_index()
    )
    dataset_summary = ds.to_dict(orient="records")
    mean_delta = float(df["delta_vs_base_pp"].mean())
    positive_datasets = int((ds["delta_vs_base_pp"] >= 0.0).sum())
    min_dataset_delta = float(ds["delta_vs_base_pp"].min())
    hetero = ds[ds["dataset"].isin(HETERO_DATASETS)]
    hetero_positive = int((hetero["delta_vs_base_pp"] > 0.0).sum())
    hetero_mean = float(hetero["delta_vs_base_pp"].mean()) if not hetero.empty else float("nan")
    mean_vs_concat = float(df["delta_vs_concat_pp"].dropna().mean()) if df["delta_vs_concat_pp"].notna().any() else float("nan")
    mean_vs_global = float(df["delta_vs_global_mix_pp"].dropna().mean()) if df["delta_vs_global_mix_pp"].notna().any() else float("nan")

    pass_gate = (
        positive_datasets >= 4
        and mean_delta >= 0.5
        and hetero_positive >= 2
        and hetero_mean >= 0.5
        and min_dataset_delta >= -0.7
        and mean_vs_concat > 0.0
        and mean_vs_global > 0.0
    )
    fail_gate = (
        mean_delta < 0.5
        or hetero_positive < 2
        or min_dataset_delta < -1.0
        or mean_vs_concat <= 0.0
        or mean_vs_global <= 0.0
    )
    if pass_gate:
        verdict = "Gate0-PASS"
        reason = "Accuracy-first gate passed; GateMix beats base and capacity controls."
    elif fail_gate:
        verdict = "Gate0-FAIL"
        reason = "Accuracy-first gate failed or node-wise gate did not beat capacity/global-mix controls."
    else:
        verdict = "Gate0-BORDERLINE"
        reason = "Accuracy signal is mixed; at most one M1 extension is allowed."

    return {
        "verdict": verdict,
        "reason": reason,
        "num_pairs": len(pairs),
        "num_datasets": int(ds.shape[0]),
        "mean_delta_vs_base_pp": mean_delta,
        "positive_datasets": positive_datasets,
        "min_dataset_delta_vs_base_pp": min_dataset_delta,
        "hetero_positive_datasets": hetero_positive,
        "hetero_mean_delta_vs_base_pp": hetero_mean,
        "mean_delta_vs_concat_pp": mean_vs_concat,
        "mean_delta_vs_global_mix_pp": mean_vs_global,
        "pairs": pairs,
        "dataset_summary": dataset_summary,
    }


def m0_sanity_verdict(rows: List[Dict[str, Any]], min_epochs: int) -> Dict[str, Any]:
    sanity_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("GM-M0_SANITY_")
        and r.get("returncode", 0) == 0
        and r.get("mode") == "data_sanity"
    ]
    train_rows = [
        r
        for r in rows
        if r.get("run_id", "").startswith("GM-M0_")
        and r.get("returncode", 0) == 0
        and "test_acc" in r
        and int(r.get("epochs", 0)) >= min_epochs
    ]
    expected_sanity = 2
    expected_train = 2 * len(VARIANTS)
    if len(sanity_rows) >= expected_sanity and len(train_rows) >= expected_train:
        return {
            "verdict": "M0-SANITY-PASS",
            "reason": (
                f"M0 completed {len(sanity_rows)}/{expected_sanity} data sanity checks and "
                f"{len(train_rows)}/{expected_train} smoke runs; proceed to M1 accuracy pilot."
            ),
            "num_pairs": 0,
            "num_datasets": 2,
            "dataset_summary": [],
            "pairs": [],
        }
    return {
        "verdict": "M0-SANITY-BLOCKED",
        "reason": (
            f"M0 has only {len(sanity_rows)}/{expected_sanity} data sanity checks and "
            f"{len(train_rows)}/{expected_train} completed smoke runs; fix missing runs before M1."
        ),
        "num_pairs": 0,
        "num_datasets": 0,
        "dataset_summary": [],
        "pairs": [],
    }


def next_command(verdict: str, results_dir: Path, device: str) -> Optional[str]:
    if verdict == "M0-SANITY-PASS":
        return (
            f"python experiments/gatemix_gcl/run_gate0_m0_m1.py --stage m1 "
            f"--results_dir {results_dir} --device {device} --resume"
        )
    if verdict == "M0-SANITY-BLOCKED":
        return (
            f"python experiments/gatemix_gcl/run_gate0_m0_m1.py --stage m0 "
            f"--results_dir {results_dir} --device {device} --resume"
        )
    if verdict == "Gate0-BORDERLINE":
        return (
            f"python experiments/gatemix_gcl/run_gate0_m0_m1.py --stage m1_extension "
            f"--results_dir {results_dir} --device {device} --resume"
        )
    if verdict == "M1-INCOMPLETE":
        return (
            f"python experiments/gatemix_gcl/run_gate0_m0_m1.py --stage m1 "
            f"--results_dir {results_dir} --device {device} --datasets {','.join(CANONICAL_M1_DATASETS)} "
            f"--seeds {','.join(str(seed) for seed in CANONICAL_M1_SEEDS)} --resume"
        )
    if verdict == "Gate0-PASS":
        return (
            "[$result-to-claim](/root/aris_repo/skills/skills-codex/result-to-claim/SKILL.md) "
            "基于 GateMix-GCL Gate 0 结果判断哪些正向方法 claims 被支持，并只在 accuracy-first 证据通过时规划后续验证。"
        )
    if verdict == "Gate0-FAIL":
        return (
            "[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) "
            "GCL 小补丁路线 Gate 0 失败后，切换到新的图节点分类正向方法 idea，不再继续 GateMix 诊断/负结果补充。"
        )
    return (
        f"python experiments/gatemix_gcl/run_gate0_m0_m1.py --stage m0 "
        f"--results_dir {results_dir} --device {device} --resume"
    )


def stop_command() -> str:
    return (
        "[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) "
        "GCL 小补丁路线 Gate 0 失败后，切换到新的图节点分类正向方法 idea，不再继续 GateMix 诊断/负结果补充。"
    )


def format_float(value: Any, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def write_results(verdict: Dict[str, Any], results_dir: Path, command: Optional[str]) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    verdict_path = results_dir / "gate_verdict.json"
    verdict_path.write_text(json.dumps({**verdict, "next_command": command}, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# GateMix-GCL Gate 0 Results",
        "",
        "**Date**: 2026-06-20",
        f"**Results dir**: `{results_dir}`",
        f"**Verdict**: **{verdict['verdict']}**",
        f"**Reason**: {verdict['reason']}",
        "",
        "## Accuracy Gate Summary",
        "",
        "| Dataset | Runs | Base Acc | GateMix Acc | Delta Base (pp) | Delta Concat (pp) | Delta GlobalMix (pp) | Gate Mean | Gate Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in verdict.get("dataset_summary", []):
        lines.append(
            "| {dataset} | {runs} | {base} | {gate} | {delta_base} | {delta_concat} | {delta_global} | {gate_mean} | {gate_std} |".format(
                dataset=row["dataset"],
                runs=int(row["runs"]),
                base=format_float(row.get("base_grace_acc")),
                gate=format_float(row.get("gatemix_acc")),
                delta_base=format_float(row.get("delta_vs_base_pp"), 3),
                delta_concat=format_float(row.get("delta_vs_concat_pp"), 3),
                delta_global=format_float(row.get("delta_vs_global_mix_pp"), 3),
                gate_mean=format_float(row.get("gate_mean"), 3),
                gate_std=format_float(row.get("gate_std"), 3),
            )
        )
    lines.extend(
        [
            "",
            "## Gate Rule",
            "",
            "- PASS: at least 4/5 datasets non-negative vs `base_grace`, mean delta >= +0.5 pp, heterophily 2/3 positive with mean >= +0.5 pp, no dataset below -0.7 pp, and GateMix beats `concat` plus `global_mix` on overall mean.",
            "- FAIL: mean delta < +0.5 pp, or heterophily fewer than 2/3 positive, or any dataset below -1.0 pp, or concat/global_mix matches or beats GateMix.",
            "- Mechanism metrics are secondary only and cannot override accuracy.",
            "",
            "## Decision",
            "",
        ]
    )
    if verdict["verdict"] == "Gate0-FAIL":
        lines.append("GateMix-GCL stops here. Do not run full main experiments, strong baseline matrices, diagnostic supplements, or negative-paper follow-ups.")
    elif verdict["verdict"] == "Gate0-PASS":
        lines.append("GateMix-GCL is Gate0-positive. This supports only a pilot signal; full validation requires a separate positive-method plan and result-to-claim check.")
    elif verdict["verdict"] == "Gate0-BORDERLINE":
        lines.append("GateMix-GCL is borderline. Execute only the one allowed M1 extension below; do not run full main experiments.")
    elif verdict["verdict"] == "M0-SANITY-PASS":
        lines.append("M0 smoke completed. This is not a Gate0 accuracy verdict; proceed to M1 before making PASS/FAIL decisions.")
    elif verdict["verdict"] == "M0-SANITY-BLOCKED":
        lines.append("M0 smoke is blocked. Fix or resume M0 before running M1.")
    elif verdict["verdict"] == "M1-INCOMPLETE":
        lines.append("M1 is incomplete. Resume M1; do not issue Gate0 PASS/FAIL/BORDERLINE until the required 90 train runs and required controls are present.")
    else:
        lines.append("Gate is blocked because required result pairs are missing.")
    lines.extend(["", "## 下一步命令", "", "```text", command or "", "```", ""])

    content = "\n".join(lines)
    timestamped = REFINE_DIR / f"EXPERIMENT_RESULTS_{stamp}.md"
    fixed = REFINE_DIR / "EXPERIMENT_RESULTS.md"
    timestamped.write_text(content)
    fixed.write_text(content)


def write_tracker(verdict: Dict[str, Any], results_dir: Path, device: str) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    is_gate_done = verdict["verdict"] in {"Gate0-PASS", "Gate0-FAIL", "Gate0-BORDERLINE"}
    is_m0_done = verdict["verdict"] in {"M0-SANITY-PASS", "M1-INCOMPLETE"} or is_gate_done
    m0_status = "DONE" if is_m0_done else "BLOCKED"
    m1_status = "DONE" if is_gate_done else ("PENDING" if is_m0_done else "BLOCKED")
    decision_status = "DONE" if is_gate_done else "PENDING"
    lines = [
        "# Experiment Tracker: GateMix-GCL Gate 0",
        "",
        "**Date**: 2026-06-20",
        f"**Current verdict**: {verdict['verdict']}",
        "",
        "| Run ID | Block | Dataset | Variant | Status | Notes |",
        "|---|---|---|---|---|---|",
        f"| GM-M0 | M0 sanity | Cora/Actor | all 6 variants | {m0_status} | sanity-first stage executed or resume-loaded |",
        f"| GM-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | all 6 variants | {m1_status} | {verdict['reason']} |",
        f"| GM-M1-DECISION | decision | aggregate | all | {decision_status} | mean delta vs base {format_float(verdict.get('mean_delta_vs_base_pp'), 3)} pp |",
        "| GM-M1-ABL | deletion ablation | conditional | deletion variants | SKIPPED | only allowed after PASS/BORDERLINE and not run in this bridge |",
        "",
        "## 下一步命令",
        "",
        "```text",
        next_command(verdict["verdict"], results_dir, device) or "",
        "```",
    ]
    content = "\n".join(lines) + "\n"
    (REFINE_DIR / f"EXPERIMENT_TRACKER_{stamp}.md").write_text(content)
    (REFINE_DIR / "EXPERIMENT_TRACKER.md").write_text(content)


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


def run_m0(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace) -> None:
    run_data_sanity(rows, results_dir, args, ["cora", "actor"], [0], "GM-M0")
    for dataset in ["cora", "actor"]:
        for variant in VARIANTS:
            record(
                rows,
                results_dir,
                f"GM-M0_{dataset}_{variant}",
                [
                    "--mode",
                    "train",
                    "--dataset",
                    dataset,
                    "--variant",
                    variant,
                    "--split_id",
                    "0",
                    "--seed",
                    "0",
                    "--epochs",
                    str(args.m0_epochs),
                ],
                args.device,
                args.resume,
            )


def run_m1(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, seeds: Iterable[int]) -> None:
    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    seed_list = list(seeds)
    run_data_sanity(rows, results_dir, args, datasets, seed_list, "GM-M1")
    for dataset in datasets:
        for seed in seed_list:
            split_id = seed
            for variant in VARIANTS:
                record(
                    rows,
                    results_dir,
                    f"GM-M1_{dataset}_s{split_id}_{variant}",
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
                        "--epochs",
                        str(args.epochs),
                    ],
                    args.device,
                    args.resume,
                )


def write_manifest_summary(results_dir: Path, rows: List[Dict[str, Any]], verdict: Dict[str, Any], command: Optional[str]) -> None:
    summary = {
        "results_dir": str(results_dir),
        "summary_csv": str(results_dir / "summary.csv"),
        "num_result_files": len(rows),
        "verdict": verdict["verdict"],
        "reason": verdict["reason"],
        "mean_delta_vs_base_pp": verdict.get("mean_delta_vs_base_pp"),
        "hetero_mean_delta_vs_base_pp": verdict.get("hetero_mean_delta_vs_base_pp"),
        "next_command": command,
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["auto", "m0", "m1", "m1_extension"], default="auto")
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", default="cora,citeseer,actor,chameleon,squirrel")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--extension_seeds", default="3,4")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--m0_epochs", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "gatemix_gcl" / "results" / f"gate0_{stamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(results_dir) if args.resume else []
    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    base_seeds = split_csv(args.seeds)
    extension_seeds = split_csv(args.extension_seeds)

    if args.stage in {"auto", "m0"}:
        run_m0(rows, results_dir, args)
    if args.stage in {"auto", "m1"}:
        run_m1(rows, results_dir, args, base_seeds)
    if args.stage == "m1_extension":
        prior = analyze_rows(load_existing_rows(results_dir), args.epochs, CANONICAL_M1_DATASETS, CANONICAL_M1_SEEDS)
        if prior["verdict"] != "Gate0-BORDERLINE":
            prior["reason"] = (
                f"M1 extension blocked because prior verdict is {prior['verdict']}. "
                "Extension is allowed only after Gate0-BORDERLINE."
            )
            command = next_command(prior["verdict"], results_dir, args.device)
            rows = load_existing_rows(results_dir)
            write_results(prior, results_dir, command)
            write_tracker(prior, results_dir, args.device)
            write_manifest_summary(results_dir, rows, prior, command)
            return
        run_m1(rows, results_dir, args, extension_seeds)

    rows = load_existing_rows(results_dir)
    if args.stage == "m0":
        verdict = m0_sanity_verdict(rows, args.m0_epochs)
    elif args.stage == "m1_extension":
        verdict = analyze_rows(rows, args.epochs, CANONICAL_M1_DATASETS, CANONICAL_M1_SEEDS + CANONICAL_EXTENSION_SEEDS)
    else:
        verdict = analyze_rows(rows, args.epochs, CANONICAL_M1_DATASETS, CANONICAL_M1_SEEDS)
    command = next_command(verdict["verdict"], results_dir, args.device)
    write_results(verdict, results_dir, command)
    write_tracker(verdict, results_dir, args.device)
    write_manifest_summary(results_dir, rows, verdict, command)


if __name__ == "__main__":
    main()
