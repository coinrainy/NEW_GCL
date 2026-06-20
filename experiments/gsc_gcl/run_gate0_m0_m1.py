#!/usr/bin/env python3
"""Run GSC-GCL Gate 0 M0/M1 and emit an accuracy-first verdict."""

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
SCRIPT = Path(__file__).resolve().parent / "gsc_gcl_pilot.py"
REFINE_DIR = PROJECT_ROOT / "refine-logs"


def split_csv(value: str) -> List[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def run_command(cmd: List[str], output: Path, resume: bool) -> Dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if resume and output.exists():
        try:
            old = json.loads(output.read_text())
            is_complete_train = old.get("returncode", 0) == 0 and "test_acc" in old
            is_complete_sanity = old.get("returncode", 0) == 0 and old.get("mode") == "data_sanity"
            if is_complete_train or is_complete_sanity:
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
            "stdout_tail": "\n".join(proc.stdout.splitlines()[-80:]),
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


def analyze_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    train_rows = [r for r in rows if r.get("returncode", 0) == 0 and "test_acc" in r]
    pairs: List[Dict[str, Any]] = []
    by_key: Dict[tuple, Dict[str, Dict[str, Any]]] = {}
    for row in train_rows:
        if row.get("epochs", 0) < 20:
            continue
        key = (row["dataset"], int(row["split_id"]), int(row["seed"]))
        by_key.setdefault(key, {})[row["variant"]] = row
    for (dataset, split_id, seed), variants in sorted(by_key.items()):
        if "base" not in variants or "gsc" not in variants:
            continue
        base = variants["base"]
        gsc = variants["gsc"]
        delta_pp = 100.0 * (float(gsc["test_acc"]) - float(base["test_acc"]))
        pairs.append(
            {
                "dataset": dataset,
                "split_id": split_id,
                "seed": seed,
                "base_acc": float(base["test_acc"]),
                "gsc_acc": float(gsc["test_acc"]),
                "delta_acc_pp": delta_pp,
                "base_macro_f1": float(base.get("test_macro_f1", 0.0)),
                "gsc_macro_f1": float(gsc.get("test_macro_f1", 0.0)),
                "gsc_excluded_negative_ratio": gsc.get("excluded_negative_ratio"),
                "gsc_negative_similarity_variance": gsc.get("final_negative_similarity_variance"),
            }
        )

    if not pairs:
        return {
            "verdict": "BLOCKED",
            "reason": "No completed base/gsc M1 pairs found.",
            "pairs": [],
            "dataset_summary": [],
        }

    df = pd.DataFrame(pairs)
    ds = (
        df.groupby("dataset")
        .agg(
            runs=("delta_acc_pp", "count"),
            base_acc=("base_acc", "mean"),
            gsc_acc=("gsc_acc", "mean"),
            delta_acc_pp=("delta_acc_pp", "mean"),
            delta_std_pp=("delta_acc_pp", "std"),
        )
        .reset_index()
    )
    dataset_summary = ds.to_dict(orient="records")
    mean_delta = float(df["delta_acc_pp"].mean())
    positive_datasets = int((ds["delta_acc_pp"] > 0.0).sum())
    min_dataset_delta = float(ds["delta_acc_pp"].min())
    num_datasets = int(ds.shape[0])

    if positive_datasets >= 4 and mean_delta >= 0.5 and min_dataset_delta >= -0.5:
        verdict = "Gate0-PASS"
        reason = "Accuracy-first gate passed on M1 pilot."
    elif mean_delta <= 0.0 or positive_datasets < 3 or min_dataset_delta < -1.0:
        verdict = "Gate0-FAIL"
        reason = "Accuracy-first gate failed; mechanism metrics cannot justify continuation."
    else:
        verdict = "Gate0-BORDERLINE"
        reason = "Accuracy result is mixed; one M1 extension is allowed, but no full main experiment."

    return {
        "verdict": verdict,
        "reason": reason,
        "num_pairs": len(pairs),
        "num_datasets": num_datasets,
        "mean_delta_acc_pp": mean_delta,
        "positive_datasets": positive_datasets,
        "min_dataset_delta_acc_pp": min_dataset_delta,
        "pairs": pairs,
        "dataset_summary": dataset_summary,
    }


def next_command(verdict: str, results_dir: Path, device: str) -> Optional[str]:
    if verdict == "Gate0-BORDERLINE":
        return (
            f"python experiments/gsc_gcl/run_gate0_m0_m1.py --stage m1_extension "
            f"--results_dir {results_dir} --device {device} --resume"
        )
    return None


def write_results(verdict: Dict[str, Any], results_dir: Path, command: Optional[str]) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    verdict_path = results_dir / "gate_verdict.json"
    verdict_path.write_text(json.dumps({**verdict, "next_command": command}, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# GSC-GCL Gate 0 Results",
        "",
        f"**Date**: 2026-06-20",
        f"**Results dir**: `{results_dir}`",
        f"**Verdict**: **{verdict['verdict']}**",
        f"**Reason**: {verdict['reason']}",
        "",
        "## Accuracy Gate Summary",
        "",
        "| Dataset | Runs | Base Acc | GSC Acc | Delta Acc (pp) | Delta Std (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in verdict.get("dataset_summary", []):
        delta_std = row.get("delta_std_pp")
        lines.append(
            "| {dataset} | {runs} | {base:.4f} | {gsc:.4f} | {delta:+.3f} | {std} |".format(
                dataset=row["dataset"],
                runs=int(row["runs"]),
                base=float(row["base_acc"]),
                gsc=float(row["gsc_acc"]),
                delta=float(row["delta_acc_pp"]),
                std="NA" if pd.isna(delta_std) else f"{float(delta_std):.3f}",
            )
        )
    lines.extend(
        [
            "",
            "## Gate Rule",
            "",
            "- PASS: at least 4/5 datasets positive, mean delta >= 0.5 pp, and no dataset below -0.5 pp.",
            "- FAIL: mean delta <= 0, or fewer than 3/5 positive datasets, or any dataset below -1.0 pp.",
            "- Mechanism metrics are logged only as secondary annotations.",
            "",
            "## Decision",
            "",
        ]
    )
    if verdict["verdict"] == "Gate0-FAIL":
        lines.append("GSC-GCL stops here. Do not run full main experiments, diagnostic supplements, or negative-paper follow-ups.")
    elif verdict["verdict"] == "Gate0-PASS":
        lines.append("GSC-GCL is Gate0-positive. This confirms only the pilot signal; full validation would require a separate positive-method plan, not this run.")
    elif verdict["verdict"] == "Gate0-BORDERLINE":
        lines.append("GSC-GCL is borderline. Execute the one allowed M1 extension command below; do not run full main experiments.")
        lines.extend(["", "```bash", command or "", "```"])
    else:
        lines.append("Gate is blocked because required result pairs are missing.")
    lines.append("")

    content = "\n".join(lines)
    timestamped = REFINE_DIR / f"EXPERIMENT_RESULTS_{stamp}.md"
    fixed = REFINE_DIR / "EXPERIMENT_RESULTS.md"
    timestamped.write_text(content)
    fixed.write_text(content)


def write_tracker(verdict: Dict[str, Any]) -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    status = "DONE" if verdict["verdict"] in {"Gate0-PASS", "Gate0-FAIL", "Gate0-BORDERLINE"} else "BLOCKED"
    lines = [
        "# Experiment Tracker",
        "",
        "**日期**：2026-06-20",
        "**范围**：GSC-GCL Gate 0 accuracy-first M0/M1 pilot。",
        f"**当前 verdict**：{verdict['verdict']}",
        "",
        "| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| GSC-R001 | M0 | 数据和 split 自检 | data loader | Cora/CiteSeer/Actor/Chameleon/Squirrel | sizes、class count | MUST | {status} | 评估使用 ground-truth label |",
        f"| GSC-R002-R005 | M0 | smoke | `base/gsc` | Cora/Chameleon/Squirrel | test_acc、NaN/OOM | MUST | {status} | M0 已执行或被 resume 读取 |",
        f"| GSC-R006-R010 | M1 | accuracy pilot | `base` vs `gsc` | Cora/CiteSeer/Actor/Chameleon/Squirrel | test_acc、delta_acc_pp | MUST | {status} | {verdict['reason']} |",
        f"| GSC-R011 | M1-decision | Gate verdict | aggregate | all M1 results | PASS/FAIL/BORDERLINE | MUST | {status} | mean delta {verdict.get('mean_delta_acc_pp', 'NA')} |",
    ]
    content = "\n".join(lines) + "\n"
    (REFINE_DIR / f"EXPERIMENT_TRACKER_{stamp}.md").write_text(content)
    (REFINE_DIR / "EXPERIMENT_TRACKER.md").write_text(content)


def run_m0(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace) -> None:
    for dataset in ["cora", "citeseer", "actor", "chameleon", "squirrel"]:
        record(
            rows,
            results_dir,
            f"GSC-R001_{dataset}",
            ["--mode", "data_sanity", "--dataset", dataset, "--split_id", "0", "--seed", "0"],
            args.device,
            args.resume,
        )
    smoke_specs = [
        ("cora", 5),
        ("chameleon", 5),
        ("squirrel", 3),
    ]
    for dataset, epochs in smoke_specs:
        for variant in ["base", "gsc"]:
            record(
                rows,
                results_dir,
                f"GSC-M0_{dataset}_{variant}",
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
                    str(epochs),
                ],
                args.device,
                args.resume,
            )


def run_m1(rows: List[Dict[str, Any]], results_dir: Path, args: argparse.Namespace, seeds: Iterable[int]) -> None:
    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    for dataset in datasets:
        for seed in seeds:
            split_id = seed
            for variant in ["base", "gsc"]:
                record(
                    rows,
                    results_dir,
                    f"GSC-M1_{dataset}_s{split_id}_{variant}",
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["auto", "m0", "m1", "m1_extension"], default="auto")
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--datasets", default="cora,citeseer,actor,chameleon,squirrel")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--extension_seeds", default="3,4")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "gsc_gcl" / "results" / f"gate0_{stamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = load_existing_rows(results_dir) if args.resume else []

    if args.stage in {"auto", "m0"}:
        run_m0(rows, results_dir, args)
    if args.stage in {"auto", "m1"}:
        run_m1(rows, results_dir, args, split_csv(args.seeds))
    if args.stage == "m1_extension":
        run_m1(rows, results_dir, args, split_csv(args.extension_seeds))

    rows = load_existing_rows(results_dir)
    verdict = analyze_rows(rows)
    command = next_command(verdict["verdict"], results_dir, args.device)
    write_results(verdict, results_dir, command)
    write_tracker(verdict)
    summary = {
        "results_dir": str(results_dir),
        "summary_csv": str(results_dir / "summary.csv"),
        "num_result_files": len(rows),
        "verdict": verdict["verdict"],
        "reason": verdict["reason"],
        "mean_delta_acc_pp": verdict.get("mean_delta_acc_pp"),
        "next_command": command,
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
