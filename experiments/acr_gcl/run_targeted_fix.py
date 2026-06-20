#!/usr/bin/env python3
"""Run targeted ACR-GCL mechanism checks after M1 failure analysis."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve().parent / "acr_gcl_pilot.py"


CONFIGS = {
    "soft_topk_far005": [
        "--fusion_alpha_mode",
        "adaptive_global",
        "--sem_select_mode",
        "soft_topk",
        "--far_mode",
        "mutual_x",
        "--lambda_far",
        "0.05",
    ],
    "soft_topk_far_adapt": [
        "--fusion_alpha_mode",
        "adaptive_global",
        "--sem_select_mode",
        "soft_topk",
        "--far_mode",
        "mutual_x",
        "--lambda_far",
        "0.1",
        "--lambda_far_mode",
        "overlap_scaled",
    ],
    "soft_topk_no_far": [
        "--fusion_alpha_mode",
        "adaptive_global",
        "--sem_select_mode",
        "soft_topk",
        "--far_mode",
        "off",
        "--lambda_far",
        "0.0",
    ],
    "soft_gate_far005": [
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


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def run_command(cmd: List[str], output: Path, config_name: str, resume: bool = False) -> Dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    if resume and output.exists():
        try:
            old = json.loads(output.read_text())
            if old.get("returncode") == 0:
                old["skipped_existing"] = True
                return old
        except Exception:
            pass
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - start
    data = json.loads(output.read_text()) if output.exists() else {}
    data.setdefault("run_id", output.stem)
    data.update(
        {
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--splits", default="0,1,2")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "acr_gcl" / "results" / f"targeted_fix_{stamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []
    split_ids = [int(x) for x in args.splits.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    def record(run_id: str, config_name: str, cmd_args: List[str]) -> None:
        out = results_dir / f"{run_id}.json"
        cmd = py_cmd(cmd_args + CONFIGS[config_name] + ["--output", str(out), "--device", args.device, "--run_id", run_id])
        print(f"[run] {run_id}: {' '.join(cmd)}", flush=True)
        row = run_command(cmd, out, config_name=config_name, resume=args.resume)
        rows.append(row)
        pd.DataFrame(rows).to_csv(results_dir / "summary.csv", index=False)

    for config_name in CONFIGS:
        for ds in ["actor", "chameleon", "squirrel"]:
            for split_id in split_ids:
                run_id = f"T_{config_name}_{ds}_s{split_id}"
                record(
                    run_id,
                    config_name,
                    [
                        "--mode",
                        "train",
                        "--dataset",
                        ds,
                        "--variant",
                        "acr_min",
                        "--split_id",
                        str(split_id),
                        "--seed",
                        str(split_id),
                        "--epochs",
                        str(args.epochs),
                    ],
                )
        for seed in seeds:
            run_id = f"T_{config_name}_cora50_seed{seed}"
            record(
                run_id,
                config_name,
                [
                    "--mode",
                    "train",
                    "--dataset",
                    "cora",
                    "--variant",
                    "acr_min",
                    "--split_id",
                    str(seed),
                    "--seed",
                    str(seed),
                    "--edge_drop",
                    "0.5",
                    "--epochs",
                    str(args.epochs),
                ],
            )

    summary = {
        "results_dir": str(results_dir),
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "csv": str(results_dir / "summary.csv"),
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
