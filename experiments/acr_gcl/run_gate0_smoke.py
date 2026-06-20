#!/usr/bin/env python3
"""Run only ACR-GCL Gate 0 smoke checks G0-R001 to G0-R003."""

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


SOFT_TOPK_FAR005 = [
    "--fusion_alpha_mode",
    "adaptive_global",
    "--sem_select_mode",
    "soft_topk",
    "--far_mode",
    "mutual_x",
    "--lambda_far",
    "0.05",
]


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def run_command(cmd: List[str], output: Path, resume: bool = False) -> Dict:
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


def flat_summary_row(row: Dict) -> Dict:
    """Keep summary.csv scalar-only; per-run JSON keeps full nested diagnostics."""
    return {k: v for k, v in row.items() if not isinstance(v, (list, dict))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--diagnostic_every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "acr_gcl" / "results" / f"gate0_smoke_{stamp}")
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    def record(run_id: str, cmd_args: List[str]) -> None:
        out = results_dir / f"{run_id}.json"
        cmd = py_cmd(cmd_args + ["--output", str(out), "--device", args.device, "--run_id", run_id])
        print(f"[run] {run_id}: {' '.join(cmd)}", flush=True)
        row = run_command(cmd, out, resume=args.resume)
        rows.append(row)
        pd.DataFrame([flat_summary_row(r) for r in rows]).to_csv(results_dir / "summary.csv", index=False)

    record(
        "G0-R001",
        [
            "--mode",
            "candidate_sanity",
            "--dataset",
            "actor",
            "--split_id",
            "0",
            "--seed",
            "0",
        ]
        + SOFT_TOPK_FAR005,
    )
    for dataset in ["actor", "chameleon"]:
        record(
            f"G0-R002_{dataset}",
            [
                "--mode",
                "candidate_sanity",
                "--dataset",
                dataset,
                "--split_id",
                "0",
                "--seed",
                "0",
            ]
            + SOFT_TOPK_FAR005,
        )
    record(
        "G0-R003",
        [
            "--mode",
            "train",
            "--dataset",
            "actor",
            "--variant",
            "acr_min",
            "--split_id",
            "0",
            "--seed",
            "0",
            "--epochs",
            str(args.epochs),
            "--diagnostic_every",
            str(args.diagnostic_every),
        ]
        + SOFT_TOPK_FAR005,
    )

    summary = {
        "results_dir": str(results_dir),
        "scope": "Gate 0 smoke only: G0-R001 to G0-R003",
        "num_runs": len(rows),
        "completed": sum(1 for r in rows if r.get("returncode") == 0),
        "csv": str(results_dir / "summary.csv"),
    }
    (results_dir / "bridge_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
