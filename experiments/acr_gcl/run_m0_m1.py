#!/usr/bin/env python3
"""Run ACR-GCL M0 sanity and M1 pilot only."""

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
    if output.exists():
        data = json.loads(output.read_text())
    else:
        data = {}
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


def py_cmd(args: List[str]) -> List[str]:
    return [sys.executable, str(SCRIPT)] + args


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--m0_epochs", type=int, default=20)
    parser.add_argument("--m1_epochs", type=int, default=60)
    parser.add_argument("--splits", default="0,1,2")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--skip_m1", action="store_true")
    parser.add_argument("--only_m1", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.only_m1 and args.skip_m1:
        raise ValueError("--only_m1 and --skip_m1 cannot both be set")

    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    default_name = f"bridge_m1_soft_{stamp}" if args.only_m1 else f"bridge_m0_m1_{stamp}"
    results_dir = args.results_dir or (PROJECT_ROOT / "experiments" / "acr_gcl" / "results" / default_name)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    def record(run_id: str, cmd_args: List[str]) -> None:
        out = results_dir / f"{run_id}.json"
        cmd = py_cmd(cmd_args + ["--output", str(out), "--device", args.device, "--run_id", run_id])
        print(f"[run] {run_id}: {' '.join(cmd)}", flush=True)
        row = run_command(cmd, out, resume=args.resume)
        rows.append(row)
        pd.DataFrame(rows).to_csv(results_dir / "summary.csv", index=False)

    if not args.only_m1:
        # M0 sanity.
        record("R001", ["--mode", "data_sanity", "--dataset", "cora", "--split_id", "0", "--seed", "0"])
        record("R002", ["--mode", "data_sanity", "--dataset", "actor", "--split_id", "0", "--seed", "0"])
        for ds in ["cora", "actor"]:
            rid = f"R003_{ds}"
            record(rid, ["--mode", "candidate_sanity", "--dataset", ds, "--split_id", "0", "--seed", "0"])
        for ds in ["cora", "actor"]:
            rid = f"R004_{ds}"
            record(
                rid,
                [
                    "--mode",
                    "train",
                    "--dataset",
                    ds,
                    "--variant",
                    "base",
                    "--split_id",
                    "0",
                    "--seed",
                    "0",
                    "--epochs",
                    str(args.m0_epochs),
                ],
            )

    if not args.skip_m1:
        split_ids = [int(x) for x in args.splits.split(",") if x.strip()]
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        variants = ["single_x", "single_g", "emb_knn", "random_same", "acr_min"]
        run_prefix = {"single_x": "005", "single_g": "006", "emb_knn": "007", "random_same": "008", "acr_min": "009"}
        for variant in variants:
            for ds in ["actor", "chameleon", "squirrel"]:
                for split_id in split_ids:
                    rid = f"R{run_prefix[variant]}_{ds}_s{split_id}"
                    record(
                        rid,
                        [
                            "--mode",
                            "train",
                            "--dataset",
                            ds,
                            "--variant",
                            variant,
                            "--split_id",
                            str(split_id),
                            "--seed",
                            str(split_id),
                            "--epochs",
                            str(args.m1_epochs),
                        ],
                    )

        for variant in variants:
            for seed in seeds:
                rid = f"R010_{variant}_cora50_seed{seed}"
                record(
                    rid,
                    [
                        "--mode",
                        "train",
                        "--dataset",
                        "cora",
                        "--variant",
                        variant,
                        "--split_id",
                        str(seed),
                        "--seed",
                        str(seed),
                        "--edge_drop",
                        "0.5",
                        "--epochs",
                        str(args.m1_epochs),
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
