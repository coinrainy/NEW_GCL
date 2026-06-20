# GateMix-GCL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `experiments/gatemix_gcl/results/gate0_20260620_131401`
**Verdict**: **M0-SANITY-PASS**
**Reason**: M0 completed 2/2 data sanity checks and 12/12 smoke runs; proceed to M1 accuracy pilot.

## Accuracy Gate Summary

| Dataset | Runs | Base Acc | GateMix Acc | Delta Base (pp) | Delta Concat (pp) | Delta GlobalMix (pp) | Gate Mean | Gate Std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## Gate Rule

- PASS: at least 4/5 datasets non-negative vs `base_grace`, mean delta >= +0.5 pp, heterophily 2/3 positive with mean >= +0.5 pp, no dataset below -0.7 pp, and GateMix beats `concat` plus `global_mix` on overall mean.
- FAIL: mean delta < +0.5 pp, or heterophily fewer than 2/3 positive, or any dataset below -1.0 pp, or concat/global_mix matches or beats GateMix.
- Mechanism metrics are secondary only and cannot override accuracy.

## Decision

M0 smoke completed. This is not a Gate0 accuracy verdict; proceed to M1 before making PASS/FAIL decisions.

## 下一步命令

```text
python experiments/gatemix_gcl/run_gate0_m0_m1.py --stage m1 --results_dir experiments/gatemix_gcl/results/gate0_20260620_131401 --device cuda:0 --resume
```
