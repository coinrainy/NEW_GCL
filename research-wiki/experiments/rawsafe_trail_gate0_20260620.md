---
type: experiment
node_id: exp:rawsafe_trail_gate0_20260620
title: "RawSafe TRAIL-SSL Gate 0 M0/M1"
status: completed
outcome: gate0_fail
created: 2026-06-20
updated: 2026-06-20
method: idea:rawsafe_trail_ssl
results_dir: experiments/rawsafe_trail/results/gate0_20260620_144503
---

# RawSafe TRAIL-SSL Gate 0 M0/M1

## Scope

Accuracy-first pilot for RawSafe TRAIL-SSL on Cora, CiteSeer, Actor, Chameleon, and Squirrel.

- M0: Cora/Actor sanity and 8-system smoke.
- M1: 5 datasets x 3 seeds/splits x 10 systems.
- Primary metric: frozen embedding + logistic regression `test_acc`.
- Evaluation uses dataset ground-truth labels.

## Verdict

**Gate0-FAIL**.

Strict Gate0 failed:

- Macro mean RawSafe delta vs per-dataset best direct control: **-22.622pp**.
- Datasets within -0.3pp of direct best: **1/5**.
- Actor raw-safe condition: **-1.272pp** versus `max(raw_x, h_raw_only)`.

## Dataset Summary

| Dataset | RawSafe | Direct Best | Best Direct Variant | Delta Direct (pp) |
|---|---:|---:|---|---:|
| Cora | 0.4628 | 0.8369 | `trail_x0_4` | -37.408 |
| CiteSeer | 0.4127 | 0.7341 | `trail_x0_4` | -32.138 |
| Actor | 0.3518 | 0.3493 | `raw_x` | +0.241 |
| Chameleon | 0.4488 | 0.6711 | `trail_plus_diff` | -22.222 |
| Squirrel | 0.3353 | 0.5511 | `trail_plus_diff` | -21.582 |

## Decision Boundary

Stop RawSafe TRAIL-SSL. Do not run M1-Abl, full main experiments, strong baseline matrices, diagnostic supplements, or negative-result follow-ups. Return to positive-method idea discovery.

## Related Files

- `experiments/rawsafe_trail/rawsafe_trail_pilot.py`
- `experiments/rawsafe_trail/run_gate0_m0_m1.py`
- `experiments/rawsafe_trail/results/gate0_20260620_144503/summary.csv`
- `experiments/rawsafe_trail/results/gate0_20260620_144503/gate_verdict.json`
- `refine-logs/EXPERIMENT_RESULTS.md`
- `refine-logs/EXPERIMENT_TRACKER.md`
