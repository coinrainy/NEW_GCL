# BPMC Gate0 Experiment Results

**Date**: 2026-06-21  
**Plan**: `refine-logs/EXPERIMENT_PLAN.md`  
**Method**: Boundary-Preserving Message Coarsening for Node Classification  
**Result**: **M0-FAIL after bounded rescue; do not launch M1**

## Implementation

Files implemented:

- `experiments/bpmc_message_coarsening/bpmc_gate0.py`
- `experiments/bpmc_message_coarsening/run_gate0_m0_m1.py`

Code review used Codex sub-agent `019ee645-64c8-7883-ade0-350d103da144`; no Claude MCP was used.

## M0 Results

| Run | Selector / Hypothesis | GCN | GAT | Full Attention | Random | No Boundary | Full BPMC | Full vs Best GCN/GAT | Full vs Random | Full vs No Boundary | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M0 v3 | raw cosine | 0.8418 | 0.8146 | 0.8109 | 0.8118 | 0.8238 | 0.8058 | -3.598pp | -0.600pp | -1.799pp | miss |
| Rescue 1 | degree-hybrid boundary score | 0.8418 | 0.8146 | 0.8109 | 0.8118 | 0.8312 | 0.8090 | -3.275pp | -0.277pp | -2.214pp | miss |
| Rescue 2 | residual boundary score | 0.8418 | 0.8146 | 0.8109 | 0.8118 | 0.8215 | 0.8100 | -3.183pp | -0.185pp | -1.153pp | miss |

## Gate Miss Triage

Failure type:

- Not label leakage: evaluation uses dataset ground-truth labels and fixed masks.
- Not a pure training crash after rescue: message-budget models learn and reach about 0.81 test accuracy.
- Core mechanism unsupported on M0: full BPMC does not beat `random_merge` or `no_boundary`; boundary preservation hurts or is neutral.
- Accuracy gate unsupported: full BPMC remains more than 3pp below the best GCN/GAT control.

Bounded rescue budget was exhausted:

1. Rescue 1 changed only boundary scoring to `degree_hybrid`.
2. Rescue 2 changed only boundary scoring to `residual`.

Neither rescue produced the required boundary preservation signal.

## Decision

**Stop BPMC current route at M0.** Do not launch M1, do not run 3-split expansion, and do not run result-to-claim for BPMC.

This is not an instant rejection after one failed Gate. The route received implementation fixes plus two minimal, predeclared rescue attempts. Since full BPMC still loses to no-boundary/random and to GCN, further work would likely become small tuning rather than a clean positive-method path.

## Reproduce

```bash
python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage m0 --results_dir experiments/bpmc_message_coarsening/results/gate0_20260621_bpmc_v3 --device cuda:0 --m0_epochs 120 --epochs 120 --patience 120 --resume
python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage m0 --results_dir experiments/bpmc_message_coarsening/results/gate0_20260621_bpmc_m0_rescue1 --device cuda:0 --m0_epochs 120 --epochs 120 --patience 120 --selector degree_hybrid --resume
python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage m0 --results_dir experiments/bpmc_message_coarsening/results/gate0_20260621_bpmc_m0_rescue2 --device cuda:0 --m0_epochs 120 --epochs 120 --patience 120 --selector residual --resume
```

