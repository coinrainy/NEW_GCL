# BPMC Gate0 Experiment Results

**Date**: 2026-06-21  
**Plan**: `refine-logs/EXPERIMENT_PLAN.md`  
**Method**: Boundary-Preserving Message Coarsening for Node Classification  
**Result**: **M0-FAIL after bounded rescue; do not launch M1**

## M0 Results

| Run | Selector / Hypothesis | GCN | GAT | Full Attention | Random | No Boundary | Full BPMC | Full vs Best GCN/GAT | Full vs Random | Full vs No Boundary | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M0 v3 | raw cosine | 0.8418 | 0.8146 | 0.8109 | 0.8118 | 0.8238 | 0.8058 | -3.598pp | -0.600pp | -1.799pp | miss |
| Rescue 1 | degree-hybrid boundary score | 0.8418 | 0.8146 | 0.8109 | 0.8118 | 0.8312 | 0.8090 | -3.275pp | -0.277pp | -2.214pp | miss |
| Rescue 2 | residual boundary score | 0.8418 | 0.8146 | 0.8109 | 0.8118 | 0.8215 | 0.8100 | -3.183pp | -0.185pp | -1.153pp | miss |

## Decision

Stop BPMC current route at M0. The route received implementation fixes plus two minimal rescue attempts; full BPMC still loses to no-boundary/random and to GCN. Do not launch M1 or result-to-claim for BPMC.

