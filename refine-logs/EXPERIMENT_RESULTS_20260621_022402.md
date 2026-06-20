# BPMC Gate0 Results

**Date**: 2026-06-21
**Results dir**: `experiments/bpmc_message_coarsening/results/gate0_20260621_bpmc`
**Verdict**: **M0-GATE-MISS**

## Reason

M0 gate miss: full_not_worse=False, mechanism_signal=False. Run Gate miss triage before deciding whether to stop.

## Dataset Summary

```csv
dataset,raw_x_lr,basis_concat_lr,gcn,gat,full_attention_ego,bpmc_random_merge_k4,bpmc_no_boundary_k4,bpmc_full_k4,delta_full_vs_best_gcn_gat_pp,delta_full_vs_random_pp,delta_full_vs_no_boundary_pp
cora,0.5479704797047971,0.8210332103321033,0.8210332103321033,0.8251845018450185,0.30212177121771217,0.30212177121771217,0.30212177121771217,0.30212177121771217,-52.30627306273063,0.0,0.0
```

## Gate Miss Triage

M0/M1 gate policy from EXPERIMENT_PLAN.md.

## Next Command

```text
python experiments/bpmc_message_coarsening/run_gate0_m0_m1.py --stage m1 --results_dir experiments/bpmc_message_coarsening/results/gate0_20260621_bpmc --device cuda:0 --resume
```
