# BPMC Gate0 Results

**Date**: 2026-06-21
**Results dir**: `experiments/bpmc_message_coarsening/results/gate0_20260621_bpmc_m0_rescue2`
**Verdict**: **M0-GATE-MISS**

## Reason

M0 gate miss: full_not_worse=False, mechanism_signal=False. Run Gate miss triage before deciding whether to stop.

## Dataset Summary

```csv
dataset,raw_x_lr,basis_concat_lr,gcn,gat,full_attention_ego,bpmc_random_merge_k4,bpmc_no_boundary_k4,bpmc_full_k4,delta_full_vs_best_gcn_gat_pp,delta_full_vs_random_pp,delta_full_vs_no_boundary_pp
cora,0.5479704797047971,0.8210332103321033,0.841789667896679,0.8145756457564576,0.8108856088560885,0.8118081180811808,0.8214944649446494,0.8099630996309963,-3.182656826568264,-0.18450184501844769,-1.1531365313653064
```

## Gate Miss Triage

M0/M1 gate policy from EXPERIMENT_PLAN.md.

## Next Command

```text
M0 missed. Run bounded triage/rescue before any M1 launch; do not auto-continue to M1.
```
