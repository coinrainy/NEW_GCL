---
type: idea
node_id: idea:rawsafe_trail_ssl
title: "RawSafe TRAIL-SSL: Raw-Safe Diffusion Trajectory Response Autoencoding"
stage: stopped_after_gate0
outcome: gate0_fail
created: 2026-06-20
updated: 2026-06-20
based_on:
  - paper:hou2022_graphmae_selfsupervised_masked
  - paper:unknown2026_dualkernel_graph_community_contrastive
  - paper:chen2024_polygcl_graph_contrastive
  - paper:yang2025_universal_graph_selfcontrastive
target_gaps:
  - GCL-GAP-002
  - GCL-GAP-005
---

# RawSafe TRAIL-SSL

## 状态

Gate 0 completed. Verdict: **Gate0-FAIL**.

RawSafe TRAIL-SSL is stopped under the project objective. Do not run M1-Abl, full main experiments, strong baseline matrices, diagnostic supplements, or negative-result follow-ups.

Key Gate0 result: macro mean delta vs per-dataset best direct control is **-22.622pp**; only **1/5** datasets are within -0.3pp of direct best; Actor raw-safe condition fails by **-1.272pp** versus `max(raw_x, h_raw_only)`.

## 核心假设

Multi-step diffusion trajectories contain strong node-classification signal, but direct propagation can hurt graphs such as Actor. A raw-preserving bottlenecked trajectory autoencoder may compress useful response patterns without sacrificing raw feature separability.

## 方法摘要

1. Precompute `X_k = P^kX` for `k=0..4`.
2. Build response/difference targets `X_k-X_0` and `X_k-X_{k-1}`.
3. Train independent `h_raw` and low-dimensional `h_trail` branches.
4. Use masked reconstruction of raw features and trajectory responses.
5. Evaluate frozen `[LN(h_raw), LN(h_trail)]` with logistic regression.

## Cheap Probe Signal

- `trail_x0_4` overall 0.5938 vs `raw_x` 0.4462.
- Cora/CiteSeer/Chameleon/Squirrel support trajectory signal.
- Actor warns against raw collapse: raw 0.3257 beats all propagation/trajectory controls.

## Stop Conditions

- Fails to beat direct no-training trajectory controls.
- Actor drops below raw / h_raw-only by more than 0.3 pp.
- Gains only appear on Chameleon/Squirrel.
- Needs complex dataset-specific loss tuning.

## Related Files

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/EXPERIMENT_RESULTS.md`
- `experiments/rawsafe_trail/results/gate0_20260620_144503/`
- `.aris/traces/idea-discovery/2026-06-20_run03/`
