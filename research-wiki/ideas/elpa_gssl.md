---
type: idea
node_id: idea:elpa_gssl
title: "ELPA-GSSL: Episodic Linear-Probe Alignment for Graph Self-Supervised Learning"
stage: planned_gate0
outcome: proceed_with_caution
created: 2026-06-20
updated: 2026-06-20
based_on:
  - paper:jung2024_unsupervised_episode_generation
  - paper:tan2022_transductive_linear_probing
  - paper:ju2023_paretognn_multitask_ssl
  - paper:hou2022_graphmae_selfsupervised_masked
target_gaps:
  - GCL-GAP-005
---

# ELPA-GSSL

## Status

Recommended as the next positive-method Gate0 candidate after RawSafe TRAIL-SSL Gate0 failed.

Current verdict: **PROCEED_WITH_CAUTION**.

Reviewer score: **7.1/10, REVISE**. This is not READY for a full method paper yet. It is only cleared for a cheap Gate0 M0/M1 accuracy pilot.

## Core Thesis

Train graph encoders by differentiating through closed-form ridge linear probes on unlabeled node-classification episodes, so the SSL objective directly optimizes the same frozen linear-probe interface used for downstream node classification.

## Method Summary

1. Build fixed unlabeled episodes from `content_only` k-means pseudo labels and `content_ppr` PPR-propagated pseudo labels.
2. Sample support/query pseudo tasks with fixed `K_way=8`, `N_support=8`, `N_query=32`.
3. Encode the graph with a reused MLP/GCN/GPR-style encoder.
4. Solve a ridge probe on support embeddings using batched `torch.linalg.solve`.
5. Backpropagate pseudo-query cross-entropy through the ridge solution into the encoder.
6. Discard episode machinery and evaluate the frozen embedding with logistic regression.

## Novelty Boundary

Closest risks:

- NaQ already uses unsupervised support/query episodes for few-shot node classification.
- Transductive Linear Probing studies pretrained graph SSL embeddings under linear probing.
- PARETOGNN and AutoSSL-like methods cover multi-pretext graph SSL.
- R2D2 and MetaOptNet cover differentiable solver-based meta-learning.

ELPA must be framed as **through-probe query loss for ordinary transductive graph SSL**, not as a new pseudo-label bank.

## Gate0 Plan

See `refine-logs/EXPERIMENT_PLAN.md`.

Primary systems:

- `raw_x`
- `grace_lite`
- `bgrl_lite`
- `graphmae_lite`
- `pseudo_ce_bank`
- `ridge_no_grad`
- `naq_style_proto`
- `random_episode_labels`
- `elpa_content_only`
- `elpa_ppr_only`
- `elpa_full`

Strict PASS:

- `elpa_full` macro mean beats strongest SSL control by >= +1.0 pp.
- `elpa_full` beats `pseudo_ce_bank`, `ridge_no_grad`, and `naq_style_proto` by >= +0.5 pp macro mean.
- At least 4/5 datasets are within -0.3 pp of the per-dataset strongest comparable control.
- At least 2/3 heterophily datasets have non-negative delta vs strongest SSL control.

## Stop Rule

If Gate0 fails, stop ELPA-GSSL. Do not run full main experiments, strong baseline matrices, role episode expansions, diagnostics, or negative-result supplements.

## Related Files

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/EXPERIMENT_TRACKER.md`
- `.aris/traces/idea-discovery/2026-06-20_run04/`
