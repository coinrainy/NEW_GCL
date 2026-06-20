---
type: idea
node_id: idea:nir_gcl_neighborhood_inconsistency_routing
title: "NIR-GCL: Neighborhood-Inconsistency Routed Graph Contrastive Learning"
stage: proposed
outcome: pending
created: 2026-06-18
based_on:
  - paper:chen2024_polygcl_graph_contrastive
  - paper:xu2024_why_does_dropping
  - paper:yang2025_graph_contrastive_learning
  - paper:li2025_uncertaintyguided_graph_contrastive
  - paper:chen2026_eda_gcl_edge_self_adversarial
  - paper:zhao2025_negative_metric_learning
target_gaps:
  - GCL-GAP-002
  - GCL-GAP-003
  - GCL-GAP-005
---

# NIR-GCL: Neighborhood-Inconsistency Routed Graph Contrastive Learning

## Status

Recommended idea after external reviewer critique of the broader R2-GCL proposal.

## Hypothesis

Per-node, label-free neighborhood inconsistency can route contrastive learning between low-pass and high-pass views to match each node's local homophily, improving node classification on graphs where a single global augmentation policy is structurally suboptimal.

## Proposed Method

1. Construct two contrastive channels: a low-pass topology view and a high-pass boundary/spectral view.
2. Compute a label-free neighborhood inconsistency score `r_i` for each node from input features, edge discrepancy, or EPR-style disagreement.
3. Route each node with `alpha_i`, so locally smooth nodes trust low-pass positives and locally inconsistent nodes trust high-pass positives.
4. Train with a GRACE/GCA-style contrastive loss plus a lightweight monotonic route regularizer.
5. Keep soft negative masks, community views, prototype entropy, and adversarial edge views as ablations, not main method.

## Expected Outcome

NIR-GCL should outperform equal low/high fusion and learned gates without the inconsistency diagnostic on mixed homophily graphs, while keeping homophilic performance stable.

## Minimum Pilot

- CSBM homophily sweep with per-node local homophily ground truth.
- Cora/CiteSeer sanity runs.
- Chameleon/Squirrel/Actor heterophily pilot.
- Report route-weight correlation with local homophily, not only accuracy.

## Reviewer Risk

Main risk is proximity to ASPECT. The idea is only defensible if the paper centers diagnostic attribution: the route must recover a meaningful local homophily/reliability signal, not merely learn a generic node-wise spectral gate.

## Related Files

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `.aris/traces/idea-discovery/2026-06-18_run01/002-r2-gcl-critique.response.md`
