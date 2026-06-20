# Pipeline Summary: GateMix-GCL

**Problem**: 节点级 GCL 中 graph view 对不同节点可靠性不同；固定使用 graph propagation 可能伤害异配/噪声区域。  
**Final Method Thesis**: GateMix-GCL 用 label-free node-wise reliability gate 决定 feature-only 与 graph-propagation branch 的表示和 loss 权重，以直接提升 frozen embedding linear probe accuracy。  
**Final Verdict**: PROCEED WITH CAUTION  
**Date**: 2026-06-20

## Final Deliverables

- Idea report: `idea-stage/IDEA_REPORT.md`
- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`
- Reviewer trace: `.aris/traces/idea-discovery/2026-06-20_run02/`

## Contribution Snapshot

- Dominant contribution: node-wise reliability-gated feature/graph source selection.
- Optional supporting contribution: gate interpretability via disagreement/stability, only after accuracy pass.
- Explicitly rejected complexity: semantic rewiring, negative calibration, spectral gate, prototype/prompt/MAE stack.

## Must-Prove Claims

- GateMix improves frozen embedding + logistic regression accuracy over `base_grace`.
- GateMix beats `concat` and `global_mix`, proving node-wise gate matters.
- GateMix improves at least 2/3 heterophily smoke datasets.

## First Runs to Launch

1. M0 Cora seed0 all 6 variants.
2. M0 Actor split0 all 6 variants.
3. M1 five datasets x 3 seeds/splits x 6 variants, if M0 passes.

## Main Risks

- Risk: concat/global_mix matches GateMix.
- Mitigation: stop or reframe; do not claim reliability gate contribution.

- Risk: only mechanism metrics improve.
- Mitigation: stop; accuracy is the only Gate 0 pass criterion.

- Risk: novelty squeezed by GRASS/GraphACL/UGCL/ASPECT.
- Mitigation: position narrowly and rely on same-protocol accuracy + deletion ablation.

## Next Action

Proceed to `/experiment-bridge` for GateMix-GCL M0/M1 pilot only.
