# Pipeline Summary

**Problem**: Find a CV-inspired positive method idea for graph node classification.  
**Final Method Thesis**: Compress redundant homophilic neighbor messages into consensus prototypes while preserving high-discrepancy boundary messages for node classification.  
**Final Verdict**: Weak Go / strict Gate0-only  
**Date**: 2026-06-21

## Final Deliverables

- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`

## Contribution Snapshot

- Dominant contribution: boundary-preserving local message budget.
- Supporting contribution: message-token coarsening for node-level evidence selection.
- Explicitly rejected complexity: rewiring, compatibility matrix, node-wise gate, probe sketch, generic graph Transformer framing.

## Must-Prove Claims

- BPMC improves accuracy over direct graph feature controls and GNN baselines.
- Boundary token preservation is necessary.
- Gains are not explained by full attention, random merge, parameter count, or fixed basis features.

## First Runs To Launch

1. M0 Cora split0 sanity.
2. M1 split0 smoke on Cora, CiteSeer, Actor, Chameleon, Squirrel.
3. If Gate0 misses, run bounded triage and at most 2 minimal rescue iterations if there is a concrete fixable hypothesis.
4. 3-split Gate0 expansion only if original or rescued smoke passes.

## Next Action

Proceed to `/experiment-bridge` for BPMC Gate0 implementation.
