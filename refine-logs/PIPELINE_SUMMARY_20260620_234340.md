# Pipeline Summary

**Problem**: New positive graph SSL/GCL method for node classification after RawSafe TRAIL-SSL Gate0 failure.  
**Final Method Thesis**: ELPA-GSSL trains graph encoders by differentiating through closed-form linear probes on unlabeled episodes so SSL directly optimizes frozen linear-probe readiness.  
**Final Verdict**: PROCEED_WITH_CAUTION to Gate0 only  
**Date**: 2026-06-20

## Final Deliverables

- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`

## Contribution Snapshot

- **Dominant contribution**: differentiable linear-probe query loss for graph SSL.
- **Optional supporting contribution**: none for Gate0.
- **Explicitly rejected complexity**: learned task weights, role-heavy multi-pretext bank, edge policies, negative calibration, reliability gates, diffusion trajectory targets.

## Must-Prove Claims

- `elpa_full` improves frozen LR `test_acc` over strong SSL controls.
- The gain comes from gradients through the ridge probe, not pseudo labels or episode generation alone.

## First Runs to Launch

1. M0 Cora sanity: `raw_x`, SSL controls, `pseudo_ce_bank`, `ridge_no_grad`, `elpa_full`.
2. M0 Actor sanity: same systems, check no immediate heterophily collapse.
3. M1 five-dataset Gate0 if M0 passes.

## Main Risks

- **Pseudo-label shortcut**: controlled by `pseudo_ce_bank` and single-source variants.
- **NaQ overlap**: controlled by `naq_style_proto`.
- **Solver irrelevance**: controlled by `ridge_no_grad`.

## Next Action

Run `/experiment-bridge` for ELPA-GSSL Gate0 M0/M1.
