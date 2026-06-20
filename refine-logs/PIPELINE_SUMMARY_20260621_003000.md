# Pipeline Summary: ProbeSketch-SSL Idea Discovery

**Date**: 2026-06-21  
**Requested objective**: new graph self-supervised / contrastive method idea for stable node-classification improvements and a positive method paper.  
**Final recommendation**: ProbeSketch-SSL, Gate0 only.

## What Changed

The initial compatibility-distillation direction was rejected after a no-training sanity test. `compat_feature_lr` scored 0.404 mean test accuracy, far below `basis_concat_lr` at 0.605. The pipeline pivoted to the surviving empirical signal: high-dimensional multi-basis features are strong, but need to be turned into a compact, self-supervised, linear-probe-preserving representation to become a viable method contribution.

## Deliverables

- Idea report: `idea-stage/IDEA_REPORT.md`
- Timestamped report: `idea-stage/IDEA_REPORT_20260621_003000.md`
- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Refinement report: `refine-logs/REFINEMENT_REPORT.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`
- Sanity script: `experiments/lcd_gssl/lcd_no_training_sanity.py`
- Sanity result: `experiments/lcd_gssl/no_training_sanity.json`
- Review trace: `.aris/traces/idea-discovery/2026-06-21_run01/`

## Next Action

Run `/experiment-bridge` on ProbeSketch M0/M1 only. If strict Gate0 fails, stop and pivot again. If it passes, run `/result-to-claim` before any full experimental expansion or paper drafting.
