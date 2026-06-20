# Refinement Report: ProbeSketch-SSL

**Date**: 2026-06-21  
**Input**: user requested a new GSSL/GCL positive method idea for node-classification improvement.  
**Output**: ProbeSketch-SSL Gate0 proposal and experiment plan.

## Refinement Path

1. Started from the local history and literature landscape, including failed ACR-GCL/GSC-GCL/GateMix/RawSafe routes and the paused ELPA route.
2. Generated COMPASS/LCD as a compatibility-distillation candidate, then subjected it to a strict novelty and empirical sanity review.
3. Implemented a no-training LCD sanity probe and found the compatibility feature loses to `basis_concat_lr` on all tested datasets.
4. Pivoted to the strongest surviving signal: high-dimensional multi-basis features are a strong linear-probe teacher.
5. Refined the new method into ProbeSketch-SSL: compact self-supervised sketching of the teacher's linear-probe-relevant geometry.

## Eliminated During Refinement

| Route | Decision | Reason |
|---|---|---|
| COMPASS / LCD compatibility route | eliminated | `compat_feature_lr` mean 0.404 vs `basis_concat_lr` mean 0.605; all dataset deltas negative. |
| BasisPack as final method | demoted to killer baseline | Strong signal but too close to fixed feature engineering. |
| ELPA-GSSL | paused | Novelty risk against NaQ/TLP/R2D2/PARETOGNN and no longer top candidate. |
| CONSENT-GSSL | eliminated | Too close to pseudo-label/self-training robustness. |

## Final Refined Idea

ProbeSketch-SSL learns a compact embedding from a strong fixed basis teacher using random probe response matching, anchor-rank preservation, and redundancy control. Its paper claim is only viable if it beats the teacher and generic compression controls under frozen logistic-regression evaluation.

## Refined Gate

ProbeSketch may continue past Gate0 only if:

- dimension <= 512
- macro mean beats `basis_concat_lr` by >= +1.0 pp
- macro mean beats `basis_pca_512_lr` by >= +0.7 pp
- at least 4/5 datasets are not worse than `max(raw_x_lr, basis_concat_lr)` by more than -0.5 pp
- Actor is not below `raw_x_lr` by more than -0.3 pp
- no PCA/autoencoder/random-projection control explains the gain

## Artifacts

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/EXPERIMENT_TRACKER.md`
- `.aris/traces/idea-discovery/2026-06-21_run01/`
