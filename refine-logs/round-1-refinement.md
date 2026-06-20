# Round 1 Refinement: ELPA-GSSL

## Problem Anchor

- **Bottom-line problem**: We need a new graph self-supervised method for node classification that can improve frozen embedding + logistic regression `test_acc` over strong recent GCL/GSSL baselines.
- **Must-solve bottleneck**: Recent attempts that patch augmentation, negatives, feature/graph gates, or diffusion-trajectory reconstruction failed Gate 0; the new method must change the training objective in a way that is directly aligned with the final linear-probe evaluation.
- **Non-goals**: Do not continue ACR-GCL semantic rewiring, GSC-GCL negative calibration, GateMix feature/graph reliability gates, or RawSafe TRAIL diffusion-trajectory reconstruction. Do not pursue diagnostic or negative-result papers by default.
- **Constraints**: Use existing PyTorch/PyG-style node-classification pipeline; no labels during representation training; primary metric is frozen embedding + logistic regression `test_acc`; cheap Gate 0 must finish before any full baseline matrix.
- **Success condition**: On Cora/CiteSeer and heterophily datasets such as Actor/Chameleon/Squirrel, the method must beat strong SSL controls and its own no-probe / ordinary-CE ablations by the predeclared accuracy gate.

## Anchor Check

- **Original bottleneck**: Prior routes improved or modified proxy mechanisms, but proxy improvements did not reliably transfer to frozen LR `test_acc`.
- **Why the revised method still addresses it**: ELPA keeps the final evaluation interface, a frozen encoder plus a linear classifier, inside the SSL training objective through a differentiable ridge probe.
- **Reviewer suggestions rejected as drift**: Adding learned task weighting, edge policies, node reliability gates, role-heavy multi-pretext branches, or dataset-specific task sampling would drift back into previous failed "better proxy" patterns.

## Simplicity Check

- **Dominant contribution after revision**: differentiable linear-probe query loss for graph SSL.
- **Components removed or merged**: role episodes removed from Gate0 M0/M1; episode bank reduced to content k-means and one PPR propagation source; no learned task weights.
- **Reviewer suggestions rejected as unnecessary complexity**: none of the suggested simplifications were rejected.
- **Why the remaining mechanism is the smallest adequate route**: the only new object is the through-probe loss; all pseudo labels are fixed data construction and all final evaluation machinery is reused.

## Changes Made

### 1. Narrowed the episode bank

- **Reviewer said**: Three episode families dilute contribution quality.
- **Action**: Gate0 uses only `content_only` and `content_ppr` episodes; role episodes are moved to a future optional branch and are not part of the recommended plan.
- **Impact**: ELPA is less like PARETOGNN or generic multi-pretext SSL.

### 2. Froze the implementable M0 spec

- **Reviewer said**: M0/M1 lack exact settings.
- **Action**: Freeze `K_way=8`, `N_support=8`, `N_query=32`, `episodes_per_epoch=32`, `ridge_lambda=1e-2`, `anti_collapse=VICReg-style variance/covariance`, and solver `torch.linalg.solve`.
- **Impact**: `experiment-bridge` can implement without method ambiguity.

### 3. Strengthened novelty-isolation controls

- **Reviewer said**: Gate0 must prove the through-probe gradient matters.
- **Action**: Mandatory controls now include `pseudo_ce_bank`, `ridge_no_grad`, `naq_style_proto`, `random_episode_labels`, single-source variants, and SSL baselines.
- **Impact**: A pass can support the actual contribution; a fail immediately stops the route.

## Revised Proposal

# Research Proposal: ELPA-GSSL

## Problem Anchor

- **Bottom-line problem**: We need a new graph self-supervised method for node classification that can improve frozen embedding + logistic regression `test_acc` over strong recent GCL/GSSL baselines.
- **Must-solve bottleneck**: Recent attempts that patch augmentation, negatives, feature/graph gates, or diffusion-trajectory reconstruction failed Gate 0; the new method must change the training objective in a way that is directly aligned with the final linear-probe evaluation.
- **Non-goals**: Do not continue ACR-GCL semantic rewiring, GSC-GCL negative calibration, GateMix feature/graph reliability gates, or RawSafe TRAIL diffusion-trajectory reconstruction. Do not pursue diagnostic or negative-result papers by default.
- **Constraints**: Use existing PyTorch/PyG-style node-classification pipeline; no labels during representation training; primary metric is frozen embedding + logistic regression `test_acc`; cheap Gate 0 must finish before any full baseline matrix.
- **Success condition**: On Cora/CiteSeer and heterophily datasets such as Actor/Chameleon/Squirrel, the method must beat strong SSL controls and its own no-probe / ordinary-CE ablations by the predeclared accuracy gate.

## Method Thesis

ELPA-GSSL trains a graph encoder by differentiating through a closed-form linear probe on unlabeled node-classification episodes, so the SSL objective optimizes the same interface used by frozen logistic-regression node classification.

## Proposed Method

1. Generate a fixed, small episode bank from unlabeled graph signals:
   - `content_only`: balanced k-means pseudo classes over normalized raw features.
   - `content_ppr`: content pseudo seeds propagated once through a fixed PPR-smoothed graph; keep high-confidence pseudo labels only.
2. For each episode, sample `K_way=8`, `N_support=8` per pseudo class, and `N_query=32` per pseudo class when enough nodes exist; otherwise use the largest balanced subset and record the effective counts.
3. Encode the graph with a reused MLP/GCN/GPR-style encoder.
4. Fit a differentiable ridge probe on support embeddings:
   ```text
   W_e*(theta) = (H_S^T H_S + lambda I)^(-1) H_S^T Y_S
   ```
   using batched `torch.linalg.solve`, `lambda=1e-2`.
5. Update encoder parameters using query cross-entropy:
   ```text
   L = mean_e CE(H_Q W_e*(theta), y_Q) + beta * L_anticollapse(H)
   ```
   with `episodes_per_epoch=32`, `beta=1.0`, and VICReg-style variance/covariance anti-collapse.
6. At final evaluation, discard episode generation, ridge probes, and projection head; train the existing frozen logistic-regression evaluator on real train labels and report `test_acc`.

## Contribution Boundary

The contribution is not the pseudo labels, the support/query sampler, or a new pretext bank. The contribution is the through-probe query objective for graph SSL. The method is viable only if `elpa_full` beats:

- the same pseudo labels trained with an ordinary CE head,
- the same ridge probe with gradients stopped through `W_e*`,
- a NaQ-style prototype episode baseline,
- strong SSL controls such as GRACE-lite, BGRL-lite, and GraphMAE-lite.

## Critical Risks

- **NaQ overlap**: If `naq_style_proto` matches ELPA, the contribution is not distinct.
- **Pseudo-label shortcut**: If `pseudo_ce_bank` matches ELPA, the method is only pseudo-label engineering.
- **Solver novelty risk**: If `ridge_no_grad` matches ELPA, differentiating through the probe is unnecessary.
- **Homophily-only risk**: If gains occur only on Cora/CiteSeer, the route is too narrow for the project goal.

## Gate0-Only Validation Sketch

M0 should only confirm implementation sanity and pseudo episode health. M1 is the decisive accuracy gate. If M1 fails, stop ELPA-GSSL and pivot; do not expand into a full baseline matrix or diagnostic paper.
