# Research Proposal: ELPA-GSSL

## Problem Anchor

- **Bottom-line problem**: We need a new graph self-supervised method for node classification that can improve frozen embedding + logistic regression `test_acc` over strong recent GCL/GSSL baselines.
- **Must-solve bottleneck**: Recent attempts that patch augmentation, negatives, feature/graph gates, or diffusion-trajectory reconstruction failed Gate 0; the new method must change the training objective in a way that is directly aligned with the final linear-probe evaluation.
- **Non-goals**: Do not continue ACR-GCL semantic rewiring, GSC-GCL negative calibration, GateMix feature/graph reliability gates, or RawSafe TRAIL diffusion-trajectory reconstruction. Do not pursue diagnostic or negative-result papers by default.
- **Constraints**: Use existing PyTorch/PyG-style node-classification pipeline; no labels during representation training; primary metric is frozen embedding + logistic regression `test_acc`; cheap Gate 0 must finish before any full baseline matrix.
- **Success condition**: On Cora/CiteSeer and heterophily datasets such as Actor/Chameleon/Squirrel, the method must beat strong SSL controls and its own no-probe / ordinary-CE ablations by the predeclared accuracy gate.

## Technical Gap

Most node-level GCL methods optimize a proxy that is only indirectly related to the final frozen linear classifier: view agreement, negative separation, reconstruction, uncertainty weighting, spectral filtering, or edge-policy quality. The project has already tested several versions of this pattern and saw that better proxy behavior often does not become better `test_acc`.

The missing mechanism is a self-supervised training objective that directly asks: after seeing only a few pseudo-labeled support nodes from an unlabeled graph-derived task, can a simple linear classifier solve the remaining pseudo-query nodes from the encoder representation? This is closer to the final evaluation format than contrastive agreement or reconstruction, but it must be sharply distinguished from generic multi-pretext SSL and from NaQ-style few-shot node-classification episode generation.

## Method Thesis

- **One-sentence thesis**: ELPA-GSSL trains graph encoders by differentiating through closed-form linear probes on unlabeled node-classification episodes, aligning self-supervised representation learning with the frozen logistic-regression evaluation used for node classification.
- **Why this is the smallest adequate intervention**: It keeps the backbone, data splits, and final evaluator unchanged; only the training loss changes from proxy agreement/reconstruction to query performance after a linear probe.
- **Why this route is timely**: Recent graph SSL has many stronger view/reconstruction recipes, but little work makes the final linear-probe interface itself the self-supervised objective for ordinary transductive node classification.

## Contribution Focus

- **Dominant contribution**: A probe-aligned episodic graph SSL objective for unlabeled node classification.
- **Optional supporting contribution**: A small fixed episode bank that covers content, propagation, and structural-role pseudo tasks without claiming novelty for the bank itself.
- **Explicit non-contributions**: New graph augmentation, negative mining, node-wise gating, diffusion trajectory compression, or a new message-passing architecture.

## Proposed Method

### Complexity Budget

- **Frozen / reused backbone**: Existing MLP/GCN/GPR-style encoders and the existing frozen logistic-regression evaluator.
- **New trainable components**: Encoder parameters and a projection head used only during SSL training.
- **Tempting additions intentionally not used**: learned task weighting, edge add/drop policies, reliability gates, contrastive negative masks, dataset-specific loss tuning.

### System Overview

```text
Raw graph (X, A)
  -> fixed unlabeled episode generator
  -> episode e = (support nodes S_e, query nodes Q_e, pseudo labels y_e)
  -> encoder f_theta(X, A) = H
  -> closed-form ridge probe W_e*(theta) fit on H[S_e]
  -> query loss on H[Q_e]
  -> update theta only

Final evaluation:
  freeze f_theta -> compute H -> train standard logistic regression on real train labels -> report test_acc
```

### Core Mechanism

For each episode `e`, support embeddings `H_S`, query embeddings `H_Q`, and one-hot pseudo labels `Y_S`, compute a ridge probe:

```text
W_e*(theta) = (H_S^T H_S + lambda I)^(-1) H_S^T Y_S
logits_Q = H_Q W_e*(theta)
L_ELPA = mean_e CE(logits_Q, y_Q) + beta * anti_collapse(H)
```

The key detail is that gradients pass through `W_e*(theta)`. This prevents the method from being merely "train on pseudo labels"; the representation is optimized for how easily a linear classifier can be fit from a tiny support subset and transferred to query nodes.

### Episode Bank

The bank is deliberately fixed and small:

1. **Content episodes**: balanced pseudo classes from k-means over normalized raw features.
2. **Propagation episodes**: pseudo classes generated by propagating content pseudo seeds on original/PPR/feature-kNN graphs, then sampling high-confidence support/query sets.
3. **Role episodes**: degree/WL/egonet-profile buckets, used to expose structural-role signals that are useful on heterophily graphs.

The paper does not claim that these pseudo labels are novel. They are the unlabeled tasks used to instantiate the probe-alignment objective.

### Training Plan

- Sample a mini-batch of episodes each epoch.
- Encode the full graph once per epoch or per episode group.
- Fit differentiable ridge probes for each episode.
- Optimize query cross-entropy plus anti-collapse variance/covariance regularization.
- Use fixed loss weights and fixed episode-family sampling across datasets.

### Inference Path

At test time, discard pseudo tasks, support/query construction, ridge probes, and the projection head. Use only the frozen encoder embedding in the standard logistic-regression evaluator.

## Novelty and Elegance Argument

Closest work creates serious risk:

- **NaQ** uses unsupervised support/query episodes for few-shot node classification; ELPA differs by targeting ordinary transductive graph SSL embeddings and differentiating through a closed-form linear probe as the representation objective.
- **Transductive Linear Probing** evaluates SSL graph embeddings under a few-shot linear-probe framework; ELPA turns that interface into training.
- **PARETOGNN / AutoSSL-like methods** combine multiple pretext tasks; ELPA has one loss shape, the through-probe query loss, and treats pseudo-task sources as data construction only.
- **R2D2 / MetaOptNet** differentiate through linear solvers in meta-learning; ELPA adapts this solver-aligned idea to unlabeled graph-derived pseudo episodes and frozen node-classification representation learning.

The novelty is moderate rather than guaranteed. The method is only worth pursuing if Gate 0 shows that through-probe alignment beats ordinary pseudo-label CE, no-gradient ridge probes, NaQ-style episodes, and GraphMAE/BGRL/GRACE-like SSL controls.

## Claim-Driven Validation Sketch

### Claim 1: Probe-aligned episodic SSL improves frozen node-classification embeddings

- **Minimal experiment**: M1 on Cora, CiteSeer, Actor, Chameleon, Squirrel with 3 seeds/splits.
- **Baselines / ablations**: raw features, GRACE-lite, BGRL-lite, GraphMAE-lite, NaQ-style episode loss, same pseudo labels with ordinary CE head, same bank with no gradient through ridge probe, single-source episode variants.
- **Metric**: frozen embedding + logistic regression `test_acc`.
- **Expected evidence**: ELPA beats the strongest SSL control by at least +1.0 pp macro mean and does not collapse on heterophily datasets.

### Claim 2: The gain comes from differentiating through the linear-probe interface

- **Minimal experiment**: Compare `elpa_full` against `pseudo_ce_bank`, `ridge_no_grad`, `naq_style_proto`, and each single episode family.
- **Metric**: `test_acc`; pseudo-query accuracy is only secondary.
- **Expected evidence**: `elpa_full` is clearly better than no-gradient and ordinary-CE variants; otherwise the core contribution is unsupported.

## Experiment Handoff Inputs

- **Must-prove claims**: C1 probe alignment improves real frozen LR accuracy; C2 through-probe gradients are necessary.
- **Must-run ablations**: `pseudo_ce_bank`, `ridge_no_grad`, `content_only`, `propagation_only`, `role_only`, `naq_style_proto`, `random_episode_labels`.
- **Critical datasets / metrics**: Cora/CiteSeer plus Actor/Chameleon/Squirrel; primary metric is `test_acc`.
- **Highest-risk assumptions**: pseudo episodes may align with easy homophilic labels only; novelty may collapse into NaQ or multi-pretext SSL if through-probe ablation is weak.

## Compute & Timeline Estimate

- **Estimated GPU-hours**: Gate 0 M0/M1 roughly 2-6 GPU-hours depending on encoder and episode count.
- **Data / annotation cost**: none beyond standard benchmark labels used only for final evaluation.
- **Timeline**: 1-2 days implementation for M0/M1 pilot if reusing existing data/evaluator code.
