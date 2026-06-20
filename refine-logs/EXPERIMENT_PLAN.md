# BPMC Strict Gate0 Experiment Plan

**Method**: Boundary-Preserving Message Coarsening for Node Classification  
**Stage**: Gate0 M0/M1 only  
**Primary metric**: node classification accuracy  
**Rule**: accuracy-first; Gate miss triggers bounded triage, not instant abandonment

## M0: Implementation Sanity

Goal: verify that the BPMC implementation is not just a larger GAT/full-attention model.

Run on Cora split0 only:

| Variant | Purpose |
|---|---|
| `raw_x_lr` | raw feature control |
| `basis_concat_lr` | strong no-training graph feature control |
| `gcn` | standard message passing |
| `gat` | edge attention baseline |
| `full_attention_ego` | matched token attention without coarsening |
| `bpmc_random_merge_k4` | random merge ablation |
| `bpmc_no_boundary_k4` | test boundary preservation |
| `bpmc_full_k4` | proposed method |

M0 pass conditions:

- Training/evaluation runs without leakage.
- `bpmc_full_k4` is not worse than `gcn/gat` by more than 0.5pp.
- `bpmc_full_k4` beats either `random_merge` or `no_boundary`; otherwise mechanism unsupported.

If M0 fails, run the bounded rescue protocol below before deciding whether to stop.

## M1: Accuracy Gate

Datasets:

- Cora, CiteSeer, PubMed: random 10/10/80.
- Actor, Chameleon, Squirrel: Geom-GCN 48/32/20.

Seeds/splits:

- First pass: split0 only for all six datasets.
- Expand only if split0 macro mean is positive.
- Expanded Gate0: 3 seeds/splits minimum.

Variants:

| Group | Variants |
|---|---|
| Direct controls | `raw_x_lr`, `basis_concat_lr`, `best_single_basis_block_lr` |
| GNN controls | `gcn`, `gat`, `graphsage` |
| Token controls | `full_attention_ego`, feasible Tokenphormer/NAGphormer-lite control |
| SSL controls if frozen embedding | `grace_lite`, `bgrl_lite`, `graphmae_lite` |
| BPMC | `bpmc_k2`, `bpmc_k4`, `bpmc_k8` |
| Ablations | `random_merge`, `no_boundary`, `consensus_only`, `boundary_only`, `matched_params` |

## Hard PASS Criteria

All must hold:

- Macro mean beats `max(raw_x_lr, basis_concat_lr, best_single_basis_block_lr)` by >= +0.5pp.
- At least 4/6 datasets improve over the best direct control.
- At least 2/3 heterophily datasets improve.
- Full BPMC beats `random_merge` and `no_boundary`.
- Full BPMC is not explained by parameter count or full attention.

## Gate Miss / Hard FAIL Triage

Gate0 is a decision checkpoint, not a guillotine. If a hard condition is missed, first classify the failure and decide whether a small, falsifiable rescue attempt is justified.

Immediate hard stop only if any hold:

- Any label leakage is found.
- The result is only efficiency/proxy improvement with no accuracy path.
- After rescue, direct controls or full attention still match BPMC and boundary preservation still has no measurable effect.
- Gains require dataset-specific tuning of `K` or other per-dataset knobs.

Bounded rescue is allowed if at least one fixable signal exists:

- Implementation/training instability is plausible.
- Full BPMC beats at least one killer ablation (`random_merge`, `no_boundary`, `matched_params`) on multiple datasets.
- Macro mean is close to the direct-control target, but one or two datasets show clear collapse that has a concrete design explanation.
- A single design choice is likely wrong, such as boundary scoring, coarsening metric, or consensus/boundary token budget.

Rescue budget:

- At most 2 rescue iterations before returning to idea discovery or pivoting.
- Each rescue must have one written hypothesis, one minimal change, and one predeclared expected outcome.
- Do not add a full baseline matrix, broad hyperparameter sweep, or diagnostic/negative-result paper plan during rescue.
- After each rescue, rerun the same Gate0 comparison set and update the tracker.

## First Runs To Launch

1. Cora split0 M0.
2. Cora/CiteSeer/Actor/Chameleon/Squirrel split0 M1 smoke.
3. If positive, add PubMed and expand to 3 splits.

## Claim Matrix

| Outcome | Allowed Claim |
|---|---|
| Beats all Gate0 criteria | BPMC is a viable positive-method candidate; proceed to result-to-claim. |
| Beats GCN/GAT but not direct basis controls | Gate miss; allow rescue only if failure is clearly fixable and close to threshold. |
| Boundary ablation no effect | Gate miss; rescue only if boundary scoring/token budget has an obvious fix. |
| Only heterophily improves | Hold; do not expand unless macro mean positive and story is still method-improvement. |
| Only calibration/efficiency improves | Stop under current project objective unless a concrete accuracy rescue exists. |
