# Refinement Report

**Problem**: Find a new positive graph SSL/GCL node-classification idea after RawSafe TRAIL-SSL Gate0 failure.  
**Initial approach**: TaskForge-SSL synthetic node-classification tasks.  
**Final method**: ELPA-GSSL, Episodic Linear-Probe Alignment for Graph SSL.  
**Date**: 2026-06-20  
**Rounds**: 1  
**Final score**: 7.1 / 10  
**Final verdict**: REVISE; proceed only to Gate0 M0/M1.

## Output Files

- Review summary: `refine-logs/REVIEW_SUMMARY.md`
- Final proposal: `refine-logs/FINAL_PROPOSAL.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`

## Score Evolution

| Round | Problem Fidelity | Method Specificity | Contribution Quality | Frontier Leverage | Feasibility | Validation Focus | Venue Readiness | Overall | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 8.5 | 6.8 | 6.5 | 6.5 | 7.5 | 8.5 | 6.0 | 7.1 | REVISE |

## Method Evolution Highlights

1. Renamed broad TaskForge to **ELPA-GSSL** to center the through-probe objective.
2. Removed role episodes from the recommended Gate0 path.
3. Froze a concrete implementable M0/M1 spec: content-only and content+PPR episodes, fixed support/query sizes, fixed ridge lambda, fixed solver.
4. Added hard novelty controls: `pseudo_ce_bank`, `ridge_no_grad`, `naq_style_proto`, `random_episode_labels`.

## Remaining Weaknesses

ELPA is not a fully validated idea yet. Novelty score is moderate, and the reviewer explicitly judged the method as REVISE rather than READY. The only acceptable next step is a cheap Gate0 accuracy pilot. If Gate0 fails, the route stops.

## Raw Reviewer Responses

<details>
<summary>Round 1 Review</summary>

See `refine-logs/round-1-review.md`.

</details>

## Next Steps

Proceed to `/experiment-bridge` for ELPA-GSSL Gate0 M0/M1 only.
