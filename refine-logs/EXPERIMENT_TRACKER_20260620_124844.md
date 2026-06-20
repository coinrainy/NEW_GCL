# Experiment Tracker: GateMix-GCL Gate 0

**Date**: 2026-06-20  
**Status**: planned  
**Active idea**: GateMix-GCL  
**Plan**: `refine-logs/EXPERIMENT_PLAN.md`

## Gate Status

| Gate | Status | Decision |
|---|---|---|
| M0 sanity | PENDING | Must pass before M1 |
| M1 accuracy pilot | PENDING | Main continue/stop gate |
| M1 decision | PENDING | PASS/BORDERLINE/FAIL |
| Gate deletion ablation | CONDITIONAL | Only after PASS/BORDERLINE |

## Planned Runs

| Run ID | Block | Dataset | Split/Seed | Variant | Status | Notes |
|---|---|---|---|---|---|---|
| GM-M0-001 | M0 | Cora | seed0 | base_grace | TODO | 5 epoch smoke |
| GM-M0-002 | M0 | Cora | seed0 | feature_only | TODO | 5 epoch smoke |
| GM-M0-003 | M0 | Cora | seed0 | graph_only | TODO | 5 epoch smoke |
| GM-M0-004 | M0 | Cora | seed0 | concat | TODO | 5 epoch smoke |
| GM-M0-005 | M0 | Cora | seed0 | global_mix | TODO | 5 epoch smoke |
| GM-M0-006 | M0 | Cora | seed0 | gatemix | TODO | 5 epoch smoke |
| GM-M0-007 | M0 | Actor | split0 | base_grace | TODO | 5 epoch smoke |
| GM-M0-008 | M0 | Actor | split0 | feature_only | TODO | 5 epoch smoke |
| GM-M0-009 | M0 | Actor | split0 | graph_only | TODO | 5 epoch smoke |
| GM-M0-010 | M0 | Actor | split0 | concat | TODO | 5 epoch smoke |
| GM-M0-011 | M0 | Actor | split0 | global_mix | TODO | 5 epoch smoke |
| GM-M0-012 | M0 | Actor | split0 | gatemix | TODO | 5 epoch smoke |
| GM-M1-001 | M1 | Cora | seeds 0-2 | all 6 variants | TODO | accuracy pilot |
| GM-M1-002 | M1 | CiteSeer | seeds 0-2 | all 6 variants | TODO | accuracy pilot |
| GM-M1-003 | M1 | Actor | splits 0-2 | all 6 variants | TODO | accuracy pilot |
| GM-M1-004 | M1 | Chameleon | splits 0-2 | all 6 variants | TODO | accuracy pilot |
| GM-M1-005 | M1 | Squirrel | splits 0-2 | all 6 variants | TODO | accuracy pilot |
| GM-M1-DECISION | M1 decision | aggregate | all | all | TODO | write PASS/BORDERLINE/FAIL |
| GM-M1-ABL-001 | M1 ablation | Cora/Actor/Chameleon/Squirrel | seed/split0 | deletion variants | CONDITIONAL | only if M1 pass/borderline |

## Decision Rule

PASS requires:

- At least 4/5 datasets non-negative vs `base_grace`.
- Overall mean delta >= +0.5 pp.
- Actor/Chameleon/Squirrel at least 2/3 positive and heterophily mean >= +0.5 pp.
- No dataset average drop below -0.7 pp.
- GateMix beats `concat` and `global_mix` on overall mean.

FAIL if:

- Overall mean delta < +0.5 pp, or
- heterophily positives fewer than 2/3, or
- any dataset average drop below -1.0 pp, or
- concat/global_mix matches or beats GateMix.

## Notes

- Mechanism metrics are secondary only.
- Do not add full main experiments before M1 decision.
- Do not continue GateMix as diagnostic/negative route if Gate0 fails.
