# RawSafe TRAIL-SSL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `/root/autodl-tmp/NEW_GCL/experiments/rawsafe_trail/results/gate0_20260620_144503`
**Verdict**: **Gate0-FAIL**
**Reason**: Strict Gate0 failed: mean vs direct best -22.622 pp < +1.0; only 1/5 datasets within -0.3 pp of direct best; Actor raw-safe condition failed (-1.272 pp)

## Accuracy Gate Summary

| Dataset | Runs | RawSafe | Direct Best | Best Direct Variant | Delta Direct (pp) | Raw X | RawMAE | GraphMAE-lite | Learned PROP | h_raw only | h_trail only |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cora | 3 | 0.4628 | 0.8369 | trail_x0_4 | -37.408 | 0.5454 | 0.3017 | 0.5312 | 0.3020 | 0.5587 | 0.1942 |
| citeseer | 3 | 0.4127 | 0.7341 | trail_x0_4 | -32.138 | 0.6587 | 0.2117 | 0.2423 | 0.2117 | 0.5850 | 0.1982 |
| actor | 3 | 0.3518 | 0.3493 | raw_x | 0.241 | 0.3493 | 0.3601 | 0.2976 | 0.2794 | 0.3645 | 0.3136 |
| chameleon | 3 | 0.4488 | 0.6711 | trail_plus_diff | -22.222 | 0.4437 | 0.2668 | 0.3224 | 0.2931 | 0.3896 | 0.4006 |
| squirrel | 3 | 0.3353 | 0.5511 | trail_plus_diff | -21.582 | 0.3215 | 0.2229 | 0.2619 | 0.2354 | 0.3068 | 0.2773 |

## Strict Gate Rule

- PASS requires macro mean RawSafe minus per-dataset direct best >= +1.0 pp.
- At least 4/5 datasets must be no worse than direct best by more than -0.3 pp.
- Actor RawSafe must not fall below `raw_x` or trained `h_raw_only` by more than -0.3 pp.
- Macro mean must beat `raw_mae` / `graphmae_lite` by >= +1.0 pp.
- `learned_prop_coeff` is reported as a PROP-style pressure test but is not a hard PASS condition in the written M1 criteria.
- `test_acc` is decisive; mechanism metrics cannot override this gate.

## Decision

RawSafe TRAIL-SSL stops here under the current project rule. Do not run full main experiments, strong baseline matrices, or diagnostic/negative-result supplements.

## 下一步命令

```text
[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) RawSafe TRAIL-SSL Gate 0 失败后，停止该路线并切换到新的图节点分类正向方法 idea。
```
