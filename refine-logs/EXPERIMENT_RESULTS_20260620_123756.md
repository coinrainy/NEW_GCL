# GSC-GCL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `/root/autodl-tmp/NEW_GCL/experiments/gsc_gcl/results/gate0_20260620_123118`
**Verdict**: **Gate0-FAIL**
**Reason**: Accuracy-first gate failed; mechanism metrics cannot justify continuation.

## Accuracy Gate Summary

| Dataset | Runs | Base Acc | GSC Acc | Delta Acc (pp) | Delta Std (pp) |
|---|---:|---:|---:|---:|---:|
| actor | 3 | 0.2658 | 0.2651 | -0.066 | 0.066 |
| chameleon | 3 | 0.3077 | 0.3077 | +0.000 | 0.658 |
| citeseer | 3 | 0.6815 | 0.6834 | +0.189 | 0.038 |
| cora | 3 | 0.5200 | 0.5203 | +0.031 | 0.053 |
| squirrel | 3 | 0.2590 | 0.2581 | -0.096 | 0.166 |

## Gate Rule

- PASS: at least 4/5 datasets positive, mean delta >= 0.5 pp, and no dataset below -0.5 pp.
- FAIL: mean delta <= 0, or fewer than 3/5 positive datasets, or any dataset below -1.0 pp.
- Mechanism metrics are logged only as secondary annotations.

## Decision

GSC-GCL stops here. Do not run full main experiments, diagnostic supplements, or negative-paper follow-ups.

## Pivot Command

GSC-GCL has failed Gate 0. The next method idea should switch to the backup from `idea-stage/IDEA_REPORT.md`, not continue this route:

```text
[$experiment-plan](/root/aris_repo/skills/skills-codex/experiment-plan/SKILL.md) 为 GateMix-GCL 形成 Gate 0 accuracy-first 实验计划：只设计 M0/M1 pilot，主判据是节点分类 accuracy；沿用 GSC-GCL 的停止规则，如果不能稳定超过同 backbone baseline，立即停止，不进入全量主实验或诊断/负结果补充。
```
