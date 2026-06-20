# GateMix-GCL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `experiments/gatemix_gcl/results/gate0_20260620_131401`
**Verdict**: **Gate0-FAIL**
**Reason**: Accuracy-first gate failed or node-wise gate did not beat capacity/global-mix controls.

## Accuracy Gate Summary

| Dataset | Runs | Base Acc | GateMix Acc | Delta Base (pp) | Delta Concat (pp) | Delta GlobalMix (pp) | Gate Mean | Gate Std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| actor | 3 | 0.2658 | 0.3200 | 5.417 | 0.592 | -0.132 | 0.498 | 0.143 |
| chameleon | 3 | 0.3077 | 0.3509 | 4.313 | -2.997 | -1.243 | 0.475 | 0.145 |
| citeseer | 3 | 0.6815 | 0.5211 | -16.038 | -12.314 | -12.403 | 0.475 | 0.123 |
| cora | 3 | 0.5200 | 0.4688 | -5.120 | -8.748 | 3.075 | 0.556 | 0.123 |
| squirrel | 3 | 0.2590 | 0.2664 | 0.736 | 0.833 | 2.722 | 0.514 | 0.142 |

## Gate Rule

- PASS: at least 4/5 datasets non-negative vs `base_grace`, mean delta >= +0.5 pp, heterophily 2/3 positive with mean >= +0.5 pp, no dataset below -0.7 pp, and GateMix beats `concat` plus `global_mix` on overall mean.
- FAIL: mean delta < +0.5 pp, or heterophily fewer than 2/3 positive, or any dataset below -1.0 pp, or concat/global_mix matches or beats GateMix.
- Mechanism metrics are secondary only and cannot override accuracy.

## Decision

GateMix-GCL stops here. Do not run full main experiments, strong baseline matrices, diagnostic supplements, or negative-paper follow-ups.

## 下一步命令

```text
[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) GCL 小补丁路线 Gate 0 失败后，切换到新的图节点分类正向方法 idea，不再继续 GateMix 诊断/负结果补充。
```
