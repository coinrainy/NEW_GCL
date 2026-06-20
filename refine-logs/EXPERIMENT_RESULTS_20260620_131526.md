# GateMix-GCL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `experiments/gatemix_gcl/results/gate0_20260620_131401`
**Verdict**: **Gate0-FAIL**
**Reason**: Accuracy-first gate failed or node-wise gate did not beat capacity/global-mix controls.

## Accuracy Gate Summary

| Dataset | Runs | Base Acc | GateMix Acc | Delta Base (pp) | Delta Concat (pp) | Delta GlobalMix (pp) | Gate Mean | Gate Std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| actor | 1 | 0.2566 | 0.2717 | 1.513 | -1.579 | 1.118 | 0.519 | 0.155 |
| cora | 1 | 0.3021 | 0.3021 | 0.000 | 0.000 | 0.000 | 0.583 | 0.090 |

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
