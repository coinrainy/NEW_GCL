# Experiment Tracker: GateMix-GCL Gate 0

**Date**: 2026-06-20
**Current verdict**: Gate0-FAIL

| Run ID | Block | Dataset | Variant | Status | Notes |
|---|---|---|---|---|---|
| GM-M0 | M0 sanity | Cora/Actor | all 6 variants | DONE | sanity-first stage executed or resume-loaded |
| GM-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | all 6 variants | DONE | Accuracy-first gate failed or node-wise gate did not beat capacity/global-mix controls. |
| GM-M1-DECISION | decision | aggregate | all | DONE | mean delta vs base -2.138 pp |
| GM-M1-ABL | deletion ablation | conditional | deletion variants | SKIPPED | only allowed after PASS/BORDERLINE and not run in this bridge |

## 下一步命令

```text
[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) GCL 小补丁路线 Gate 0 失败后，切换到新的图节点分类正向方法 idea，不再继续 GateMix 诊断/负结果补充。
```
