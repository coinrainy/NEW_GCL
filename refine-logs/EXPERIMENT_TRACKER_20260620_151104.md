# Experiment Tracker: RawSafe TRAIL-SSL Gate 0

**Date**: 2026-06-20
**Current verdict**: Gate0-FAIL

| Run ID | Block | Dataset | Variant | Status | Notes |
|---|---|---|---|---|---|
| RST-M0 | M0 sanity | Cora/Actor | 8 systems | DONE | sanity-first stage |
| RST-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | 10 systems | DONE | Strict Gate0 failed: mean vs direct best -22.622 pp < +1.0; only 1/5 datasets within -0.3 pp of direct best; Actor raw-safe condition failed (-1.272 pp) |
| RST-M1-DECISION | decision | aggregate | all | DONE | mean vs direct -22.622 pp |
| RST-M1-ABL | novelty ablation | conditional | branch/bottleneck variants | NOT-RUN | outside requested M0/M1 pilot; only after PASS/result-to-claim |

## 下一步命令

```text
[$idea-discovery](/root/aris_repo/skills/skills-codex/idea-discovery/SKILL.md) RawSafe TRAIL-SSL Gate 0 失败后，停止该路线并切换到新的图节点分类正向方法 idea。
```
