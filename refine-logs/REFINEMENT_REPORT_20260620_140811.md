# Refinement Report: RawSafe TRAIL-SSL

**Date**: 2026-06-20  
**Final Verdict**: PROCEED_WITH_CAUTION

## Problem Anchor

GCL 小补丁路线已经失败，需要一个机制不同、低成本可证伪、以 frozen embedding + logistic regression `test_acc` 为主判据的新正向方法 idea。

## Score Snapshot

| Dimension | Score / Status |
|---|---|
| Problem fidelity | strong |
| Method specificity | medium-high |
| Contribution quality | risky |
| Novelty | 4/10 |
| Feasibility | high |
| Validation focus | strong |
| Venue readiness before Gate0 | low |

## Method Evolution

Initial TRAIL was too close to direct `P^kX` features. After review, it was narrowed to RawSafe TRAIL:

1. independent raw branch;
2. low-dimensional trajectory branch;
3. response/difference targets instead of copying `X_0`;
4. strict direct-control Gate0.

## Pushback / Drift Log

| Reviewer Concern | Response |
|---|---|
| This may be SIGN/PROPGCL repackaging. | Make direct trajectory controls decisive; fail if not beaten. |
| Actor collapses under propagation. | Add raw-safe branch and Actor raw-collapse stop rule. |
| GraphMAE/DGMAE already cover reconstruction. | Position only as trajectory-response compression; compare against GraphMAE-lite. |

## Output Files

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/EXPERIMENT_TRACKER.md`

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 基于 RawSafe TRAIL-SSL Gate 0 EXPERIMENT_PLAN，实现并运行 M0/M1 pilot
```
