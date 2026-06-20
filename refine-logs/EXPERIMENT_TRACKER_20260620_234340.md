# ELPA-GSSL Experiment Tracker

**Current stage**: Gate0 planned, not implemented.  
**Current verdict**: PROCEED_WITH_CAUTION to M0/M1 only.  
**Strict boundary**: if M1 fails, stop ELPA-GSSL and pivot; no full main experiment or diagnostic supplement.

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| ELPA-M0 | M0 | sanity | all M0 systems | Cora seed0, Actor split0 | `test_acc`, solver status | MUST | TODO | validates evaluator and ridge solver |
| ELPA-M1 | M1 | canonical Gate0 | all M1 systems | 5 datasets x 3 splits | primary `test_acc` | MUST | TODO | decisive PASS/FAIL |
| ELPA-M1-DECISION | M1 | stop/go | aggregate verdict | M1 summary | macro deltas | MUST | TODO | write Gate0 verdict |
| ELPA-M1-ROLE | M1-Optional | heterophily role probe | role variants | heterophily only | `test_acc` | CONDITIONAL | NOT-RUN | only after M1 PASS |

## Required M0 Systems

`raw_x`, `grace_lite`, `bgrl_lite`, `graphmae_lite`, `pseudo_ce_bank`, `ridge_no_grad`, `naq_style_proto`, `random_episode_labels`, `elpa_content_only`, `elpa_full`.

## Required M1 Systems

`raw_x`, `grace_lite`, `bgrl_lite`, `graphmae_lite`, `pseudo_ce_bank`, `ridge_no_grad`, `naq_style_proto`, `random_episode_labels`, `elpa_content_only`, `elpa_ppr_only`, `elpa_full`.

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 基于 ELPA-GSSL Gate 0 EXPERIMENT_PLAN，实现并运行 M0/M1 pilot
```
