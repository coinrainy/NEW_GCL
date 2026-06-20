# ACR-GCL Gate 0 解耦 smoke 代码审查

**最新版本**：`EXPERIMENT_CODE_REVIEW_20260620_184447.md`  
**日期**：2026-06-20  
**审查对象**：
- `experiments/acr_gcl/acr_gcl_pilot.py`
- `experiments/acr_gcl/run_gate0_decouple_smoke.py`

## 本地检查

- `python -m py_compile experiments/acr_gcl/acr_gcl_pilot.py experiments/acr_gcl/run_gate0_decouple_smoke.py`：通过。
- smoke：`run_gate0_decouple_smoke.py --epochs 5 --diagnostic_every 5` 完成 4/4。
- smoke 断言确认：
  - `both`：semantic graph 开启，semantic loss 开启，`E_far` 关闭。
  - `loss_only`：semantic graph 关闭，semantic loss 开启，`E_far` 关闭。
  - `graph_only`：semantic graph 开启，semantic loss 关闭，`E_far` 关闭。
  - `off`：semantic graph 关闭，semantic loss 关闭，`E_far` 关闭。
- 正式：`run_gate0_decouple_smoke.py --epochs 60 --diagnostic_every 10` 完成 4/4。

## 代码路径检查

- `semantic_usage_mode` 只允许 `{both, loss_only, graph_only, off}`，默认 `both`，因此旧训练命令保持原行为。
- `semantic_graph_enabled` 只控制第二个增强视图是否使用 semantic graph；关闭后回退到原始图。
- `semantic_loss_enabled` 只控制 semantic positive loss；关闭后 `final_loss_sem=0`。
- `far_loss_enabled` 依赖 semantic loss 开启、`far_mode != off` 且 `lambda_far > 0`。本批次 runner 显式设置 `far_mode=off`、`lambda_far=0.0`，用于隔离 semantic loss 与 message passing。
- runner 只枚举 G0-R016 到 G0-R019 四种 Actor split0 配置，没有进入 G0-R020 以后，也没有进入 M2/M3 主实验。
- 输出文件包含 `summary.csv`、`history.csv`、`G0-R016_to_G0-R019_analysis.json` 和 `bridge_summary.json`，足够复核 accuracy、final kNN purity、cosine gap、semantic endpoint cosine gap 与 loss。

## Claude MCP 审查状态

- 目标模型：`claude-opus-4-8`
- 第一次 job `be12a6ae98544592be9093dbc8f12eeb`：后台 worker 在写入最终结果前退出。
- 第二次 job `327069210c6a48db933277c15c5c1ea9`：返回结果但无法访问本地文件，因此没有完成有效代码审查。
- 第三次 job `d02c16d0b1c04e7a8c4cd3779054af1a`：失败于额度预扣，错误为 403，当前余额不足以调用该模型。
- 因此本批次审查状态为：**local-only after Claude MCP failure**。

## 本地结论

未发现 BLOCKING 问题。当前实现满足用户限定：只实现并运行 G0-R016 到 G0-R019；只做 targeted smoke；不运行 G0-R020 以后；不进入 M2/M3。

需要注意的是，本地审查不能替代完整外部审查。若 Claude MCP 额度恢复，建议用完整证据包再复审一次。

## 下一步命令

```text
[$result-to-claim](/root/aris_repo/skills/skills-codex/result-to-claim/SKILL.md) 基于 ACR-GCL 当前 Gate 0 的 G0-R004 到 G0-R019 全部结果，重新判断方法论文 claim 是否仍被支持：重点评估低 self-confirmation、边纯度提升、表示几何、semantic loss/message passing 解耦四条证据链，判断是否继续推进 ACR-GCL、收窄为诊断/负结果论文，还是停止该方法路线。
```
