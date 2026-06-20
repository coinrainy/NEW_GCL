# ACR-GCL Gate 0 表示几何诊断代码审查

**最新版本**：`EXPERIMENT_CODE_REVIEW_20260620_182740.md`  
**日期**：2026-06-20  
**审查对象**：
- `experiments/acr_gcl/acr_gcl_pilot.py`
- `experiments/acr_gcl/run_gate0_geometry.py`

## 本地检查

- `python -m py_compile experiments/acr_gcl/acr_gcl_pilot.py experiments/acr_gcl/run_gate0_geometry.py`：通过。
- smoke：`run_gate0_geometry.py --splits 0 --epochs 5 --diagnostic_every 5` 完成 10/10。
- smoke 输出确认：`history.csv` 包含 epoch 0 和 5；`summary.csv` 包含 final kNN purity、cosine gap、semantic endpoint cosine gap、self-confirmation、semantic purity 和 test accuracy。
- 正式：`run_gate0_geometry.py --splits 0,1,2 --epochs 60 --diagnostic_every 10` 完成 30/30。

## Claude MCP 审查

- 模型：`claude-opus-4-8`
- job：`18fd44c8c82c48f5bd939d7a585d3ea0`
- thread：`e0772034-9aa9-4a1f-9810-dc16706a2d5d`
- 结论：**无 BLOCKING**。

复审确认：

- `run_gate0_geometry.py` 只覆盖 G0-R010 到 G0-R015，没有 G0-R016+、没有 `semantic_usage_mode`、没有解耦实验。
- epoch 0 diagnostic 只在 `torch.no_grad()` 下写入 `diagnostic_history`，不影响边构造、loss、optimizer 或配置选择。
- 指标覆盖用户要求：final kNN purity、same/different cosine gap、semantic endpoint cosine gap、self-confirmation vs purity。
- runner 覆盖 Actor/Chameleon splits 0-2 与五个配置：`single_x`、`single_g`、`emb_knn`、`soft_topk_far005`、`soft_gate_far005`。

## 非阻塞建议处理

- 已在分析 JSON 中标注 Squirrel 正例参照本批次按用户范围暂缓。
- 已输出分数据集相关性，避免全局相关被数据集主效应误导。
- 已说明 `final_semantic_endpoint_diff_edge_cosine_mean` 越高通常是负向信号。
- 已说明 `emb_knn` 的 epoch0 endpoint 诊断使用 `x_repr` 初始边，最终指标仍使用刷新后的 embedding 边。

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 继续 Gate 0，只实现并运行 G0-R016 到 G0-R019：先在 Actor split0 做 semantic loss 与 message passing 解耦 smoke，实现 semantic_usage_mode={both,loss_only,graph_only,off}，比较 Current both、Loss-only、Graph-only、Original-only 的 accuracy、final kNN purity、same/different cosine gap、semantic endpoint cosine gap 和 loss；不要运行 G0-R020 以后，不进入 M2/M3 主实验。
```
