# ACR-GCL Gate 0 Smoke 代码审查

**日期**：2026-06-20  
**审查工具**：Claude MCP `claude-opus-4-8`  
**jobId**：`9743f68eccc84926a75f0d662880dda0`  
**threadId**：`b412edd0-95d2-4c5e-9b13-8e43c13e5dac`  
**范围**：`experiments/acr_gcl/acr_gcl_pilot.py`、`experiments/acr_gcl/run_gate0_smoke.py`，对应 G0-R001 到 G0-R003。

## 结论

可以部署 smoke runs。

## BLOCKING

无。

## 关键通过项

- 标签没有进入训练、边选择或 loss；标签只用于诊断输出。
- semantic / far / original edge purity 的计算对象正确。
- soft-score bin purity 使用 candidate edges 和 soft score，符合 Gate 0 计划。
- embedding kNN purity、same/different-label cosine gap、semantic endpoint cosine gap 的计算对象正确。
- `run_gate0_smoke.py` 只 hardcode G0-R001、G0-R002_actor、G0-R002_chameleon、G0-R003，不会误跑 M2/M3。
- JSON 输出完整可解析，旧字段保留。

## NON-BLOCKING 与处理

- CSV 中嵌套字段会被 stringify。已处理：`summary.csv` 只保留标量字段，完整嵌套诊断保留在单 run JSON。
- 诊断函数里重复 `normalize(z)`。已处理：改为先计算 `zn = normalize(z)` 再索引。
- Actor split mask 与 PyG Actor 节点顺序属于历史实现前提。本次 smoke 正常完成，未发现 split 运行异常。

