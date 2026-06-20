# Experiment Tracker：ACR-GCL

**日期**：2026-06-18

| 编号 | 实验 | 数据集 | 状态 | 通过标准 |
|---|---|---|---|---|
| A0 | 裸双教师实现 | Cora、Actor | 待做 | 能训练、能线性评估 |
| A1 | 单教师 vs 双教师 | Actor、Chameleon、Squirrel | 待做 | 双教师平均更高 |
| A2 | 近邻图替换实验 | Actor、Chameleon、Cora 删边 | 待做 | ACR-GCL 优于当前嵌入近邻图 |
| A3 | 时间稳定门控 | 噪声边 Cora、Chameleon | 待做 | 加入后更稳 |
| A4 | 遮蔽一致检查 | 稀疏 Cora、Actor | 待做 | 遮蔽后性能下降更小 |
| A5 | 自确认率曲线 | Actor、Squirrel | 待做 | 低于 AFGRL / SUBLIME |
| A6 | 完整异配实验 | Texas、Cornell、Wisconsin、Squirrel、Chameleon、Actor | 待做 | 平均提升约 1.5% 以上 |
