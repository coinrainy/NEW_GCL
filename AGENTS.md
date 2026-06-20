## Project Research Objective

默认研究目标是：**方法改进 + 实验结果更好 + 可发新的正向方法论文**。

硬约束：

- 不以诊断论文、负结果论文、failure analysis 论文作为默认目标。
- 如果一条方法路线的结果只能支持 diagnostic / negative / narrow mechanism claim，而不能支持稳定超过强 baseline 的方法提升，应停止该路线或 pivot 到新 idea。
- 不应继续为失败路线设计大规模补充实验、10 splits 主表、强基线矩阵或解释性诊断，除非用户明确要求写诊断/负结果论文。
- 对 ACR-GCL 当前路线的项目级结论：Gate 0 后不再按方法提升论文推进；不要执行 G1 诊断/负结果补充计划，下一步应回到新的方法型 idea discovery。

## Reviewer Backend Policy

默认 reviewer 使用 **Codex 子智能体**，而不是 Claude MCP。

硬约束：

- 后续 `research-review`、`result-to-claim`、`experiment-audit`、代码审查和 go/no-go 评审，默认都应使用 Codex sub-agent / secondary Codex agent。
- 不要默认调用 Claude MCP；只有用户明确要求“使用 Claude MCP / Claude / claude-opus”等模型时才使用。
- reviewer trace 中必须记录真实来源，例如 `multi_agent_v1.spawn_agent`、agent id、reasoning effort；不要把 Codex 子智能体误标为 Claude MCP。
- 历史日志中已经发生的 Claude MCP 审查记录保留为历史事实，不需要改写。

<!-- ARIS-CODEX:BEGIN -->
## ARIS Codex Skill Scope
ARIS Codex packages installed in this project: skills-codex
Managed entries: 80
Manifest: `.aris/installed-skills-codex.txt`
ARIS repo root: `/root/aris_repo`
Project skill path: `.agents/skills/<skill-name>`
For ARIS Codex workflows, prefer the project-local skills under `.agents/skills/`.
When a skill needs ARIS helper scripts, resolve the repo root from the manifest or set it explicitly:
`ARIS_REPO=$(awk -F'\t' '$1=="repo_root"{print $2; exit}' "/root/autodl-tmp/NEW_GCL/.aris/installed-skills-codex.txt")`
Do not edit or delete symlinked skills in place; update upstream or rerun:
`bash /root/aris_repo/tools/install_aris_codex.sh "/root/autodl-tmp/NEW_GCL" --reconcile`
For copied Codex installs, use:
`bash /root/aris_repo/tools/smart_update_codex.sh --project "/root/autodl-tmp/NEW_GCL"`
<!-- ARIS-CODEX:END -->
