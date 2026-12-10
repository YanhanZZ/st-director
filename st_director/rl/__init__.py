"""RL 资产：奖励函数、多步环境、hindsight skill 数据、导出。

算法参考 SEED（Self-Evolving On-Policy Distillation）：同一个 checkpoint 既当策略
（ rollout 采轨迹）又当 analyzer（从完整轨迹提炼 hindsight skill），把 skill 引起的
动作概率偏移做成 token 级 OPD 监督，和 GRPO 一起优化。

本包**不做梯度更新**（那需要 GPU + verl），只提供训练前必须有的三样东西：

1. `reward` —— 奖励函数。全部复用现有评估指标，不新造指标。
2. `env` —— 多步环境。一段会话 = 一条轨迹，护栏 = 环境动力学。
3. `skills` / `export` —— hindsight skill 的分析输入、校验和数据集导出。

设计文档见 `docs/rl.md`。
"""
