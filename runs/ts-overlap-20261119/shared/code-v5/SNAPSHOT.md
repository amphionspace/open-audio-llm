代码快照：任务 32（阶段 2，训 LLM + 阿语）。`git archive e3dd43b src`（分支 `feat/ts-clean-teacher-kl`；e3dd43b 之后到 488777b 没有 src/ 改动）。
= main b83c764（#166 葡语标签）+ 318c9bb（干净原句 KL）+ 023232e（音频塔表示损失、冻结 LLM）+ e3dd43b（`native_language` 把 `ar` 映射为 `Arabic`）。后两项权重为 0 时不起作用。
audio-data-contract-src：从 code-v4 复制（audio-data-contract 4aaa3df，任务 31 预检用的版本）。

为什么新开一份：已有快照没有一份同时具备阶段 2 要用的三样——按来源的 `replay_kl`（#156）、`include_records`（#151，纠偏 5 个列表要用）、阿语标签。
- ts-robust code-v39（榜单线）：有 `replay_kl` 和阿语标签，没有 `include_records`；
- 本实验 code-v1–v4：没有阿语标签（code-v4 = main 15eacbf，比 b83c764 多的只有 GRPO 相关的 #170–#172）。
