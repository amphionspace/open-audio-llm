代码快照：任务 32 第七轮（阿语交付轮）。`git archive 945831e src`（分支 `feat/ts-clean-teacher-kl`）。
= code-v5（e3dd43b）+ c961afe（数据源选项 `hotword_negative: true`：把空目标的普通识别记录按热词任务渲染，热词表里只有干扰词，答案仍是 `language None`）。e3dd43b 到 945831e 之间 src/ 只有这一处改动。
audio-data-contract-src：从 code-v5 复制。

为什么新开一份：第七轮要用 `hotword_negative`（docs/guides/empty-audio.md“对数据的要求”：空目标也要有带热词提示的样本），code-v5 没有。
