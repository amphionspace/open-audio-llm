代码快照：任务 32 第七轮（阿语交付轮）。`git archive 40fc3ed src`（分支 `feat/ts-clean-teacher-kl`）。
= code-v6（945831e）+ 40fc3ed（W&B 只是记录：记录进程启动失败或中途退出都不再让训练失败、被停或改退出码；状态里记"待补录"和补录命令，记录进程每 10 分钟重启一次，结束时总写 tracking-stop.json）。945831e 到 40fc3ed 之间 src/ 只有 cli.py 这一处改动。
audio-data-contract-src：从 code-v6 复制。

为什么新开一份：12-04 本机代理断线时，第七轮试跑死在 W&B 启动核验，用户要求 W&B 不得影响实验和推进。code-v6 只被那次失败的试跑（attempts-smoke-r7/001）用过，保留原样。
