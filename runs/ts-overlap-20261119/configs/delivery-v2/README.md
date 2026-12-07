# 交付组 v2（12-07 起）

用户 12-07：交付评测"每一次更新都要能反映新问题，且覆盖全面"。v1 是交付 27 组（d27，照 11.17 交付时的配置冻结），阿语、葡语、会议误报、空白层、语种标签、书写规范分散在 5 套脚本里判。v2 把它们放进一个作业、一次跑完。

| 部分 | 套数 | 来源模板（本目录的软链接） | 判什么 |
|---|---:|---|---|
| d27 | 27 | `d27/` | 中英西普通识别 / 热词 / TS / 背景人声 / chime4 / 客户 / 警务 / ctx-v1 / first-other / scene，对正式版本（g3_compare.py） |
| 任务 31 门槛 | 11 | `eval-v18avg3-ckpt400-asrfull`、`eval-sumfull-es116-core`、`eval-cand-soup`、`eval-v18a-es116inc`、`meeting/` | 空白层（asrfull）、会议误报 / 漏识（AISHELL-4 / AliMeeting / RAMC）、v12、英文 / 客户 TS、西语，对 11.17；core / scene / es 的 6 套与 d27 内容相同，保留是为了沿用原判定脚本 |
| 阿语 | 7 + 1 | `ar/`、`eval-k0grpo-avg3/context-correction-v2` | 普通识别、热词、TS v1/v2、跨语、TS 热词、背景人声，对正式版本（t34_ar_retention.py）；纠偏 v2 |
| 葡语 | 6 | `pt/` | 对 11.17（t34_pt_report.py） |
| 换注册换人 | 1 | `pair/` | ts-asr-first-other-pair（12-07 新增）：跟错人、整窗全对、输出塌缩（pair_report.py） |
| ts-asr-benchmark v16（`asr/ts-asr-benchmark@v16-20261207`，337 划分 142,554 条） | 1 | `v16/` | v15 全部 + 换注册换人、TTS 克隆注册、注册相似度分档、事件声和语气词缺席、跨语种注册；单通道约 55 分钟（按 v12 的速度估） |

- 作业 [job_delivery_v2.sh](../../scripts/job_delivery_v2.sh)，提交 [job_dv2_submit.sh](../../scripts/job_dv2_submit.sh)；1 个节点约 90 分钟。各部分沿用旧 TAG 后缀，原判定脚本不改。
- 每次发现新问题：先补测试（进 benchmark 或这里），再用 11.17 和当前正式版本在同一栈上补基线。新语种进配方时加入。
- 待加：俄、日、韩、印尼、泰（数据已登记，进配方时加）。
