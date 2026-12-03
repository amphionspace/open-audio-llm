# 任务 34：阶段 3，加葡萄牙语（训练 LLM）

## 目标

在阿语交付候选上加葡萄牙语，要求普通识别、热词、目标说话人识别（TS-ASR）都支持，中、英、西、阿的已有能力不回退。

- 阿语交付候选：任务 32 第六轮 S2-noctx。
- 用户 12-03 的要求："新语种都要支持热词和ts-asr"。

这是多语种计划的第一步（Flow AF-302 / AF-304）。俄、日、韩、印尼要等数据侧 12-09（北京时间）交齐 TS 数据，之后合成一轮训练；泰语随后。

## 输入

- **起点、导出底座、回放老师**：都是 `/workspace/data/ts-overlap-20261119/task32-stage2/checkpoints-noctx-r6/checkpoint-18947`。
  - 这是完整模型目录，`mtp` 链到阶段 1 的 `mtp/`。
  - 用户 12-03 把 AliMeeting 门槛改成"不差于 11.17"后，它全部过线，是阿语交付候选（任务 32 README 12-03 条）。
- **葡语训练数据**：来自 d9，adc #345 / #346 / #348，说明见 `data/amphiondata/pt-train-20261129/README.md`。
  - 普通识别 10 个来源：`pt-train-v2-20261129` 里的 emilia2、coraa、coraa_mupe、coraa_nurc_sp、mtedx、yodas_granary_es_pt、cetuc、fleurs_pt，加上 `pt-train-v1-20261117` 的 common_voice_pt、mls_pt。按 11-29 定的配方，CE 里的 CV pt 用 v1，不动。
  - TS 数据：`ts_scene_pool@pt-{near,alt-twins,hard,handover,solo}-v2-20261129-punchw-20261129`、`pt-1spk-v2-20261129`，`ts_interference_pool@pt-v2-20261129`，`ts_nonspeech_pool@pt-babble-v2-20261129`，`asr_babble_speech_pool@pt-v2-20261129`。
  - 排除名单都用各版本自己的 `train_exclude_records`，12-03 核对过和 d9 的名单完全一致：
    - coraa 去掉与 mTEDx 重复的 60 场 TEDx，1,827 条；
    - mtedx 去掉英文语音配葡语字幕的 335 条，以及只有事件标注的 718 条；
    - emilia2 去掉 2 条评测句。
- **葡语评测**：d9 的 7 个评测集 `@…20261117`，模板在 `configs/pt-templates/pt/`，取自 `data/amphiondata/pt-benchmarks-20261117/eval-templates/`。
  - 普通识别 `pt-asr-test`（CV / FLEURS / MLS），背景人声 `asr-babble-bench-pt`，热词 `hotword-bench-pt`；
  - TS：`ts-asr-benchmark-pt` v2（含 v1 全部划分）、跨语注册 `ts-asr-crosslingual-pt`、TS 热词 `ts-asr-hotwords-pt`。
- **基线**：
  - 11.17：pt-asr-test 的 CV / FLEURS / MLS 词错率 71.8 / 68.0 / 65.7，98.7% 被标成西语（`run-20261118T055109Z-4ea7e4a3`）；
  - 原版 Qwen3-ASR-1.7B：7.7 / 4.1 / 7.7，97.7% 标成葡语（`run-20261118T055107Z-429b8d23`）。
  - 11.17 在 6 套葡语评测上的全量结果（门槛参照）：12-03 补跑，栈和打分同守门（`job_t34_gate_pt.sh`：`pack-mtp-cap`、amphion-eval ca7d87f 第 6 版打分、关闭预测复用）。
    - ACP 作业 pt-a4ebuuqm，日志 `task34-stage3-pt/gate-r1117/`。
    - 6 套全部全量完成，W&B 远端 finished：
      - pt-asr-test `run-20261203T083748Z-4755bb5b`，CV / FLEURS / MLS 71.8 / 67.9 / 65.8，与 11-18 旧打分一致；
      - asr-babble-bench-pt `run-20261203T084018Z-ace828a1`；
      - hotword-bench-pt `run-20261203T083818Z-831822b4`；
      - ts-asr-crosslingual-pt `run-20261203T084137Z-4cafb21b`；
      - ts-asr-benchmark-pt v2 `run-20261203T083918Z-e3219da6`；
      - ts-asr-hotwords-pt `run-20261203T084216Z-9b1d4a98`。
    - 之前只有普通识别有 11.17 的结果，热词、TS 门槛缺参照。

## 方法

训练器和超参数同任务 32 第六轮：`scripts/ctx_kl_train.py`、`kl_teacher_text_rules`、`dialog_ce`、音频塔冻结、lr 3.55e-6、16 条 CE 一步。只换起点和两条数据流。

配置由 [make_t34_pt_configs.py](../../scripts/make_t34_pt_configs.py) 生成：`configs/train-t34-stage3-pt.yaml`、`t34-ce-data-pt.yaml`、`t34-replay-data-pt.yaml`。

### CE 流

在第六轮 S2-noctx 的 CE 流上改：

1. **阿语块换成葡语块**：阿语块共 234,976 条，按角色逐项换成同样大小的葡语，共 234,981 条（向上取整到整步）。
   - 普通识别 63,942 条，按 11.17 的来源档位分：大来源各 1 档，CV / MLS / CETUC 各 0.25 档，FLEURS 0.125 档。
     - mTEDx 限长 120 秒，同第六轮的 wenetspeech / RAMC。它有 49 段超过 60 秒，最长 281 秒，超过了 CE 批上限 240 秒，第一次预检因此失败；限长后去掉 14 段。其余来源都不超过 40 秒。
   - 热词 76,729 条，取 emilia2 以外 9 个来源里带 `custom.hotwords` 的干净行。emilia2 是机器转写，不进热词，规则同阿语。
   - TS 五类场景池加三种单人混合，online_mix 和权重照抄阿语行，干扰池换成葡语。
   - 空目标背景人声 4,796 条，背景人声语音 4,796 条。
   - 葡语识别和英文普通识别之比是 145,471 / 12,864 = 11.3。第六轮阿语和英文之比是 10.9；第五轮升到 21.9 时，英文短句开始被判成阿语。
2. **阿语 CE 保留 7,131 条**：照第六轮 CE 里的西语行，换成阿语来源：CV ar 2,194、MGB-2 2,194、MASC 1,097、阿语空目标背景人声 823、阿语背景人声语音 823。西语在第四到六轮就是靠这样一份小 CE 加上回放，守住了全部门槛。
3. 其余的中、英、西普通识别，会议，无人声各行，原样不动。

合计 310,288 条 = 16 × 19,393 步，一轮正好一个 epoch。按第六轮每步 2.05 秒算，1 个节点约 11 小时。

### 回放流

第五 / 六轮的回放流，再加上阿语。阿语按回放流里西语各块的结构镜像，总权重和西语相同，25.748，占回放流的 12.0%：

- 普通识别和热词只用人工转写的 CV ar / MGB-2 / MASC，比例 8 : 6 : 6，即 d9 保留采样计划的第 4 节；
- TS 场景池和单人混合；
- 空目标背景人声、背景人声语音；
- 加上阿语干扰池。

老师是起点模型本身，它的阿语已经达标，所以回放 KL 的作用就是把阿语保持在起点的水平。

### 为什么这样配

第二到六轮验证过的做法是：新语种走 CE，已有语种走"回放 KL + 小份 CE"。这一轮阿语从被训练的一方变成被保留的一方，所以给它西语的待遇。英文和葡语之比沿用第六轮的比例，因为第五轮的英文判阿语就是这个比例失衡造成的。

## 完成条件（预先写定，12-03）

- **执行完成**：训练 19,393 步、导出、下面的评测全部跑完，W&B 远端核验。
- **达标**：判最后一个 checkpoint，以下全部满足。打分同任务 32 第六轮：amphion-eval ca7d87f（第 6 版打分）、部署栈 `pack-mtp-cap`、关闭预测复用。

  | 项 | 门槛 | 参照 |
  |---|---|---|
  | 任务 31 全部门槛 | 同任务 32 第六轮，基线 11.17。AliMeeting 会议误报按用户 12-03 的决定，"不差于 11.17"（≤ 7.13） | 起点：中 / 英 / 西 4.24 / 8.08 / 5.33，v12 10.38 / 227 / 227，会议误报 2.05 / 4.59 / 7.40 |
  | 中英书写规范（`report-r6/zh_norms.py`） | 中英混说输出里有空格的 ≤ 2%；该写数字写成汉字的 ≤ 2% | 起点 0.6% / 1.56% |
  | 语种标签 | 中 / 英 / 西 ≥ 98.97 / 98.47 / 98.83（不变）；pt-asr-test 判成 Portuguese 的 ≥ 93% | 11.17 葡语 0.2%，原版 97.7% |
  | 阿语保留 | ar-asr-test 标签 ≥ 93%；CV+FLEURS+MGB-2 词错率、hotword-bench-ar、ts-asr-benchmark-ar v1 / v2、跨语、TS 热词、babble，对起点都没有"显著且 > 0.5 个点"的变差（配对 bootstrap） | 起点：阿语 19.11，标签 99.6% |
  | 已有能力不回退 | 交付 27 组对起点没有"显著且 > 0.5 个点"的变差（`g3_compare.py`，对起点的 `noctxr6-s18947-d27`；门槛移动规则同 G3） | |
  | 葡语普通识别 | 不设门槛，报告对原版的差距和配对区间，原则同阿语"尽量靠拢基座" | 原版 7.7 / 4.1 / 7.7 |
  | 葡语热词、TS | hotword-bench-pt、ts-asr-benchmark-pt v2、跨语、TS 热词的字错率都低于 11.17。另外报告误报、漏识，以及和西语 TS 的对照 | 原版没有 TS，只跑普通识别三套 |

- **中途检查**（checkpoint-4848，0.25 处）：只用来决定停不停训。
  - 停训线同第六轮：v12 误报 > 413、英文 TS 误报 > 788、中文普通识别 > 4.70、中 / 英语种标签低于门槛、阿语标签 < 50%。
  - 新加两条：葡语标签 < 50%（说明没在学）；西语标签 < 98.83。11.17 把 98.7% 的葡语标成西语，两种语言最近，反方向也可能出事。
  - 书写规范只记录，不作停训依据。

## 风险

- **葡语和西语互相串**：已加西语标签门槛和中途停训线。
- **阿语从训练主体变成保留**：只剩 7,131 条 CE 加 12% 的回放，可能回退。已加阿语保留门槛。
- **新语种 CE 占 75.7%**：第一个 token 上"说哪种语言"的先验又要被推一次（第五轮出过英文判阿语）。已把英文比例保持在第六轮。
- **AliMeeting 会议误报在检查点之间摆动**（3.6–6.3）：门槛已按用户决定改为不差于 11.17。

## 进展

- 12-03：配置生成。
  - 葡语 234,981 条（占 75.7%），阿语 CE 保留 7,131 条，其余 68,176 条，共 19,393 步。
  - 回放流加阿语 16 行，占 12.0%。
  - 守门加 `pt` 部分（[job_t34_gate_pt.sh](../../scripts/job_t34_gate_pt.sh)），`launch_t32_gate.sh` 增加日志目录参数，启动器 [launch_t34_pt.sh](../../scripts/launch_t34_pt.sh)。
  - 数据预检（`job_t32_preflight.sh t34pt`）两项通过（12-03 07:06Z / 07:15Z）。
- 12-03 冒烟（`configs/smoke-train-t34-pt.yaml`，开发机单卡，30 步）重跑了几次，都不是配置的问题：
  - 001：07:47Z 开发机容器重启，进程被杀。重启后 IP 从 10.119.18.89 变成 10.119.18.112，W&B 转发器、守门作业和训练配置都改了新 IP（d63cdde 和本任务的文件）。
  - 002：别的会话在 GPU 0–3 上起了 vLLM，显存不足。
  - 003：GPU 7 也被别的会话占了，在训练开始前手动停掉。
  - 004：GPU 4 也被别的会话的 vLLM 占了，显存不足。开发机 8 张卡这时全被数据线的 vLLM 服务占满。
  - 改在 ACP 上冒烟，**通过**：
    - 配置 [smoke-acp-train-t34-pt.yaml](../../configs/smoke-acp-train-t34-pt.yaml)，即正式配置只改步数（40）、保存点（只存最后一步）、checkpoint 目录、执行记录目录和 W&B 名字。
    - 作业 pt-bow1hazm，执行记录 `attempts-smoke-acp/001`，09:05–09:22Z。
    - 节点上两项数据预检通过；40 步跑完，每步 2.0–2.2 秒（第六轮 2.05），显存 52.6 GB。
    - 导出 checkpoint-40 正常：309 个训练张量，`mtp` 链到起点，文件大小同起点。
    - W&B 远端 finished。
    - 数据流分工核对过：CE 流有葡语 29 行、阿语保留 5 行；回放流有阿语 16 行、没有葡语。葡语来源的语种字段是 `pt`，训练器映射成 `Portuguese`。
- 12-03 09:30Z 正式启动（[launch_t34_pt.sh](../../scripts/launch_t34_pt.sh)）：
  - ACP 作业 pt-jhwwctiy，1 节点，执行记录 `attempts/001`；
  - W&B `AmphionASR-ts-overlap-t34-stage3-pt-from-t32noctxr6-ptce-arretain-en2x-kltextrules-19393steps-8gpux2acc-codev5-001`；
  - 启动器会在第 4,148 步排队 checkpoint-4848 的中途检查，在第 18,593 步排队最终守门。
  - W&B 远端核验：running，第 40 步起有训练指标。每步约 2.25 秒，比第六轮的 2.05 秒稍慢，全程约 12 小时。
  - 葡语 10 个普通识别来源和 TS 场景池的记录，语种字段抽查都是 `pt`。
- 中途检查的停训线用 [t34_early_check.py](../../scripts/t34_early_check.py) 一次算完：
  - 用法：`t34_early_check.py ts-overlap-t34-pt-ck4848 pt-ck4848`。
  - 在第六轮 checkpoint-4737 上复算，结果与当时的报告一致：中文 4.32，v12 误报 113，英文 TS 误报 485。
  - [lang_tag_report.py](../../scripts/lang_tag_report.py) 加了葡语和阿语。复算葡语标签：11.17 为 0.15%（11,352 句判成西语），原版为 97.71%，与 11-18 的结果一致。
