# 32 阶段 2：训 LLM（阿拉伯语 + 上下文纠偏 + 对阶段 1 的 KL）

状态：**草案，没有启动**。训练器用纠偏线的 `ctx_kl_train.py`（11-29 协调方定），配置和两条数据流的预检已完成；起点和老师是占位名，等阶段 1 第 3 万步导出。

## 要回答的问题

从阶段 1（[任务 31](../31-stage1-encoder/README.md)）第 3 万步起训，能不能同时做到：

1. **阿拉伯语可用**：语种标签回到 `language Arabic`，转写接近原版 Qwen3-ASR-1.7B（CV 16.8 / FLEURS 9.8 / MGB-2 17.2）。[任务 30](../30-arabic-baseline/README.md) 已定位：标签坏在 LLM，这一轮必须训 LLM。
2. **纠偏收益成立**：上下文纠偏规格（oal-ctx-grpo 1299ff9，`runs/zh-ctx-mainline-pair-20261127/README.md`“并入阶段 2 的规格”）的 G1–G3。
3. **已有能力不回退**：中文、英文、西语、TS、会议、scene-asr、语种标签，沿用任务 31 的全部门槛。

## 输入

- **起点 = KL 老师**：阶段 1 `dialog` 第 3 万步导出，ae 缓存名 `ts-overlap-t31-dialog-s30000`（**占位**）。老师是同一目录的第二份冻结加载。
- **训练器**：[scripts/ctx_kl_train.py](../../scripts/ctx_kl_train.py)，复制自 oal-ctx-grpo `runs/zh-ctx-kl-anchor-20261126/scripts/ctx_kl_train.py`（44c80e0，sha256 333d4112…），只加了可选的 `parameters.steps`（见“方法”）。
- **代码**：[shared/code-v5](../../shared/code-v5/SNAPSHOT.md)（e3dd43b：阿语标签、`include_records`）。
- **配置**（[scripts/make_t32_configs.py](../../scripts/make_t32_configs.py) 生成数据配置）：
  - [configs/train-t32-stage2.yaml](../../configs/train-t32-stage2.yaml)：启动器配置，格式同纠偏线的 `configs/train-real-deckl.yaml`，2 个 ACP 节点 × 8 卡；
  - [configs/t32-ce-data.yaml](../../configs/t32-ce-data.yaml)：CE 流 = 阿语 + 纠偏 5 个列表；
  - [configs/t32-replay-data.yaml](../../configs/t32-replay-data.yaml)：回放流 = 11.17 的配比（阶段 1 回放的内容），只算 KL。

CE 流的来源（版本都已按 catalog 的 `superseded_by` 走到底）。“全程样本”是权重，CE 流的一个 epoch 就是整个训练，所以权重就是整个训练里抽到的次数：

| 来源 · split | 版本 | 小时 / 条数 | 全程样本 | 损失 | 排除名单（`train_exclude_records`） |
|---|---|---|---:|---|---|
| **阿语普通识别**（`task: asr`，`require_clean_pass: true`） | | | | | |
| common_voice_ar · train | `ar-train-v1-20261128` | 37.27 h / 32,353 | 1,431 | CE | 3 条 |
| fleurs_ar · train | `ar-train-v1-20261128` | 5.98 h / 2,088 | 716 | CE | 无 |
| mgb2 · train | `ar-train-v1-20261128` | 914.13 h / 352,186 | 5,723 | CE | 1 条 |
| yodas_ar · train | `ar-train-v1.1-20261128`（v1 已退役：377 条 wav 被截短） | 202.99 h / 195,696 | 5,723 | CE | 6 条 |
| masc · train | `ar-train-v1-20261128` | 795.49 h / 799,866 | 5,723 | CE | 19 条 |
| opendatalab_multilingual · train | `ar-train-v1-20261128` | 1,037.96 h / 345,656 | 5,723 | CE | 7 条 |
| emilia2 · train（伪标签，单独一份权重，不按时长加权） | `ar-train-v1-20261128` | 8,333.71 h / 10,366,492 | 5,723 | CE | 33 条 |
| **阿语热词识别**（`task: asr_hotwords`，只取带 `custom.hotwords` 的行，列表在 `configs/records/include-hotwords-*.txt`） | | | | | |
| common_voice_ar | 同上 | 5,615 行 | 2,110 | CE | 3 条 |
| fleurs_ar | 同上 | 918 行 | 1,055 | CE | 无 |
| mgb2 | 同上 | 195,343 行 | 8,438 | CE | 1 条 |
| yodas_ar | `ar-train-v1.1-20261128` | 36,571 行 | 8,438 | CE | 6 条 |
| masc | 同上 | 117,296 行 | 8,438 | CE | 19 条 |
| opendatalab_multilingual | 同上 | 92,192 行 | 8,438 | CE | 7 条 |
| **阿语 TS**（`online_mix` 原样取西语对应条目） | | | | | |
| ts_scene_pool · ar | `ar-near-20261129-punchw-20261129` | 58.36 h / 60,000 | 27,686 | CE | 3 条 |
| ts_scene_pool · ar | `ar-alt-twins-20261129-punchw-20261129` | 35.34 h / 40,000 | 7,691 | CE | 无 |
| ts_scene_pool · ar | `ar-hard-20261129-punchw-20261129` | 21.54 h / 25,000 | 2,153 | CE | 无 |
| ts_scene_pool · ar | `ar-handover-20261129-punchw-20261129` | 17.52 h / 20,000 | 3,076 | CE | 无 |
| ts_scene_pool · ar | `ar-solo-20261129-punchw-20261129` | 20.15 h / 30,000 | 7,998 | CE | 无 |
| ts_scene_pool · ar（单人在线混音 3 条：常规 / 只有场景内干扰 / 目标缺席） | `ar-1spk-v1-20261129` | 45.1 h / 48,867 | 23,491 / 5,537 / 3,876 | CE | 3 条 |
| ts_interference_pool · ar（`interference_sources`，language ar） | `ar-v1-20261129` | 46.9 h / 38,500 | 干扰人池 | — | 无 |
| ts_nonspeech_pool · all（空目标背景人声，`nonspeech` 选项同西语） | `ar-babble-20261129` | 19.4 h / 12,000 | 4,614 | CE | 无 |
| asr_babble_speech_pool · ar（CV ar 句子加背景人声，接法同中英） | `ar-v1-20261129` | 30.37 h / 12,000 | 4,614 | CE | 2 条 |
| **上下文纠偏**（5 个说明录音列表，`include_records`） | | | | | |
| wenetspeech_clean · train（`task: asr`、`require_clean_pass: true`、`max_duration: 120`；列表用 ctx 仓库按 v4 改写的那份） | `train-punc-v1-20261102-final-v4-20261127` | 923 条 | 2,769 | CE | 无 |
| emilia2_mix · train_2spk | `mix-20261013-utts-final-v4-20261127` | 326 条 | 978 | CE | 无 |
| emilia2_mix · train_3spk | 同上 | 316 条 | 948 | CE | 无 |
| emilia2_short · train_zh | `short-lance-20261023-final-v4-20261127` | 281 条 | 843 | CE | 无 |
| emilia2_dialog · train_2spk | `dialog-turn-taking-20261013-enroll-final-v4-20261127` | 229 条 | 687 | CE | 无 |

- 排除名单都直接引用版本自己的 `train_exclude_records`（绝对路径，生成时核对 sha256），和已有配置引用 `exclude_records` 的方式相同。普通识别版本的编号是 `<dataset>@<version>:train:<supervision id>`（PR #175 规则）；TS 池和背景人声池的编号是池里记录自己的编号（如 `ts_scene_pool:ar:full:0010883`）。两种都和加载器的记录编号一致。
- `babble_noise_train@ar-v1-20261129` 不直接进配置：它是两个背景人声池的来源。西语的 babble 在 11.17 里也只经由这两个池使用，没有进共用的 `noise_sources` / `nonspeech_sources`，因为那两个池对所有样本加噪。
- 纠偏 5 个列表和回放里同一来源的排除名单没有重叠（已核对）。
- 西语普通识别已经在 11.17 配比里，留在回放流。本轮不加葡语。

## 方法

### 为什么不用正式训练器

阶段 2 的设计是“中英、TS、西语回放只算对阶段 1 的 KL”。open-audio-llm 的正式训练器（code-v5 = e3dd43b，路径前缀 `src/open_audio_llm/`）做不到：

| 位置 | 内容 |
|---|---|
| `data/catalog_dataset.py:1367-1371` | `objective.sample_mean` 下只有 `task == "asr"` 的样本读 `replay_kl`：true → `catalog_task 0`，false → `5` |
| `data/catalog_dataset.py:1372-1379` | TS → `1` / `2`，说话人归属 → `3`，热词识别 → `4`，与 `replay_kl` 无关 |
| `integrations/ms_swift/retention.py:339` | 只有 `catalog_task == 0` 的行算 KL |
| `integrations/ms_swift/retention.py:346-348` | 老师前向去掉注册输入（“基座老师没有注册输入”），所以 TS 行也算不了 KL |
| `integrations/ms_swift/retention.py:90-107` | 算 KL 的行仍然算 CE：损失 = CE + 权重 × KL |

按正式训练器写的配置去训，预检的配额里已有来源有 66.8% 只算 CE，只有 18.85% 有 KL。这接近任务 04（同一配比的 CE，从 11.17 放开 LLM），而任务 04 全面退化了。对应的文件保留在“已弃用的正式训练器方案”里。

### 训练器：ctx_kl_train.py

- 每步每卡：CE 流一个 batch、回放流一个 batch。损失 = CE + `kl_weight` × KL(老师 ‖ 学生)。
  - 回放 KL 对回放 batch 的全部监督 token 取平均，不算 CE。TS、热词、普通识别行都算（`ctx_kl_train.py:186-202`、`:286-289`，本实验副本的行号）。
  - CE 是 CE 流那一条的模型自带损失（`:283`）。CE 和 KL 各自取平均再相加，长的纠偏样本不改变 KL 的分量，满足纠偏规格第 2 节的要求。
- 老师 = `init_model` 第二次经 `get_model_processor` 加载、冻结、BF16（`:108-118`），不是 deepcopy，所以 `sep_token` 和注册输入都能用。纠偏线 attempt 001 的 deepcopy 问题就出在这里，已修复。
- 可训练：除 `parameters.frozen_prefixes` 以外全部（`:136-147`），FP32 主权重，AdamW，手动平均梯度后裁剪。
- **本实验唯一的改动**（`:163`）：`parameters.steps` 存在时直接用作步数，否则仍是 `views` × 每卡一个 CE epoch 的批数。损失没动，与原文件的差异只有这一行、启动日志的一行和文档字符串。
- 每步组成（16 卡）：CE 流 batching `max_samples: 1`，所以 **16 条 CE 样本**；回放流沿用纠偏线 klreal 的 batching（320 秒 / 8 条，`CatalogBatchSampler` 取数据配置的 `max_samples`，`catalog_sampler.py:37-39`），所以 **每卡 1 个回放 batch，最多 8 条，16 卡最多 128 条**。交给本任务时说的“16 + 16”与代码不符；要做到每卡 1 条回放，需要把回放流的 `max_samples` 改成 1，那就和 klreal 不同了，这里没改。

### 证据：klreal

纠偏规格把 klreal（`runs/zh-ctx-kl-anchor-20261126` 臂 A，`configs/train-real.yaml`）列为和阶段 2 同形态的最近证据：

- 做法：从 11.17 起训，CE 只有 5 个说明录音列表，11.17 的任务回放只算对 11.17 的 KL，权重 1.0；冻结词嵌入和音频塔卷积前端；4 卡 1,557 步（每条 CE 记录约 3 次）。
- 收益：训练没见过的真实题 1,680 条 +3.40 [+2.08, +4.77]（对 11.17）。
- 代价：TS 判定项都在 0.5 个点以内（v12 误报 +0.25\*、跟错人误报 +0.37\*、英文 TS 漏识 +0.34\*）；超过 0.5 个点的显著变差：西语 TS v1 / v2 WER +1.40 / +1.39，跨语种误报 +0.68，跨语种（英文）漏识 +0.91，英文 TS WER +0.54，ts-hotwords-es / customer-hotwords / ts-hotwords CER +1.21 / +1.62 / +0.61。交付 27 组里 12 组有显著变差。
- 和阶段 2 的差别：
  - 老师是阶段 1（编码器变了，LLM 还是 11.17 的）；
  - CE 流以阿语为主；
  - 剂量大很多：klreal 共 6,228 条 CE 样本、1,557 步；阶段 2 是 164,640 条 CE 样本、10,290 步，CE 26 倍，步数 6.6 倍。
  - klreal 的代价是在小剂量下测的，大剂量下 KL 能不能同样拉住，没有证据。

### CE 流：阿语 + 纠偏

- 权重直接写成全程样本数，`replay.epoch_samples = window_samples` = 合计 = 16 × 步数 = 164,640。CE 流的一个 epoch 就是整个训练，窗口只有一个，每个来源的配额就是它的权重。
- **纠偏**：每条 3 次，共 3 × 2,075 = 6,225（3.78%），5 个来源之间按条数。
- **阿语**：剩下的 158,415（96.22%），按 11.17 配比里西语各块的比例分：普通识别 5.0、热词 6.0、TS 场景池 7.9、单人在线混音 5.3482、空目标背景人声 0.75、带背景人声的语音 0.75（合计 25.7482）。
  - 块内：普通识别按 11.17 自己的来源档次分（单位 u = gigaspeech / kespeech / vitw / aishell2 的 1.9091）：CV zh（29,560 条）0.25 u，FLEURS zh / en（3,246 / 2,602 条）0.125 u，大来源 1 u，伪标签的 emilia2_short en 1 u。阿语的 CV、FLEURS 对应前两档，其余 4 个大来源和 emilia2 各 1 u。emilia2 占阿语总时长的 74%，这样只占普通识别块的 1 / 5.375。
  - 热词块用同样的档次，只取带 `custom.hotwords` 的行（西语 hwconf 版本也正好是带热词的行：165,693 / 165,693）。emilia2 不进热词块：伪标签，且 194 万行的列表约 200 MB。阿语记录没有 `confusable_hotwords`，近音词那条路径不起作用。
  - 曝光：FLEURS 普通识别 0.34 遍、热词行 1.15 遍；CV 0.04 / 0.38 遍；其余都远不到 1 遍。
- 非训练部分（增强、噪声、RIR、干扰人池、热词选项、种子）取自回放流，加阿语干扰人池；batching 同纠偏线的 CE 流（240 秒，1 条）。

### 回放流：阶段 1 回放的 11.17 配比

- 用的是 `configs/train-data-encreplay-t31.yaml`（125 个来源，阶段 1 的主回放，也就是 klreal 回放的同一配比换到 v4），加上 `configs/train-data-asrreplay-t31.yaml` 里它唯一没有的来源 `talcs@clean-dual-qwen-moss-v1-20261009`（权重 1.9091，同那边）。
- 为什么不整份合并：普通识别回放的另外 30 个来源，版本和权重都已在主回放里。阶段 1 把它们当成每步多一个 batch 的第二条流；`ctx_kl_train` 只有一条回放流，再加一遍会把普通识别的份额翻倍，偏离 klreal 的回放配比。
- 为什么要 TALCS：它是阶段 1 用 KL 守着、主回放里没有的唯一来源。任务 28 / 29 的中文普通识别漂移主要在 TALCS（0.27 个点里占 0.155；任务 29 的中文 4.60 来自 TALCS 翻成英文后的循环）。阶段 2 训 LLM，语种判断和循环正是 LLM 的行为。
- 没进来的：阶段 1 的对话 KL 流（`ft_enc_replay.py` 里自己拼的长独白对话和真实对话清单）不是 catalog 配置，`ctx_kl_train` 读不了。scene-asr 丢轮次的修法在阶段 1 老师身上，但阶段 2 的回放里没有长独白对话，见“待定”。
- `replay_kl` 标记原样留着，`ctx_kl_train` 不读它；`objective.sample_mean` 留着，用来给每行打 `catalog_task`（按任务记 KL）。

### 步数

阿语全程样本 = es116 里西语的全程样本：

- es116：6,000 步 × 每步最多 8 卡 × 3 × 8 = 192 条 = 1,152,000 条；西语占 25.7482 / 187.2356 = 13.7518%，即 158,420 条。
- 加纠偏 3 × 2,075 = 6,225 条，共 164,645 条。
- 每步 16 条 CE：164,645 / 16 = 10,290.3，取 **10,290 步**（164,640 条，阿语 158,415）。
- 192 条是 es116 每步的上限，每个 micro-batch 同时受 320 秒限制，所以西语的实际样本数可能略少，阿语按上限算是偏多的一侧。

### 学习率（klreal 原样）和冻结范围（整个音频塔，71 11-29 定）

- `kl_weight 1.0`，`lr 3.55e-6`，cosine 到 `min_lr 1e-6`，`warmup_ratio 0.1`（1,029 步），`weight_decay 0`，`max_grad_norm 1.0`；`ce_text_only false`，`decision_kl_weight 0`，`decision_batch 0`。
- `frozen_prefixes`：词嵌入（与 lm_head 共享）和整个音频塔 `thinker.audio_tower`（含 `sep_token`、aligner）。与 klreal 不同（klreal 只冻音频塔的 4 个卷积前端），理由：
  - 编码器归阶段 1：重叠收益在编码器里，是用阶段 2 不回放的几路流（仿真场景 CE + 掩码辅助、会议流、对话 KL 流）训出来的；阶段 2 的回放 KL 只约束输出分布，放开音频塔会让这些收益随阿语 CE 漂走。
  - es116 也整个冻结音频塔：v95 / v96 发现音频塔更新单独把英文 TS 误报 954 推到 1,111。
  - 阿语不需要动编码器：任务 30 换模块，11.17 的编码器配原版 LLM 就有 93.2% 判成阿语。

### 与纠偏线代码的接口核对

`ctx_kl_train` 用到的 `CatalogSwiftDataset`、`read_data_config`、`CatalogBatchSampler`（`set_epoch` / `__len__`）、`get_model_processor`、`get_template` 的签名，以及 `amphion_asr_1.7b` 的模型和模板注册，在 code-v5 和纠偏线的 `shared/code`（15eacbf）里逐项相同（同一个 ms-swift 4.5.3，`inspect.signature` 对照）。`catalog_sampler.py` 和 audio-data-contract 逐字节相同。源码差异只有：

- `data/qwen3_asr.py`：多了 `ar` → `Arabic`（需要的那一项）；
- 干净原句老师的代码（`catalog_dataset.py`、`ts_online.py`、`register_qwen3_asr.py`）：只在数据配置有 `objective.clean_teacher_kl_weight` / `clean_teacher_feature_weight` 时生效。两份配置都没有，所以不会多出 `clean_input_features` 这类 batch 键；`ctx_kl_train` 的 `DROP` 不认识这些键，出现时会传进模型前向；
- `retention.py`、`train.py`、GRPO 奖励、vLLM 插件、`sync_wandb.py`：`ctx_kl_train` 不导入（`sync_wandb.py` 给 W&B 记录器多认一个 `ce_think`，不影响）。

## 完成条件（草案）

- **执行完成**：训练 10,290 步、导出、下面的评测全部跑完，W&B 远端核验。
- **达标**（以下全部满足）。打分用 amphion-eval ca7d87f（第 6 版），部署栈 pack-mtp-cap，关闭预测复用。

  | 项 | 门槛（草案） | 参照 |
  |---|---|---|
  | 阿语语种标签：ar-asr-test 普通识别判成 Arabic 的比例 | ≥ 93% | 任务 30 换模块：只要 LLM 是原版，不管编码器是哪个，九成以上判成阿语；11.17 编码器 + 原版 LLM 21,546 / 23,109 = 93.2%，全原版 96.6%，11.17 0.6% |
  | 阿语词错率 CV / FLEURS / MGB-2 | ~~各自 ≤ 原版 × 1.3：≤ 21.8 / 12.7 / 22.4~~ 不设门槛（12-01 用户："没有门槛，尽量靠拢基座能力"），报告对原版的差距和配对区间 | 原版 16.8 / 9.8 / 17.2；西语交付时与原版差 1.15–1.37 倍（es113 5.38 / 4.21 / 5.37 对 4.57 / 3.08 / 4.65） |
  | 任务 31 的全部门槛 | 原样沿用，基线仍是 11.17 | v12 三项和重叠 ≥ 0.9、英文 TS 误报、中文 / 英文普通识别、客户 TS、会议误报和漏识、scene-asr 丢轮、西语普通识别和西语 TS、中英西语种标签（≥ 98.97 / 98.47 / 98.83） |
  | ctx G1 收益 | ctx-v2 Emilia 训练没见过的 1,680 条，S2 − S2-noctx 配对 95% CI 下限 > 0 | klreal 对 11.17 +3.40 |
  | ctx G2 保持 | “原转写已对 · 明确说明” 662 条不显著变差 | |
  | ctx G3 回退 | 交付 27 组没有“显著且 > 0.5 个点”的变差；规格里的门槛移动规则、scene-ts / chime4 余量 2 个点照用 | klreal 12 组显著变差，列在“证据：klreal” |

  - 阿语词错率的 1.3 倍取自西语交付时与原版的相对差距（1.15–1.37 倍），71 11-29 写定。
- **中途检查**（第 0.25 处，约 2,573 步，预先写定）：跑 v12、英文 TS、中文普通识别、ar-asr-test。只用来决定停不停，不作达标判定（任务 29 第 1 万步的误报上升到第 2 万步就回落了）。
  - 停训：v12 误报或英文 TS 误报超过 11.17 的 1.2 倍（> 413 / > 788），或中文普通识别 > 4.70（11.17 × 1.08），或阿语标签 < 50%（没在学）。
  - 加一条（11-29 17:1x UTC，正式运行启动前）：中文（不含 TALCS）或英文普通识别标成本语种的比例低于语种标签门槛（98.97 / 98.47），也停训。数据取自本来就跑的中文普通识别（asrfull），用 [lang_tag_report.py](../../scripts/lang_tag_report.py) 算。
    - 起因：预演里回放 KL 涨得最快的是普通识别的判断项，也就是语言标签那个 token。第 51–120 步均值 0.17，TS 判断项只有 0.03–0.06，热词 0.02。阿语 CE 在推动中英西的标签分布偏移。
    - 0.1 左右大致相当于正确标签的概率从 0.999 降到 0.9：最高分还是对的，但这是任务 30 那种语种回退的早期信号。
  - 停下后先用回放 KL 按任务分的日志和输出定位，不调参重跑。
  - 启动前看到的信号（11-29 20:5x UTC，只记录，不改配方、不改检查点）：中途检查流程用冒烟的 checkpoint-100 走了一遍（[t32_early_check.sh](../../scripts/t32_early_check.sh)：缓存、起服务、v12 + 英文 TS + ar-asr-test 全部 rc=0）。这个模型是 11.17 单卡、批 1、100 步，约 96 条阿语 CE。
    - ar-asr-test 判成阿语：0.6% → 94.5%（21,841 / 23,109）。阿语标签很快就能拉回来。
    - v12 误报：344 → 411（新增 93、消失 26），已接近停训线 413。新增的 93 条全是 `language Chinese`，22 条落在纯噪声 / 静音上，属于“总要输出”的漂移。英文 TS 误报 657 → 655，没变。
    - 可能的机制：阿语标签和在场判断是同一个 token（None 还是某种语言）。阿语 CE 抬高“语言”这一类相对 None 的分数，回放 KL 在 token 平均里只给这个位置约 5% 的权重。
    - 参照：klreal 自己的“TS 保住”也没成立（v12 FA 2.46 → 2.72\*）。给判断项加 KL（纠偏线后续 2）更差（3.78\*）；后续 3 中途就停了。没有已验证的修法可换。
    - 冒烟是批 1、从 11.17 起训，正式运行是批 16、从阶段 1 起训，不能直接外推。仍按预先写定的中途检查判断停不停。若 S2 和 S2-noctx 都因误报停训，“训 LLM + 回放 KL”这条路要交给用户重新定。
  - G1、G2 要 S2-noctx：同配置去掉纠偏 5 个来源、同种子、同步数。CE 流去掉 6,225 条后，阿语按同样的块比例补满 164,640。节点不够时按规格退一步，G1、G2 对阶段 1 比。
  - S2-noctx 和 S2 同时跑（11-29 20Z 定，见“待定”9）。G1 不成立时，本轮阶段 2 的产出就是它。第 3 万步守门也在阶段 1 的 ctx-v2 上打分，作为退一步时的参照。
- **并列报告，不设门槛**：阿语 TS（ts-asr-benchmark-ar v1 / v2、跨语注册、热词、babble），对任务 30 的 11.17 基线；Casablanca 8 种方言；阿语输出里阿拉伯文的比例；回放 KL 按任务分（`replay-kl-by-task.jsonl`）。

## 待定

1. **起点 / 老师 / export_base 是占位**：`ts-overlap-t31-dialog-s30000` 还没导出。三处 `PLACEHOLDER-…` 要换成 `/workspace/data/ae-state/model-cache/aliases/ts-overlap-t31-dialog-s30000` 里记的条目。阶段 1 本身是否达标还没出结果。
2. **export_base 没有 `mtp/`**：`export()` 会把 `<export_base>/mtp` 链到每个 checkpoint，而 ae 缓存的条目（包括 11.17 的 `model-afea989…`）都没有 `mtp/`，会留下一个断开的链接。klreal 的 export_base 是 11.17 的交付包目录。评测不开 MTP 时没有影响；要出交付包，就得用一个带 `mtp/` 的阶段 1 目录（MTP 不训练，用 11.17 的即可）。
   - **不能直接用 klreal 的 11.17 交付包**：`export()` 只写训练过的张量，其余（整个音频塔，本任务冻结）取自 export_base 的 `model.safetensors`。export_base 是 11.17 的包，导出的 checkpoint 就带回 11.17 的音频塔，阶段 1 的成果被丢掉。
   - 定法（11-29）：阶段 1 第 3 万步导出成完整模型目录后，在目录里加 `mtp -> /workspace/data/packages/amphionasr-1.7b-v3-v18aes-mtp-candidate/model/mtp`（11.17 的 MTP，113 MB），init_model 和 export_base 都指向这个目录。启动前核对：这个目录的 `model.safetensors` 与 ae 缓存条目 `ts-overlap-t31-dialog-s30000` 的逐张量相同。
3. ~~音频塔是否整个冻结~~：已定，整个冻结（见“学习率和冻结范围”）。
4. **剂量远超 klreal**（上文）：KL 在 10,290 步、16 万条 CE 下是否仍把 TS 代价压在 0.5 个点内，没有证据。处理：`save_fractions: [0.25, 0.5, 1.0]`，第 0.25 处做预先写定的中途检查（见“完成条件”）。
5. **回放没有长独白对话**：阶段 1 的对话 KL 流进不来，scene-asr 丢轮次只靠老师和现有回放守。
6. ~~没有冒烟~~：11-29 单卡冒烟通过（[configs/smoke-train-t32-stage2.yaml](../../configs/smoke-train-t32-stage2.yaml)，执行记录 `attempts-smoke/001`，开发机 GPU 7，11.17 代替阶段 1 作起点、老师和 export_base，100 步，其余同正式配置）。
   - 显存：峰值分配 52.2 GiB（nvidia-smi 55.7 GB / 80 GB）。
   - 速度：第 11–100 步每 10 步平均 0.74–1.35 秒/步（单卡，不含跨节点梯度平均）。正式 10,290 步算力约 3 小时；每步还要在 16 卡间平均 1.41B 个 FP32 梯度，跨节点这部分没测，估 3–6 小时。
   - CE 流在线混音跟得上：训练的 100 秒里 GPU 平均利用率 60%，最长的 0% 只有 2 秒，集中在开头约 20 秒（读数据进程启动），之后没有持续空等。利用率不满是因为每卡每步只有 1 条 CE 样本，不是读数据慢。
   - 回放 KL：第 1 步 0.0002（老师 = 学生，只差 FP32 / BF16），第 100 步 0.0019。按任务分（第 4–100 步）普通识别、热词、TS 正 / 负样本、`asr_no_kl` 来源都有 KL，确认 KL 作用在每一种回放行上。在场判断项的 KL 涨得比整体快（普通识别 0.0125），中途检查要看。
   - 导出 11 秒；改了 290 个 LLM 张量。音频塔 398 个、embed / lm_head 2 个与 export_base 逐个相同；另有 19 个是归一化层权重，100 步的小更新在存成 BF16 时被舍掉，FP32 主权重里是在更新的。
   - W&B：`AmphionASR-ts-overlap-t32-stage2-ctxkl-smoke100-from1117-1gpu-codev5-001`，远端 finished，`global_step` 100，13 条指标事件（`wandb-verification.json`）。
   - 启动器 dry-run 通过（生成了 2 节点的 sco 命令，没有建执行记录）。
7. **ACP 提交**：`sco_home` 写的是 quarkfs 上的那份（配置检查不允许挂载点以外的路径）。11-29 15:4x UTC 测过，quarkfs 的 sco 正常（2.5 秒），不用 /dev/shm。
   - W&B 走开发机转发 17922。启动器提交的作业里没有等待放行的步骤：rank 0 一启动就开 W&B 记录，`tracking.startup_timeout` 内连不上，整个作业就失败。节点 IP 也事先不知道，第 2 万步守门落在了 10.119.16.44，不在任何已知名单里。
   - 做法：提交后立刻在开发机后台跑 [job_t32_admit.sh](../../scripts/job_t32_admit.sh) ATTEMPT。它轮询 `sco acp jobs get-workers` 的 POD_IP（在 pt-jzi0k9sj 上核过，等于节点的 `hostname -I`），作业的所有 pod 都有 IP 后重启转发，保留已放行的 IP。
   - 预演（11-29）：[configs/rehearsal-train-t32-stage2-1node.yaml](../../configs/rehearsal-train-t32-stage2-1node.yaml)，ACP 1 节点 8 卡 200 步。起点、老师和 export_base 用阶段 1 第 2 万步的完整目录 `/workspace/data/ts-overlap-20261119/task32-stage2/base-t31-dialog-s20000`：缓存条目的副本，`model.safetensors` 已用 cmp 核过与条目相同，另加 mtp 链接。startup_timeout 放宽到 600 秒。
   - 预演核对：启动器集群模式、放行脚本、8 卡梯度平均的每步秒数、带 mtp 的起点目录和导出。作业 `pt-ks3tcfow`，排队等第 2 万步守门让出节点。
   - 预演结果（16:46–17:03 UTC，节点 10.119.16.255，exit 0）：
     - 放行脚本 16:46:09 放行，W&B 起步核验通过。远端 finished，`global_step` 200。
     - 8 卡第 11–200 步平均 1.09 秒/步（0.91–1.28），单卡冒烟约 1.0 秒，节点内梯度平均几乎不加时间。跨节点仍没测。显存 53.1 GiB。
     - 导出 checkpoint-200：309 个张量；mtp 链接经起点目录指到 11.17 包的 `mtp/`。
     - **发现并修复**：`model.safetensors` 是 root 写的 0600 文件，开发机用户读不了。safetensors 的 `save_file` 就是用 0600 建文件，单卡冒烟时属主是本人才没暴露。`ctx_kl_train.py` 的导出在写完后改成 0644；这份预演导出不再用。
     - 回放 KL 第 200 步 0.005。按任务分见上面“中途检查”新加的那条。
8. **热词列表是本任务生成的**（`configs/records/include-hotwords-*.txt`，没有登记），条数与 catalog 的 `rows_with_hotwords` 逐个相等。`ts_scene_pool@ar-1spk-v1-20261129` 没有登记 Lance 记录索引，预检时在本实验的 metadata cache 里建了。
9. ~~S2-noctx 的配置还没写~~：11-29 20Z 写好，和 S2 同时跑。
   - 起因：原来没节点给它，只能等 S2 训完再跑，G1 / G2 要晚 3–6 小时。而 G1 不成立时，本轮的产出就是它。
   - 节点安排：用 d9 21:45Z 让出的第 5 个 ACP 节点。第 3 万步守门改在开发机 GPU 0–5 跑（[dev_t31_gate.sh](../../scripts/dev_t31_gate.sh)），不再占 ACP 节点。
   - 配置：[configs/train-t32-stage2-noctx.yaml](../../configs/train-t32-stage2-noctx.yaml)。
     - CE 流 [t32-ce-data-noctx.yaml](../../configs/t32-ce-data-noctx.yaml)：make_t32_configs.py 生成，同样 164,640 条，全是阿语。23 个来源与 t32-ce-data.yaml 的阿语部分逐项相同，只是条数按同一组未取整的块权重重新分配，每项是原来的 1.039 倍。其余各节相同。
     - 1 节点 8 卡、`grad_accum: 2`：每步 16 条 CE + 16 条回放，与 S2 的全局批相同。种子、步数、学习率相同。checkpoint 目录、执行记录（`attempts-noctx`）和 W&B 名各自独立。
   - `ctx_kl_train.py` 加了可选的 `parameters.grad_accum`，默认 1，S2 用的就是默认值。每个微批的损失除以累积数，日志按步计。
   - 回归冒烟 `attempts-smoke/002`：原冒烟配置，只把 GPU 7 换成 GPU 2。与 001 相比：
     - 第 1–3 步的 CE、KL、grad_norm 完全相同，说明梯度没变；
     - 之后随 GPU 非确定性小幅漂开，CE 相对差 ≤ 0.6%。
   - noctx 冒烟 `attempts-smoke-noctx/001`：单卡，`grad_accum` 2，30 步，11.17 作起点。
     - 读到 12,887,784 条 CE 记录；
     - 最后 10 步 1.60 秒/步，估正式 10,290 步约 6 小时；
     - 导出的 checkpoint-30 权限是 0644。
   - W&B：两个冒烟远端都是 finished，global_step 分别为 100 和 30。
   - G1 / G2 的 11.17 参照（[ctx_g12.py](../../scripts/ctx_g12.py)，打分第 6 版，pack-mtp-cap，关闭预测复用，`run-20261129T194025Z-bf4a8e92`）：G1（1,680 条）67.56，G2（662 条）88.22。第 4 版时 G1 是 67.20。

## 进展

- **11-29 21:44 UTC 两个臂都已启动**：交接脚本 [launch_t32_after_t31.sh](../../scripts/launch_t32_after_t31.sh) 在阶段 1 训完（21:37:48，两个节点都是 rc=0）后自动接上。
  - 起点目录 `base-t31-dialog-s30000`：ae 缓存条目 `model-1ed2031d9b8bbb0a89536a35`（`ts-overlap-t31-dialog-s30000`）的副本，加 mtp 链接，`model.safetensors` 已用 cmp 核过与条目相同。
  - S2：`attempts/001`，作业 `pt-8xkku6i5`，2 节点（10.119.17.0、10.119.17.233）。21:44:10 放行 W&B。
  - S2-noctx：`attempts-noctx/001`，作业 `pt-szk8mz46`，1 节点（10.119.18.29）。这个节点在 d9 20:38 让出后由空占作业 `pt-ku7fwmns` 占着，S2-noctx 排进队列后停掉（21:44:16）。21:45:15 放行 W&B。
  - 速度：S2 跨 2 节点第 10 步 1.24 秒/步，与单节点预演的 1.09 接近，跨节点梯度平均几乎不加时间。S2-noctx 第 10 步 2.29 秒/步（每步 2 个微批）。
  - 预计：S2 约 22:55 到第 2,572 步（0.25），约 01:45 训完；S2-noctx 约 23:35 到 0.25，约 04:15 训完。
  - W&B：两个 run 远端都是 running，有指标（S2 第 90 步，S2-noctx 第 60 步，21:59 核）。
    - [S2](https://wandb.ai/1016097967-amphion/open-audio-llm/runs/AmphionASR-ts-overlap-t32-stage2-ctxkl-from-t31s30k-ce-ar-ctx3x-replaykl1-t31-10290steps-16gpu-codev5-001)
    - [S2-noctx](https://wandb.ai/1016097967-amphion/open-audio-llm/runs/AmphionASR-ts-overlap-t32-stage2-noctx-from-t31s30k-ce-ar-replaykl1-t31-10290steps-8gpux2acc-codev5-001)
  - 中途检查由 [t32_early_check.sh](../../scripts/t32_early_check.sh) 自动跑，两个臂各一份，在开发机 GPU 上。它会等 checkpoint-2572 出现，也等开发机上的第 3 万步守门跑完。
- 11-29 23:47 UTC：阶段 1 守门 23:44 跑完后，两份中途检查同时在 GPU 2–5 上起了服务。S2 的 core 和 S2-noctx 的 asrfull 都在 GPU 2–3 上，端口都是 19920，可能给错模型打分。
  - 原因：每条 lane 的 flock 锁文件放在 `/workspace`（quarkfs，FUSE）上，那一刻两边都拿到了同一把锁。事后单独测，锁又是生效的，原因没查清。
  - 处理：S2-noctx 那份在服务就绪前停掉（23:50，没有产生评测 run）；锁改放本地 tmpfs `/dev/shm/t32-gpu-locks`；已缓存的模型重跑时不再放一遍。S2-noctx 的检查等 S2 的 core 和 ar 两条 lane 跑完再重跑（`early-t32noctx-ck2572/logs/rerun-launcher.log`）。
  - S2 的三条 lane 没受影响，在 GPU 0–5 上照常跑。开发机上 6 个服务一起从 quarkfs 加载，起服务就用了 10 分钟以上。
- **11-30 01:11 UTC S2 中途检查（checkpoint-2572）：误报和阿语标签都没碰停训线**。中文普通识别和中英语种标签那条 lane（asrfull）约 02:05 出结果。S2 约 01:27 训完，早于这条 lane，所以中文这条停训线已经来不及决定停不停，改由最终守门来判。
  - 记录 `/workspace/data/ae-runs/ts-overlap-t32-s2-ck2572/runs/`：v12 `run-20261130T000536Z-2524fc82`、英文 TS `005651Z-20480172`、ar-asr-test `000536Z-f237e491`，都没有复用预测，W&B 远端 finished。

  | | 11.17 | 阶段 1 第 3 万步（起点） | S2 第 2,572 步 | 停训线 |
  |---|---:|---:|---:|---|
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.50 / 198 / 244 | 10.59 / 136 / 299 | 误报 > 413 |
  | 英文 TS 字错率 / 误报 / 漏识 | 13.60 / 657 / 370 | 12.71 / 620 / 282 | 13.18 / 458 / 440 | 误报 > 788 |
  | ar-asr-test 判成阿语 | 0.6% | — | 99.7%（23,043 / 23,109） | < 50% |

  - 和冒烟（从 11.17 起训、批 1）看到的方向相反：在场判断往"不出字"那边挪了。英文 TS 误报 −162、漏识 +158，加起来基本持平；v12 误报 −62、漏识 +55。中途检查不看漏识；最终守门里 v12 漏识的门槛是 369。
  - 阿语词错率（第 0.25 处，只记录）：CV 26.6、FLEURS 17.8、MGB-2 24.0，最终门槛 21.8 / 12.7 / 22.4。Casablanca 8 种方言 52.6–90.5。
- 11-30 00:06 UTC：S2 的最终守门已排进 ACP（[launch_t32_gate.sh](../../scripts/launch_t32_gate.sh)），两个 1 节点作业等 S2 让出节点：`pt-aecs53hf` 跑任务 31 的全部门槛（[job_t31_gate.sh](../../scripts/job_t31_gate.sh)，日志 `task32-stage2/gate-s2-s10290-t31gates`），`pt-sbnpqhiv` 跑阿语各套件和 ctx-v2（[job_t32_gate_ar.sh](../../scripts/job_t32_gate_ar.sh)，`gate-s2-s10290-ar`）。checkpoint-10290 导出后放进 ae 缓存（`ts-overlap-t32-s2-s10290`），作业等缓存好了再开跑。
- 11-30 01:28 UTC：S2 训完（`attempts/001` execution completed，10,290 步，checkpoint-10290 共 309 个训练过的张量），01:30 放进 ae 缓存，两个守门作业同时分到节点开跑。两次放行依次进行，两个 IP 都在放行名单里。
- 11-30 01:35–01:40 UTC：其余守门都排进 ACP 队列，排队顺序就是取节点的顺序：
  - S2 的 G3：`pt-u2r2g31n`（[job_t32_d27.sh](../../scripts/job_t32_d27.sh)）。交付 27 组改在守门栈上跑：pack-mtp-cap，第 6 版打分，关闭复用。纠偏线那套用的是 code-v3 服务和 ae 0.14，所以不直接沿用。模板由 [make_d27_templates.py](../../scripts/make_d27_templates.py) 从 11.17 交付包验证的配置生成，配置之外只换模型、服务和输出目录。
  - S2-noctx：任务 31 门槛 `pt-foqe6bj7`、阿语和 ctx-v2 `pt-p1cxwntc`、G3 `pt-9z199yr2`。它的节点 d9 04:15 前不用，所以这三个作业也会用到它。
  - G3 的配对比较用 [g3_compare.py](../../scripts/g3_compare.py)，判法同纠偏线 `gate.py` 的 `delivery_gate()`：
    - ts-asr 组用固定版本 amphion-eval 的 `ae open-audio-llm compare`，按第 6 版从冻结的预测重打分；热词组按句子做 bootstrap。
    - 显著且差超过余量算回退，余量 0.5 个点，scene-ts 和 chime4 为 2 个点；TS 误报和漏识反向移动、两者之和不超过余量的算门槛移动。
    - 核对：在纠偏线已有的 k0grpo / kgrpo 交付结果上，判出的回退与它的 `gate.json` 逐项相同、数值一致。只少了 scene-ts（+1.06）一项，因为这里按规格把它的余量放宽到了 2 个点。
- **11-30 02:5x UTC：S2 中途检查触发英文语种停训线，S2 终版英文普通识别不可用**。
  - 中途检查的 asrfull（`run-20261130T000532Z-ccd551f5`）：英文标成英文 82.01%（8,142 条判成阿语），低于停训线 98.47%；中文普通识别 4.70（停训线 > 4.70），中文标签 99.83%。S2 01:28 已训完，停训来不及。
  - S2 终版守门（`/workspace/data/ae-runs/ts-overlap-t32-s2-s10290/runs/`，任务 31 门槛 `pt-aecs53hf` 02:52 跑完，阿语和 ctx-v2 `pt-sbnpqhiv` 01:45 跑完）：

  | | 11.17 | 阶段 1 第 3 万步 | S2 终版 | 门槛 |
  |---|---:|---:|---:|---|
  | 英文普通识别 | 8.07 | 8.11 | **28.15** | ≤ 8.23 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.47 / 99.83 | 99.97 / 99.49 / 99.81 | 99.78 / **85.17** / 99.69 | ≥ 98.97 / 98.47 / 98.83 |
  | 中文普通识别 | 4.34 | 4.50 | 4.59 | ≤ 4.43 |
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.50 / 198 / 244 | 10.57 / 185 / 264 | ≤ 12.84 / 371 / 369 |
  | 英文 TS 误报 | 657 | 620 | 606 | ≤ 670 |
  | 西语 TS 字错率 / 误报 | 27.30 / 207 | 25.22 / 176 | 25.76 / 145 | ≤ 27.85 / 211 |
  | ar-asr-test 判成阿语 | 0.6% | — | 99.7% | ≥ 93% |
  | 阿语词错率 CV / FLEURS / MGB-2 | — | — | 21.7 / **14.5** / 20.4 | ≤ 21.8 / 12.7 / 22.4 |

  - 判成阿语的英文几乎都在 GigaSpeech：34.2%（8,684 / 25,376，按全部英文条目算），LibriSpeech test_other 0.7%、test_clean 0.3%。输出是整句译成阿拉伯文，例如 "the three modes of management" → "الطرق الثلاثة للإدارة."。
  - 定位（只用已有日志和输出）：`ctx_kl_train` 对回放的每一条都算 KL，`replay_kl: false` 的来源（GigaSpeech train 在内）只是记成 `asr_no_kl` 这一类，也受 KL 约束。按任务分的判断项 KL（`artifacts/training/replay-kl-by-task.jsonl`）全程平稳：普通识别 0.024–0.068，无 KL 标记的普通识别 0.019–0.033。这是对整个回放的平均，英文口语只占一小份，它的漂移在平均里看不出来。下一步：算回放里英文口语的份额，按语种拆判断项 KL。
  - S2-noctx 中途检查（`/workspace/data/ae-runs/ts-overlap-t32-noctx-ck2572/runs/`）：v12 字错率 / 误报 / 漏识 10.34 / 233 / 222，英文 TS 误报 550、漏识 340，ar-asr-test 判成阿语 99.7%，误报和阿语两条停训线都没碰；asrfull 还在跑。和 S2 比，S2 往"不出字"挪得更多（v12 误报 136 / 漏识 299，英文 TS 458 / 440），这次偏移跟着纠偏数据走。
- **11-30 03:4x UTC 英文判成阿语：定位到训练数据**（只用已有模型和数据，没有训练）。
  - **根因：`yodas_ar@ar-train-v1.1-20261128` 将近一半是英文语音，标注是阿语翻译字幕**。[ar_train_lid_probe.py](../../scripts/ar_train_lid_probe.py) 从阶段 2 用的 7 个阿语来源各抽 300 条（2–30 秒，固定种子），整段送给原版 Qwen3-ASR-1.7B（`ar-lid-swap-origall-on1117`，自动判语种，任务 30 里 ar-asr-test 96.6% 判成阿语）：

  | 来源 | 判成阿语 | 判成英语 | 其中输出 ≥ 3 个英文词 | 其他 |
  |---|---:|---:|---:|---|
  | common_voice_ar / fleurs_ar / mgb2 / emilia2 | 100% | 0 | 0 | |
  | opendatalab_multilingual | 99.7% | 0.3% | 1 | |
  | masc | 92.0% | 7.3% | 16（5.3%） | |
  | **yodas_ar** | **40.0%** | **45.7%** | **133（44.3%）** | 韩语 11、无语音 11、土耳其语 6、法语 5 |

    - 例："This is the back of the brain." 标成 "هذا هو الجزء الخلفي من الدماغ."；"And I absolutely love how the team brought them together." 标成 "وأحب تماما كيف كونها الفريق."。原文和标注逐句对应，是 YouTube 英文视频配阿语字幕。
    - 怎么过的清洗：双引擎都按 `language = "ar"` 强制解码（`clean-ar.toml`）。英文语音被强制解成阿语时，引擎输出的就是阿语译文，能和翻译字幕对上。上面那条记录 Qwen3-ASR 对字幕的字错率 33.33%、whisper 66.67%，门槛 50%，`pass: true`。试跑报告只看了被拒的样本（"字幕是英、韩、西、法语翻译……"），留下来的没核对。
    - masc 判成英语的不是英文语音（58 逐条核对，我复看同意）：24 条非阿语标签多是阿语歌曲和方言，原版把它们转成拉丁字母（"Subhanallah, walhamdulillah"）、译成和原文无关的英文，或者输出阿拉伯文却标 English。只看原版的语种标签不能直接丢数据。
    - 份额：阿语普通识别 CE（含热词）里 yodas_ar 占约 21%（14,161 / 67,679）。按抽样比例（44.3% 是完整英文句）估，约 9% 的阿语 CE 样本是"英文语音 → language Arabic + 阿语译文"。
  - 和症状对得上：S2 终版判成阿语的 GigaSpeech 里，YouTube 部分 39.3%，播客 25.9%，LibriSpeech（朗读）不到 1%，和句子长短基本无关；输出是整句译文，不是阿语字母拼写英文。
  - 放大因素：回放里英文普通识别只占 2.65%（GigaSpeech 1.01%，common_voice_en、librispeech 各 0.76%），平均每步约 0.2 条，英文的语种判断几乎没被约束住。按任务分的判断项 KL 是全回放的平均，看不出英文这一小块的漂移。
  - 不是纠偏数据造成的：S2-noctx 第 2,572 步 GigaSpeech 也有 22.2% 判成阿语（中途检查 asrfull 的中间结果，240,204 条预测），LibriSpeech 0.4%。
  - 修法（数据层，最小）：yodas_ar 用不强制语种的语种判别重新过滤，只留阿语语音，出新版本；masc 一并过，58 加 whisper-large-v3 的语种概率作第二个判据，免得误杀方言和歌曲。其他阿语来源抽检已干净。葡语 pt-train-v2 用同样的强制语种清洗，进葡语轮之前先按同一办法抽检。
- 11-30 03:20 UTC：S2-noctx 中途检查的 asrfull 跑完（`run-20261130T011851Z-2a7c178e`）：英文普通识别 18.88，英文标签 90.10%（4,432 条判成阿语），中文 4.66、中文标签 99.86%，同样碰了英文语种这条停训线。它在 03:4x 已训完（只剩约半小时，最终检查点又是 G1–G3 的对照组，所以没停）。同一步数下，英文受损比 S2 轻（S2 是 32.06 / 82.01%）；它的阿语反而更多（补满到 164,640），原因没查，只记录。
- **11-30 04:0x UTC G1、G2 成立**（S2 对 S2-noctx，ctx-v2 Emilia 挖题，配对 bootstrap 2,000 次）：
  - G1（训练没见过的 1,680 条）：67.44 → 68.87，+1.43 [+0.42, +2.50]，下限 > 0。50 条变对，26 条变错。
  - G2（原转写已对 · 明确说明，662 条）：88.52 → 89.58，+1.06 [−0.45, +2.57]，没有显著变差。
  - 参照：11.17 67.56 / 88.22，阶段 1 67.14 / 87.76。两个臂的阿语数据有同一种污染，这里比的只是加不加纠偏，结论不受影响。
  - **G3（第一轮，11-30 05:4x UTC）：2 项回退**。用 [g3_compare.py](../../scripts/g3_compare.py) 比 S2 和 S2-noctx 的交付 27 组，全表在 [g3/g3.md](g3/g3.md)。S2-noctx 的 27 组 05:38 跑完（`pt-9z199yr2`）。
    - 回退（显著且 > 0.5 个点）：crosslingual 漏识率 11.29 → 13.11（+1.82 [+1.01, +2.69]）；scene-asr 字错率 5.47 → 6.54（+1.07 [+0.76, +1.38]）。
    - 门槛移动：crosslingual-es 误报 −0.42、漏识 +0.69，和 +0.27，在余量内。
    - 显著但不到 0.5 个点的变差有十来项，不算回退：v12 漏识 +0.25，英文 TS 误报 +0.40、漏识 +0.20，热词召回 −0.27 到 −0.40，chime4 漏识 +1.59（余量 2 个点）等。
    - 按规格，"G1 成立、G3 有回退"要把全表交给用户定用 S2 还是 S2-noctx。第一轮两个臂都因英文回退不能交付，所以等第二轮的 G1–G3 一起定，看这两项回退会不会复现。
  - 11-30（北京时间 12 点前后）用户定：数据修好后阶段 2 按原配方重训。只换 [make_t32_configs.py](../../scripts/make_t32_configs.py) 里 yodas_ar、masc 的版本，重新生成两个臂的配置，数据预检后提交 S2 和 S2-noctx。中途检查和门槛照旧。阿语两个来源由 58 重新过滤，葡语 8 个来源由 d9 抽检。
- 11-30 05:02 UTC：S2-noctx 终版的任务 31 门槛跑完（`/workspace/data/ae-runs/ts-overlap-t32-noctx-s10290/runs/`）。英文普通识别 27.95、英文标签 84.18%（7,146 条判成阿语），和 S2 终版（28.15 / 85.17%）几乎一样；第 0.25 处 S2-noctx 受损较轻，训完后两边就一样了。中文 4.55，v12 10.42 / 225 / 232，英文 TS 误报 558、漏识 332。
- **11-30 第二轮准备（阿语数据已修）**：58 登记了 `yodas_ar@ar-train-lid-20261130`（保留 73,278 / 195,696 条，去掉外语 116,984 条，其中英语约 9.6 万；无语音 5,434 条；复查判成阿语 99.0%）和 `masc@ar-train-lid-20261130`（保留 791,902 / 799,866 条；复查判成阿语 93.0%，余下 15 条逐条看过，是阿语歌曲和方言被误判），audio-data-contract PR #350。
  - [make_t32_configs.py](../../scripts/make_t32_configs.py) 只换这两个来源的版本，输出新文件 `configs/t32-ce-data-lid.yaml`、`t32-ce-data-noctx-lid.yaml`。和第一轮相比只差版本号、评测隔离名单和热词名单（yodas_ar 带热词的行 14,421 条，配额 8,438 条）；配额、步数（10,290）和 CE 样本数（164,640）都不变。回放配置重写后逐字节相同；已弃用的正式训练器配置不再重写。
  - 训练配置 `configs/train-t32-stage2-lid.yaml`、`train-t32-stage2-noctx-lid.yaml`：只改 CE 数据、检查点目录（`checkpoints-lid`、`checkpoints-noctx-lid`）和 W&B 名（加 `-arlid`），执行记录接着编号（002）。
  - 交接脚本 [launch_t32_lid.sh](../../scripts/launch_t32_lid.sh)：等新 CE 流的数据预检通过（`job_t32_preflight.sh lid`），提交 S2（停 2 个空占作业）和 S2-noctx（停 1 个），各自起 0.25 中途检查，离训完约半小时（第 9,300 步）再排最终守门。守门作业排在队列里时会抢任何空出来的节点，最多只等 90 分钟模型，所以不提前排。
  - `job_t32_admit.sh` 重启 W&B 转发时也用本机锁，和守门的放行不会互相冲掉。
- **11-30 05:38 UTC 第二轮开训**（[launch_t32_lid.sh](../../scripts/launch_t32_lid.sh)，日志 `task32-stage2/handoff-lid.log`）。新 CE 流的数据预检 05:34 / 05:36 通过（`task32-stage2/preflight/data-preflight-t32-ce{,-noctx}-lid.json`）。
  - S2：`attempts/002`，作业 `pt-zhdykkku`，2 节点（10.119.18.31、10.119.18.98），05:38 放行。约 1.2 秒一步，W&B `AmphionASR-ts-overlap-t32-stage2-ctxkl-from-t31s30k-ce-ar-ctx3x-replaykl1-t31-10290steps-16gpu-codev5-arlid-002`，远端 running，05:5x 已有 19 行指标。
  - S2-noctx：`attempts-noctx/002`，作业 `pt-hiam5u1m`，1 节点（10.119.17.3），05:53 放行。W&B `…-8gpux2acc-codev5-arlid-002`。
  - 中途检查：两份 `t32_early_check.sh`（缓存名 `ts-overlap-t32-s2lid-ck2572`、`ts-overlap-t32-noctxlid-ck2572`），开发机 GPU 对 0/2/4 和 2/4/4，锁在 `/dev/shm`。
  - **误排守门（已处理）**：S2-noctx 的提交在后台跑，它的守门等待在 05:38 读到的最新执行记录还是已训完的 `attempts-noctx/001`，于是立刻排了 3 个守门作业。其中 `pt-gsegi02x` 占了一个空节点等模型，按 90 分钟上限会白白超时。05:52 停掉这 3 个作业（`pt-gsegi02x`、`pt-dl1qawnz`、`pt-rf88h5zt`），旧的 node-0 和 wandb-ready 标记挪到 `gate-noctxlid-s10290-t31gates/stray-0538/`。脚本改成直接指定执行记录目录（002），S2-noctx 的守门等待另起一个进程补上。主启动进程也停了：它停在 `wait`，返回后会按旧的字节偏移读改过的脚本。它派生的子进程照常在跑。
- 11-30 09:05 UTC：S2 第二轮训完（`attempts/002` completed），09:25 起最终守门在 ACP 上跑（`gate-s2lid-s10290-*`，交付 27 组 `pt-yrcy2nz2` 排队）。S2-noctx 第二轮 09:29 在第 6,120 步，约 11:50 训完。
  - 第二轮两份中途检查 09:3x 停掉：模型 06:46 / 07:34 进了缓存，但开发机 GPU 0–6 从约 07:30 起被另一位用户占着（每卡约 21 GB），一直没有整对空闲的 GPU，lane 一条都没起。S2 的最终守门里就有英文那一项，在 ACP 上出结果更快；S2 终版英文仍坏的话就停 S2-noctx。
- **11-30 10:47 UTC S2 第二轮终版守门出齐：英文修好了，但 5 项没过，其中 scene-asr 丢轮是阶段 2 配方本身的问题，两个臂都有**。
  - 记录 `/workspace/data/ae-runs/ts-overlap-t32-s2lid-s10290/runs/`（任务 31 门槛 `pt-o5vx3o59`，阿语和 ctx-v2 `pt-doqdjxbk`，都没有复用预测，W&B 远端 finished）。普通识别 `092843Z-5159bdb7`，西语普通识别 `092843Z-b84f498f`，v12 `092844Z-9d549e67`，英文 TS `094015Z-6ef0b6e1`，客户 TS `095019Z-637f3944`，西语 TS `093815Z-a915981a`，会议 `092843Z-cb1abbb4`、`094648Z-bbb4bd93`、`095142Z-0d79ad8f`、`095846Z-4dc41f0e`，scene-asr `095347Z-d169ede2`，ar-asr-test `092854Z-bf3ca438`，ctx-v2 `092854Z-0456c781`。
  - 报告在 `/workspace/data/ts-overlap-20261119/task32-stage2/report-lid/`（会议、scene-asr、语种标签、v12 重叠，以及下面用到的分析脚本）。

  | | 11.17 | 阶段 1 第 3 万步 | S2 第一轮 | **S2 第二轮** | 门槛 |
  |---|---:|---:|---:|---:|---|
  | 英文普通识别 | 8.07 | 8.11 | 28.15 | 8.10 | ≤ 8.23 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.47 / 99.83 | 99.97 / 99.49 / 99.81 | 99.78 / 85.17 / 99.69 | 99.89 / 99.11 / 99.70 | ≥ 98.97 / 98.47 / 98.83 |
  | 中文普通识别 | 4.34 | 4.50 | 4.59 | **4.54** | ≤ 4.43 |
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.50 / 198 / 244 | 10.57 / 185 / 264 | 10.47 / 219 / 232 | ≤ 12.84 / 371 / 369 |
  | v12 重叠 ≥ 0.9 对 11.17 | — | −4.22 | — | −4.39 [−5.09, −3.71] | 上限 < 0 且 ≤ −3.55 |
  | 英文 TS 误报 | 657 | 620 | 606 | 548 | ≤ 670 |
  | 客户 TS 字错率 / 误报 / 漏识 | 18.75 / 0 / 1 | — | — | 16.67 / 0 / 1 | 不差于 11.17 |
  | 西语普通识别（3 集合并） | 5.26 | 5.30 | 5.42 | **5.44** | ≤ 5.36 |
  | 西语 TS 字错率 / 误报 | 27.30 / 207 | 25.22 / 176 | 25.76 / 145 | 25.70 / 145 | ≤ 27.85 / 211 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 3.80 / 7.13 / 6.92 | 1.83 / 4.30 / 6.83 | — | 2.44 / **4.85** / **8.28** | ≤ 2.57 / 4.19 / 7.42 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 5.74 / 5.21 / 3.96 | 9.20 / 6.91 / 3.17 | — | 8.30 / 6.43 / 2.68 | ≤ 10.10 / 7.34 / 4.36 |
  | scene-asr 其他说话人丢掉的轮次 | 140 | 166 | 289 | **240** | ≤ 154 |
  | ar-asr-test 判成阿语 | 0.6% | — | 99.7% | 99.6% | ≥ 93% |
  | 阿语词错率 CV / FLEURS / MGB-2 | — | — | 21.7 / 14.5 / 20.4 | 21.7 / **14.9** / 20.8 | ≤ 21.8 / 12.7 / 22.4 |
  | ctx-v2 G1 / G2（只记录，配对比较等 S2-noctx） | 67.56 / 88.22 | 67.14 / 87.76 | 68.87 / 89.58 | 69.17 / 90.18 | — |

  - 第一轮表里没有算会议、scene-asr 和西语普通识别三行，这次补上；第一轮两个臂的这三项也一并算了（见下）。
  - **英文修好了**：GigaSpeech 判成阿语从 34.2% 降到 0.8%（S2 第一轮 → 第二轮；162 / 19,930），英文普通识别回到 8.10。阿语数据重新过滤有效。所以 S2-noctx 第二轮不停，继续训完当 G1–G3 的对照组。
  - **scene-asr 丢轮是阶段 2 配方带来的，和纠偏数据无关**（[sceneasr_drop_pairs.py](../../scripts/sceneasr_drop_pairs.py)，对阶段 1 按对话配对）：S2 第一轮 +123 [+92, +156]，S2-noctx 第一轮 +76 [+49, +105]，S2 第二轮 +74 [+47, +103]。
    - 症状：多人长对话不给注册音频做普通识别，只转第一个说话人（和音色相同的轮次），其他人整段丢掉，输出 `stop` 正常结束，不是截断。例：`asr-quiet-discussion:0082` 参考 310 字，阶段 1 输出 246 字，S2 第二轮 51 字。
    - 机理和任务 29 查到的一致："只转一个人"的 TS 习惯漏进没有注册的普通识别。阶段 2 的 CE 流里一半（81,508 / 164,640）是阿语 TS，另有 4,614 条背景人声普通识别（只转主讲人），却没有"多人全转"的普通识别；回放里的 allspk-asr（RAMC、AISHELL-4、AliMeeting，约占回放权重 1%）只算对阶段 1 的 KL，而阶段 1 自己就丢 166 轮。
    - 旁证：西语增量 es116（同样冻结编码器只训 LLM、CE 里是西语 TS 和普通识别）也让这一项从 109 增到 140（v18avg3 → 11.17，+31 [+12, +49]）。
  - **会议往"多出字"挪**：对阶段 1 按录音配对，误报 AISHELL-4 +0.60 [+0.41, +0.82]、AliMeeting +0.55 [+0.10, +0.99]、RAMC +1.45 [+0.52, +2.86]；漏识同时降 0.90 / 0.47 / 0.49。第一轮两个臂方向相同、幅度小一些（RAMC +0.38 / +0.59）。机理没查清，只记录。
  - **西语普通识别**比 11.17 高 0.18 [+0.12, +0.24]，其中阶段 1 → 阶段 2 是 +0.14 [+0.08, +0.18]（报告目录里的 `pboot.py`，按句配对 bootstrap）；第一轮两个臂也是 5.42 / 5.43。
  - **阿语 FLEURS 没过是真的**：428 条，bootstrap 95% 区间 [13.45, 16.56]，下限也高于 12.7。不是截断（输出不到参考一半的只有 2 条，占错误 4%），主要是替换错误。阶段 2 冻结了编码器，阿语声学识别受阶段 1 编码器限制（任务 30：11.17 编码器和 LLM 一起偏离原版）。CV、MGB-2 是原版的 1.29 / 1.21 倍，FLEURS 是 1.52 倍。
  - 英文普通识别的空目标误报 1,314 → 1,618（11.17 → S2 第二轮），漏识 170 → 100，同样是"多出字"的方向，不在门槛里。
- **11-30 12:4x UTC 第二轮 G1、G2 成立**（S2 第二轮对 S2-noctx 第二轮，ctx-v2 `run-20261130T092854Z-0456c781` 对 `run-20261130T115450Z-8ee6e52e`，配对 bootstrap 2,000 次，种子 0）：
  - G1（1,680 条）：67.38 → 69.17，+1.79 [+0.83, +2.74]，52 条变对，22 条变错。
  - G2（662 条）：88.22 → 90.18，+1.96 [+0.30, +3.47]，没有变差。
  - 同一脚本复算第一轮：G1 +1.43 [+0.42, +2.44]、G2 +1.06 [−0.45, +2.42]，和上面记的一致（上限差 0.06 是重抽样实现不同）。脚本在 `task32-stage2/report-lid/g12boot.py`。
  - G3 等 S2-noctx 第二轮的交付 27 组跑完。
- **11-30 13:45 UTC S2-noctx 第二轮终版守门出齐**（`/workspace/data/ae-runs/ts-overlap-t32-noctxlid-s10290/runs/`，任务 31 门槛 13:13 跑完，交付 27 组 13:45 跑完）。和 S2 第二轮一样过不了，scene-asr 丢得更多：

  | | 阶段 1 第 3 万步 | S2 第二轮 | S2-noctx 第二轮 | 门槛 |
  |---|---:|---:|---:|---|
  | 英文普通识别 | 8.11 | 8.10 | 8.12 | ≤ 8.23 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.49 / 99.81 | 99.89 / 99.11 / 99.70 | 99.87 / 98.88 / 99.65 | ≥ 98.97 / 98.47 / 98.83 |
  | 中文普通识别 | 4.50 | 4.54 | **4.50** | ≤ 4.43 |
  | v12 字错率 / 误报 / 漏识 | 10.50 / 198 / 244 | 10.47 / 219 / 232 | 10.63 / 176 / 262 | ≤ 12.84 / 371 / 369 |
  | v12 重叠 ≥ 0.9 对 11.17 | −4.22 | −4.39 | −4.20 [−4.87, −3.56] | 上限 < 0 且 ≤ −3.55 |
  | 英文 TS 误报 | 620 | 548 | 536 | ≤ 670 |
  | 客户 TS 字错率 / 误报 / 漏识 | — | 16.67 / 0 / 1 | 17.71 / 0 / 1 | 不差于 18.75 / 0 / 1 |
  | 西语普通识别 | 5.30 | 5.44 | **5.43** | ≤ 5.36 |
  | 西语 TS 字错率 / 误报 | 25.22 / 176 | 25.70 / 145 | 25.65 / 129 | ≤ 27.85 / 211 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 1.83 / 4.30 / 6.83 | 2.44 / 4.85 / 8.28 | 1.81 / **4.27** / 7.24 | ≤ 2.57 / 4.19 / 7.42 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 9.20 / 6.91 / 3.17 | 8.30 / 6.43 / 2.68 | 9.33 / 6.84 / 2.86 | ≤ 10.10 / 7.34 / 4.36 |
  | scene-asr 其他说话人丢掉的轮次 | 166 | 240 | **275** | ≤ 154 |
  | ar-asr-test 判成阿语 | — | 99.6% | 99.7% | ≥ 93% |
  | 阿语词错率 CV / FLEURS / MGB-2 | — | 21.7 / 14.9 / 20.8 | 21.8 / **14.2** / 20.8 | ≤ 21.8 / 12.7 / 22.4 |

  - scene-asr 对阶段 1 按对话配对：S2-noctx +109 [+78, +140]，S2 +74 [+47, +103]。不加纠偏丢得更多，再次说明丢轮来自阿语 CE，不是纠偏数据。
  - 会议误报对阶段 1：S2-noctx 的 AliMeeting −0.03 [−0.45, +0.31]、RAMC +0.41 [+0.11, +0.76]，S2 是 +0.55 / +1.45。第二轮 S2 的会议误报上升有一部分跟纠偏数据走；第一轮两个臂方向相反（RAMC S2 +0.38、S2-noctx +0.59），先看 G3 的配对结果。AliMeeting 4.27 只比阶段 1 的 4.30 低，门槛 4.19 阶段 1 就没过。
  - 报告：`report-lid/meeting-lid-both.*`、`sceneasr-drops-lid-both.txt`、`lang-tags-noctxlid.txt`、`v12-overlap-noctxlid.txt`。
- **11-30 14:4x UTC 第二轮 G3：9 项回退，第一轮那 2 项没有复现；新的回退几乎都是"空目标 / 背景音上多出字"**。[g3_compare.py](../../scripts/g3_compare.py) S2 第二轮对 S2-noctx 第二轮，全表 [g3-lid/g3.md](g3-lid/g3.md)。第一次跑时我给的 20 分钟超时掐断了 asr-benchmark 的比对，去掉超时重跑。
  - 第一轮的回退：crosslingual 漏识 +0.15 [−0.61, +0.91]、scene-asr 字错率 −0.74 [−1.09, −0.42]（变好），都不再是回退。
  - 误报类回退：babble4 误报 CER +0.59 / WER +0.87，babble3 WER +1.00，first-other 误报 +0.79，asr-benchmark 英文空目标误报 +0.66。没到余量但同方向：v12 误报 +0.31、ts-es-v1 误报 +0.26。会议误报（任务 31 门槛，按两臂各自对阶段 1 的差估算）AliMeeting 约 +0.6、RAMC 约 +1.0。
  - customer-asr +11.82 [+1.61, +32.64]：155 条里多出的 81 个错，60 个来自同一条（`general:dq-0312c30b68790125`，参考是重复的"请执行"，S2-noctx 输出空，S2 把背景闲聊整段转了出来），也是多出字。
  - 警务词：badcase 字错率 +16.67、召回 −13.33，customer-hotwords +1.37。60 行里同一段"e警保"在多个条件下重复，S2 都写成"易筋宝"。
  - 收益（同上）：G1 +1.79 [+0.83, +2.74]，G2 +1.96 [+0.30, +3.47]。
  - 按规格，"G1 成立、G3 有回退"由用户定用 S2 还是 S2-noctx。第三轮两个臂都在训，配方只多了 allspk-asr，交付前用第三轮的 G1–G3 定。
- **11-30 第三轮：CE 里补多人全转的普通识别**（用户 12:3x："先跑训练"，有一个 ACP 节点空着；替换 11.17 不着急）。
  - 改动只有一处：把回放里 3 个真实会议的 allspk-asr（final v4：magicdata_ramc 9,902 条、aishell4 4,267 条、alimeeting_sdm 2,527 条，10–90 秒、多为两人对话）放进 CE 流，共 16,464 条（第二轮 CE 的 10%），按条数分配：9,764 / 4,208 / 2,492，每个来源约一遍。[make_t32_allspk_configs.py](../../scripts/make_t32_allspk_configs.py) 在第二轮的 `-lid` CE 配置上追加，输出 `configs/t32-ce-data{,-noctx}-allspk.yaml`；其余条目逐项相同。
  - 步数 10,290 → 11,319（181,104 / 16），阿语和纠偏的配额不变。回放配置不变（它的轮次和步数无关；allspk-asr 在回放里仍算 KL，约占 1%）。
  - 训练配置 `configs/train-t32-stage2{,-noctx}-allspk.yaml`：两个臂都是 1 节点 × 8 卡、梯度累积 2（第二轮 S2 是 2 节点；每步仍是 16 条 CE + 16 条回放），检查点目录 `checkpoints{,-noctx}-allspk`，W&B 名加 `allspk10`。
  - 风险：阶段 2 第一次在中文数据上算 CE，中文普通识别要盯（任务 08 见过回放上加 CE 会漂移）。这批是人工标注的真实会议、终版 v4 文本。
  - 评测隔离：会议评测集的录音（meeting-v5 AliMeeting 19 场、RAMC 37 场，meeting-v3 AISHELL-4 20 场）和这三个训练版本的录音按 ID 精确比对，没有重叠。
  - 数据预检 12:44 通过（`task32-stage2/preflight/data-preflight-t32-ce-allspk.json`，16 卡、batch 1，3 个新来源配额如上，总数 181,104）。
  - 启动：[launch_t32_allspk.sh](../../scripts/launch_t32_allspk.sh) `s2` / `noctx`，日志 `task32-stage2/launch-allspk-ARM.log`。开发机 GPU 0–5 仍被另一位用户占着，所以 0.25 中途检查（第 2,830 步）改在 ACP 上跑任务 31 门槛（scene-asr、中英普通识别和标签、v12、TS、会议、西语），第 2,000 步时排队；最终守门第 10,400 步时排队。
  - 开训：S2 `pt-dovg9igw`（`attempts/003`）12:58 UTC 第 1 步，约 2.0 秒一步；S2-noctx `pt-2aw5zgsy`（`attempts-noctx/003`）13:14 开训，约 2.1 秒一步。W&B 两个 run（名字以 `-allspk10-…-arlid-003` 结尾）远端 running，训练指标在持续上传（已核验）。
- **11-30 15:48 UTC S2 第三轮中途检查（第 2,830 步）：scene-asr 丢轮回到门槛内，没有碰停训线**。
  - 记录 `/workspace/data/ae-runs/ts-overlap-t32-s2allspk-ck2830/runs/`（ACP 1 节点，任务 31 门槛，都没有复用预测）；报告 `task32-stage2/report-allspk/`。

  | | 阶段 1 | S2 第二轮终版 | **S2 第三轮 第 2,830 步** | 门槛 |
  |---|---:|---:|---:|---|
  | scene-asr 其他说话人丢掉的轮次 | 166 | 240 | **149** | ≤ 154 |
  | 中文普通识别 | 4.50 | 4.54 | 4.68 | ≤ 4.43（停训线 > 4.70） |
  | 英文普通识别 | 8.11 | 8.10 | 7.92 | ≤ 8.23 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.49 / 99.81 | 99.89 / 99.11 / 99.70 | 99.86 / 99.14 / 99.59 | ≥ 98.97 / 98.47 / 98.83 |
  | v12 字错率 / 误报 / 漏识 | 10.50 / 198 / 244 | 10.47 / 219 / 232 | 10.58 / 202 / 234 | ≤ 12.84 / 371 / 369 |
  | 英文 TS 误报 | 620 | 548 | 518 | ≤ 670 |
  | 西语 TS 字错率 / 误报 | 25.22 / 176 | 25.70 / 145 | 26.05 / 112 | ≤ 27.85 / 211 |
  | 客户 TS | — | 16.67 / 0 / 1 | 17.71 / 0 / 1 | 不差于 18.75 / 0 / 1 |
  | 西语普通识别 | 5.30 | 5.44 | 5.49 | ≤ 5.36 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 1.83 / 4.30 / 6.83 | 2.44 / 4.85 / 8.28 | 1.77 / 4.59 / 6.95 | ≤ 2.57 / 4.19 / 7.42 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 9.20 / 6.91 / 3.17 | 8.30 / 6.43 / 2.68 | 9.01 / 6.38 / 3.04 | ≤ 10.10 / 7.34 / 4.36 |

  - scene-asr 对阶段 1 按对话配对：−17 [−37, +1]，"一人基本丢掉"的对话 59 → 52（新增 8、修好 15）。CE 里加多人全转的普通识别，直接修掉了阶段 2 的丢轮。
  - 会议误报对阶段 1 都不显著（AISHELL-4 −0.06、AliMeeting +0.29 [−0.09, +0.68]、RAMC +0.11），AliMeeting 漏识 −0.52 [−0.95, −0.13]。
  - 中文 4.68：按来源对 S2 第二轮终版配对，增量集中在 TALCS +0.70 [−0.04, +1.43]（中英混说，阶段 1 查过的长尾），magicdata +0.08 [+0.04, +0.13]，其余来源持平或变好（wenetspeech −0.08、common_voice_zh −0.10）。第一轮 S2 在同一位置（第 2,572 步）也是 4.70，训完是 4.59。所以目前不能归到新加的中文 CE 上，看终版。`report-allspk/zh-delta-ck2830-vs-s2lid.txt`。
  - 西语普通识别 5.49，仍没过，和第二轮同一问题，这一轮没改。
- **11-30 16:59 UTC S2-noctx 第三轮中途检查（第 2,830 步）：丢轮少了很多但还没回到门槛内，没有碰停训线**（`/workspace/data/ae-runs/ts-overlap-t32-noctxallspk-ck2830/runs/`）。
  - scene-asr 其他说话人丢掉的轮次 199（第二轮终版 275，门槛 154），对阶段 1 +33 [+11, +56]。同一位置 S2 是 149。不加纠偏时阿语 TS 的配额更多（纠偏的 6,225 条按块权重分给了阿语），纠偏数据里也有多人记录，两边方向一致：第二轮 S2 240、S2-noctx 275。
  - 中文 4.60、英文 8.12，标签 99.76 / 98.93 / 99.50；v12 10.34 / 202 / 236，英文 TS 误报 627，西语 TS 24.97 / **219**（门槛误报 ≤ 211），客户 TS 17.71 / 0 / 1，西语普通识别 5.49。
  - 会议误报 AISHELL-4 / AliMeeting / RAMC 1.92 / 4.14 / **8.74**，漏识 9.39 / **7.47** / 2.55（门槛漏识 ≤ 7.34）。
  - 报告 `report-allspk/*noctx-ck2830*`。
- **12-01 03:xx UTC 第三轮终版守门（11-30 22:40 前全部跑完）：两个臂都不能交付；S2 中途检查时的丢轮改善没有保持到训完**。记录 `/workspace/data/ae-runs/ts-overlap-t32-{s2,noctx}allspk-s11319/runs/`，报告 `task32-stage2/report-allspk/`（`*-final*`、`plainasr-vs-1117.txt`、`g12-final.txt`）。

  | | 11.17 | S2 第三轮 | S2-noctx 第三轮 | 门槛 |
  |---|---:|---:|---:|---|
  | 中文普通识别 | 4.34 | **4.51** | **4.52** | ≤ 4.43 |
  | 英文普通识别 | 8.07 | **8.50** | 8.07 | ≤ 8.23 |
  | 西语普通识别 | 5.26 | **5.46** | **5.43** | ≤ 5.36 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.47 / 99.83 | 99.86 / 98.55 / 99.66 | 99.87 / 99.09 / 99.66 | ≥ 98.97 / 98.47 / 98.83 |
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.54 / 195 / 249 | 10.44 / 217 / 232 | ≤ 12.84 / 371 / 369 |
  | v12 重叠 ≥ 0.9 对 11.17 | — | −4.24 [−4.96, −3.55] | −4.47 [−5.17, −3.81] | 上限 < 0 且 ≤ −3.55 |
  | 英文 TS 字错率 / 误报 / 漏识 | 13.60 / 657 / 370 | 12.88 / 545 / 345 | 13.00 / 636 / 254 | 误报 ≤ 670 |
  | 西语 TS 字错率 / 误报 / 漏识 | 27.30 / 207 / 268 | 25.97 / 133 / 207 | 25.58 / 121 / 188 | ≤ 27.85 / 211 |
  | 客户 TS | 18.75 / 0 / 1 | 16.67 / 0 / 1 | 17.71 / 0 / 1 | 不差于 11.17 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 3.80 / 7.13 / 6.92 | 2.02 / **4.69** / 7.31 | 2.32 / **5.40** / **7.94** | ≤ 2.57 / 4.19 / 7.42 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 5.74 / 5.21 / 3.96 | 8.91 / 6.64 / 2.94 | 8.17 / 5.82 / 2.47 | ≤ 10.10 / 7.34 / 4.36 |
  | scene-asr 其他说话人丢掉的轮次 | 140 | **252** | **189** | ≤ 154 |
  | ar-asr-test 判成阿语 / CV / FLEURS / MGB-2 | 0.6% / 122.8 / 106.4 / 73.3 | 99.7% / 21.7 / **14.8** / 20.8 | 99.6% / 21.6 / **14.3** / 20.6 | ≥ 93% / ≤ 21.8 / 12.7 / 22.4 |
  | ctx-v2 G1 / G2 | 67.56 / 88.22 | 68.81 / 89.58 | 67.32 / 88.37 | — |

  - 对 11.17 逐句配对（全部普通识别测试集按语种合计，2,000 次）：中文 +0.13 [+0.09, +0.18] / +0.14 [+0.10, +0.17]，英文 +0.42 [+0.36, +0.49] / +0.15 [+0.08, +0.21]，西语 +0.20 [+0.14, +0.26] / +0.17 [+0.11, +0.24]（S2 / S2-noctx）。
  - scene-asr：S2 第 2,830 步 149 → 终版 252（对阶段 1 +86 [+60, +114]），回到第二轮的"只转第一个人"，同一批对话、同样的输出；S2-noctx 199 → 189（+23 [+1, +47]）。allspk-asr 进 CE 在 S2-noctx 上有效（第二轮 275），在 S2 上没有效果（第二轮 240）。
  - S2 英文 8.50：GigaSpeech 9.53 → 10.04，标成英文的部分 8.92（三者里最低）；增量来自判成阿语 162 → 420 条（+0.42 个点）和空输出 100 → 149 条（`language None`，+0.24 个点），都是短句。中途检查时判成阿语 171 条，后段漂出来的。
  - G1 +1.49 [+0.42, +2.62]、G2 +1.21 [−0.45, +2.72]（S2 对 S2-noctx），三轮都成立。
  - G3（[g3-allspk/g3.md](g3-allspk/g3.md)）：回退 4 项，crosslingual 漏识 +1.21、scene-asr 字错率 +0.50、chime4 字错率 +2.90 / 漏识 +3.48；第二轮的误报类回退这次都变成了改善（babble4 误报 −1.06、first-other 误报 −1.24）。两个臂谁好谁坏在轮次之间反过来（第二轮会议误报和丢轮 S2 好，第三轮 S2-noctx 好），单次训练的波动和臂间差同量级，只有 G1 稳定。
- **12-01 用户质疑阿语词错率门槛（"莫名其妙"），这条门槛不再作为交付卡点**。
  - 来历：71 在 11-29 写的草案，没经用户确认。"各自 ≤ 原版 × 1.3"借自西语交付时与原版的差距（1.15–1.37 倍），本身就不自洽：西语 FLEURS 交付时是 1.37 倍，按这条规则也过不了。FLEURS 只有 428 句。
  - 第三轮对原版的倍数：CV 1.29、FLEURS 1.51 / 1.46、MGB-2 1.21 / 1.20，三集合并 1.26 / 1.25（S2 / S2-noctx；原版合并 16.55，S2 20.82，S2-noctx 20.61）。
  - 以后只报对原版的倍数，不判过不过。阿语的质量要求等用户给业务口径。
- 12-01 用户：纠偏用不用"等待"（第四轮两个臂照常训）；阶段 1 带来的两项回退走部署端修复"可以"（重复截断、会议注册选取规则）。
  - **重复截断不做**：离线在已有预测上模拟（输出尾部 1–40 个单位连续重复 ≥ 3 次就只留一次，`report-allspk/rep_trunc_sim.py`）。第三轮模型已经没有可截的循环（S2-noctx 最大一处只省 13 个错），反而截掉了真实的重复（"嗯嗯嗯""对对对"），约 270 条变差，中文 3.667 → 3.698。11.17 那句 486 个 token 的 TALCS 循环能省 447 个错，但部署栈的按时长限长已经挡住这类失控。
  - 中文对 11.17 的 +0.14 是多集一起小幅变差，不是循环：WenetSpeech test_net 5.38 → 5.64、四川话 easy / hard 14.44 / 25.69 → 15.37 / 27.90、CV 中文 4.77 → 4.93、TALCS 7.92 → 8.23（S2-noctx 第三轮；阶段 1 已有一半）；KeSpeech 方言变好。我 11-30 说的"中文回退是中英混说循环"对现在的模型不成立。
  - **会议注册选取在下游**：部署包只接收调用方发来的 5 秒注册（`AMPHION_TSASR_ENROLL_SEC`），我们的代码里没有选注册的逻辑。能做的是把任务 29 的因果结论（开头注册换成同一人稍后的对话语句，多出的漏识少 51%，11.17 同样受益）整理成给下游的取法建议。
- **12-01 03:52 UTC 第四轮：CE 里加 11.17 的普通识别块**（[make_t32_asrce_configs.py](../../scripts/make_t32_asrce_configs.py)，`configs/t32-ce-data{,-noctx}-asrce.yaml`）。
  - 改动：在第三轮的 CE 上追加回放里全部 `task: asr` 来源（28 个：中英西各语料、空目标和背景人声池、远场；allspk-asr 已在 CE 里，不重复），按回放权重分 45,280 条，占新 CE 的 20%。S2 里纠偏用的 wenetspeech_clean 说明录音名单是另一个来源，普通识别块的 wenetspeech_clean 照常加，两臂加的内容逐条相同。
  - 份额的来源：es116 的批里西语占 13.75%，其余照 11.17 原配比算 CE，其中普通识别占 22.9%，所以普通识别是 CE 样本的 0.8625 × 22.9% = 19.7%，取 20%。
  - TS 和热词仍只算 KL（在 GRPO 模型上继续算 CE 会冲掉 TS 能力：任务 04、纠偏线 11-23）。第三轮的 allspk-asr（普通识别 CE）没有让中文变差（4.51，第二轮 4.54），是普通识别可以算 CE 的旁证。
  - 步数 11,319 → 14,149（226,384 / 16），阿语、纠偏、allspk 的配额不变。训练配置 `configs/train-t32-stage2{,-noctx}-asrce.yaml`，检查点 `checkpoints{,-noctx}-asrce`，W&B 名加 `asrce20`。
  - 预检 03:46 / 03:51 通过（`data-preflight-t32-ce{,-noctx}-asrce.json`，16 卡、batch 1，总数 226,384）。
  - 启动：[launch_t32_allspk.sh](../../scripts/launch_t32_allspk.sh) `s2asrce` / `noctxasrce`（日志 `task32-stage2/launch-{s2,noctx}asrce.log`），作业 S2 `pt-zy0jhof0`（`attempts/005`）/ S2-noctx `pt-yomyjcpf`（`attempts-noctx/004`）。S2 第一次提交（`attempts/004`，`pt-xu6mmhr6`）在启动时失败：W&B run 名 132 个字符，超过 128 的上限，训练没开始；名字里的 `-replaykl1-t31` 缩成 `-kl1` 后重交。中途检查在 checkpoint-3537（第 2,707 步排队），只用来决定停不停，不下结论；最终守门第 13,229 步排队。
  - 12-01 04:1x 两个臂开训（S2 第 20 步 1.9 秒一步，S2-noctx 第 80 步 2.1 秒一步），W&B 两个 run 远端 running、训练指标在上传（已核验）。
  - 12-01 58 通知：wenetspeech_clean 出了终版 v5（`train-punc-v1-20261102-final-v5-20261201`，adc #357），另有 1,324 条和评测参考同句（多在 test_net、ntuml2021，v4 里本来就有），名单是 v5 的 `exclude-records-eval-isolation.txt`。第四轮 CE 用的 v4 没有隔离名单：7,331 条抽自 14,480,879 条，抽到同句的期望约 0.7 条，11.17 当初也训过这批数据，所以不重训；下一次起训把 CE 和回放里的 wenetspeech_clean 都换成 v5 并加这份排除名单（12-01 已改为 v6，见下）。

## 已弃用的正式训练器方案（2026-11-29 前的草案，保留）

- 文件：[configs/train-data-t32-stage2.yaml](../../configs/train-data-t32-stage2.yaml)（153 个来源：11.17 配比 + 阿语按西语份额 13.75% 乘 K = 1.1668 + 纠偏），[configs/train-t32-stage2-formal.yaml](../../configs/train-t32-stage2-formal.yaml)（open-audio-llm 正式训练器，es116 的步数和学习率；执行记录目录改成 `attempts-formal-superseded`，避免误启动时和正式记录混在一起）。两份文件头都标了 SUPERSEDED。
- 弃用原因：见“为什么不用正式训练器”。
- 它的预检：第一次因 `replay.epoch_samples must be divisible by window_samples`（`catalog_sampler.py:83-84`，窗口 3000 除不尽 2,000,000）失败，改成 3125 后通过（`data-preflight-t32-stage2.json`）。按代码实际的损失分：TS 在线混音只算 CE 46.88%，按记录任务 24.19%，中英西普通识别 CE + KL 18.85%，热词 6.34%，阿语 / 纠偏普通识别只算 CE 3.74%。

## 证据

- 预检脚本 [job_t32_preflight.sh](../../scripts/job_t32_preflight.sh)（`ctxkl` 模式：两条流，batch 1，16 卡，code-v5，CPU），输出 `/workspace/data/ts-overlap-20261119/task32-stage2/preflight/`，状态记在 `status.txt`。
- **两条流都通过**（`status: passed`，16 卡、batch 1、真实采样器，每个来源解码了最短和最长样本）：CE 流 `data-preflight-t32-ce.json`（2026-11-29 04:44 UTC，rc=0），回放流 `data-preflight-t32-replay.json`（04:49 UTC，rc=0）。
- 加载条数和排除名单一一对得上：emilia2 10,366,459（−33）、masc 799,847（−19）、opendatalab 345,649（−7）、yodas v1.1 195,690（−6）、CV 32,350（−3）、mgb2 352,185（−1）；场景池 near 59,997（−3）、单人 48,864（−3）；背景人声语音 11,998（−2）；纠偏 923 / 326 / 316 / 281 / 229；TALCS 347,533。
- `native_language("ar")` 在 code-v5 里得到 `Arabic`，并通过 `qwen_asr` 的 `validate_language`；阿语 TS、背景人声池记录的语言都是 `ar`，空目标池的目标为空（标签 `language None`）。
- 启动器 dry-run（`open_audio_llm.cli train --config configs/train-t32-stage2.yaml --dry-run`）通过，生成 2 节点 sco 命令（作业名 `AmphionASR-ts-overlap-t32-stage2-ctxkl-…-001`），没有建执行记录。

**CE 流实际配比**（一个窗口 = 整个训练，164,640 条，每个来源的配额等于权重）：

| 按来源组 | 全程样本 | 占比 |
|---|---:|---:|
| 阿语 | 158,415 | 96.22% |
| 纠偏 | 6,225 | 3.78% |

| 按任务 | 全程样本 | 占比 | 其中 |
|---|---:|---:|---|
| TS 在线混音 | 81,508 | 49.51% | 全是阿语 |
| 普通识别（含空目标、背景人声） | 42,759 | 25.97% | 阿语 39,990，纠偏 wenetspeech_clean 2,769 |
| 热词识别 | 36,917 | 22.42% | 全是阿语 |
| 按记录任务（TS 记录等） | 3,456 | 2.10% | 纠偏 emilia2_mix / dialog / short |

**回放流实际配比**（每窗 2,500 条；中英归类按来源名粗分，混合池单列）：

| 按语种 / 来源组 | 配额 | 占比 |
|---|---:|---:|
| 中文（含中英会议、对话、TALCS） | 1,429 | 57.16% |
| 英文 | 466 | 18.64% |
| 西语 | 341 | 13.64% |
| 中英混合池（hw_sft、hard_hw_sft、split `all` 的空目标池） | 264 | 10.56% |

| 按任务 | 配额 | 占比 |
|---|---:|---:|
| TS 在线混音 | 1,152 | 46.08% |
| 按记录任务（TS 记录、会议、allspk、热词 SFT） | 688 | 27.52% |
| 普通识别（含空目标、背景人声、TALCS 25） | 570 | 22.80% |
| 热词识别 | 90 | 3.60% |

- 回放流全部只算 KL。配额为 1 的 10 个都是原有的小来源（任务 31 也是 1）。
- **回放里抽到说明录音**：按上面的配额和记录数，整个训练（≤ 10,290 × 16 × 8 条回放）经由完整来源抽到说明录音约 18 次（wenetspeech_clean 3.0、emilia2_mix 1.6 + 1.6、emilia2_short 5.0、emilia2_dialog 6.7）。这是 CE 6,225 次的 0.3%，低于规格的 1%，不加排除名单。
- 12-01 08:07 UTC S2-noctx 第四轮中途检查（第 3,537 步，`/workspace/data/ae-runs/ts-overlap-t32-noctxasrce-ck3537/runs/`，只用于停训判断）：中文 4.17（11.17 4.34）、英文 8.02、西语普通识别 5.38，标签 99.92 / 98.94 / 99.69，没碰停训线。scene-asr 对阶段 1 +91 [+64, +120]，比第三轮同一位置（+33）差。新加的普通识别块里有背景人声、空目标样本（"只转主讲人"），可能是原因之一，未验证，看终版。S2 的中途检查作业排到 08:07 才拿到节点，正在跑。
- 12-01 58 通知：wenetspeech_clean 再出终版 v6（`train-punc-v1-20261102-final-v6-20261201`，adc #364；在 v5 上再改 2,896 条英文写成汉字的句子，第二轮人工听审两字以上 40 条对 38 条），注册表里 v5 已标 superseded_by → v6。下一次起训用 v6，`exclude_records` 用 v6 自己的 `exclude-records-eval-isolation.txt`（1,323 条，ID 带 v6 前缀，v5 的名单对不上）。
- **12-01 17:xx UTC 第四轮终版守门：普通识别 CE 修好了中英西普通识别，两个臂仍不能交付，卡在 scene-asr 丢说话人（两臂）和会议误报（S2）**。记录 `/workspace/data/ae-runs/ts-overlap-t32-{s2,noctx}asrce-s14149/runs/`，报告 `task32-stage2/report-asrce/`（`plainasr-vs-1117.txt`、`lang-tags-final.txt`、`ts-final.txt`、`v12-overlap-final.txt`、`meeting-final.*`、`sceneasr-drops-final.txt`、`g12-final.txt`、`ar-*.txt` 及同名脚本）。

  | | 11.17 | S2 第四轮 | S2-noctx 第四轮 | 门槛 |
  |---|---:|---:|---:|---|
  | 中文普通识别 | 4.34 | 4.18 | 4.25 | ≤ 4.43 |
  | 英文普通识别 | 8.07 | 8.13 | 8.18 | ≤ 8.23 |
  | 西语普通识别 | 5.26 | 5.33 | 5.34 | ≤ 5.36 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.47 / 99.83 | 99.93 / 99.20 / 99.76 | 99.91 / 99.17 / 99.78 | ≥ 98.97 / 98.47 / 98.83 |
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.46 / 200 / 230 | 10.55 / 164 / 264 | ≤ 12.84 / 371 / 369 |
  | v12 重叠 ≥ 0.9 对 11.17 | — | −4.46 [−5.14, −3.81] | −4.27 [−4.97, −3.59] | 上限 < 0 且 ≤ −3.55 |
  | 英文 TS 字错率 / 误报 / 漏识 | 13.60 / 657 / 370 | 13.15 / 581 / 299 | 13.08 / 501 / 326 | 误报 ≤ 670 |
  | 西语 TS 字错率 / 误报 / 漏识 | 27.30 / 207 / 268 | 25.56 / 157 / 201 | 25.56 / 90 / 217 | ≤ 27.85 / 211 |
  | 客户 TS | 18.75 / 0 / 1 | 17.71 / 0 / 1 | 17.71 / 0 / 1 | 不差于 11.17 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 3.80 / 7.13 / 6.92 | 2.16 / **5.30** / **8.40** | 1.58 / 3.89 / 6.68 | ≤ 2.57 / 4.19 / 7.42 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 5.74 / 5.21 / 3.96 | 8.44 / 5.98 / 2.68 | 9.65 / 6.99 / 2.97 | ≤ 10.10 / 7.34 / 4.36 |
  | scene-asr 其他说话人丢掉的轮次 | 140 | **235** | **279** | ≤ 154 |
  | ar-asr-test 判成阿语 / CV / FLEURS / MGB-2 | 0.6% / 122.8 / 106.4 / 73.3 | 99.6% / 21.5 / 14.9 / 20.7 | 99.6% / 21.7 / 14.0 / 20.7 | 不设门槛；原版 96.6% / 16.8 / 9.8 / 17.2 |
  | ctx-v2 G1 / G2 | 67.56 / 88.22 | 68.93 / 89.88 | 66.79 / 87.92 | — |

  - **普通识别回到 11.17 水平**：对 11.17 逐句配对（全部普通识别测试集按语种合计，2,000 次）中文 −0.03 [−0.07, +0.00] / −0.00 [−0.04, +0.03]，英文 +0.18 [+0.12, +0.24] / +0.21 [+0.15, +0.27]，西语 +0.07 [+0.01, +0.13] / +0.09 [+0.02, +0.15]（S2 / S2-noctx）。第三轮是中文 +0.13 / +0.14、英文 +0.42 / +0.15、西语 +0.20 / +0.17。中英西普通识别和标签第一次全部过门槛；英文、西语仍比 11.17 略差，在门槛内。
  - **scene-asr 丢说话人仍没修住**：对阶段 1 按对话配对 S2 +69 [+42, +97]、S2-noctx +113 [+83, +145]；"一人基本丢掉"的对话 59 → 84 / 97。四轮八次训练都比阶段 1 多丢（+23 到 +123），两臂之间的差（第三轮 63 轮、第四轮 44 轮）和轮间变化同量级。
    - 第四轮普通识别块带进来"别转旁人"的样本：背景人声"只转主讲人"（中英西 2,469 条）、远处说话目标为空（中英 2,469 条），连同原有阿语背景人声 4,796 条，共 9,734 条，是第三轮的两倍。S2-noctx 189 → 279 与此同向，S2 252 → 235 不同向，不能定为原因。
    - 更直接的缺口：阶段 1 修 scene-asr 靠的是"长独白后换人"的对话 KL 流（任务 31：任务 29 丢 195 轮 → 第 2 万步 137 轮，与 11.17 持平），它写在 `ft_enc_replay.py` 里，`ctx_kl_train.py` 没有这路流（见"待定"5）。阶段 2 只有会议 allspk 的 CE（多为两人短轮次交替），不覆盖"第一人先独白 ≥ 10 秒再换人"这种结构，而丢轮正集中在这种结构上（任务 31 分档）。
  - **会议误报**：对阶段 1 按录音配对，S2 的 AliMeeting +1.00 [+0.40, +1.58]、RAMC +1.56 [+0.45, +3.19]；S2-noctx 三集都变好（−0.25 / −0.42 / −0.16）。和第二轮一样，S2 的会议误报上升跟纠偏数据走，但第三轮方向相反，仍按单次波动看。
  - S2-noctx 第四轮只差 scene-asr 一项；S2 差 scene-asr 和会议误报两项。
  - G1 +2.14 [+1.13, +3.21]（变对 58、变错 22）、G2 +1.96 [+0.45, +3.47]（S2 对 S2-noctx），四轮都成立。
  - G3（[g3-asrce/g3.md](g3-asrce/g3.md)）：回退 6 项，全是误报类：西语 TS v1 / v2 误报 +0.99 / +1.00，英文 TS 误报 +0.83，babble4 误报 +2.45，first-other 误报 +1.22，asr-benchmark 空目标误报 +4.06；v12 误报 +0.28（没到余量）。另有 crosslingual-en 误报 +0.80、漏识 −0.98 一对门槛移动。连同会议误报，带纠偏的 S2 在第二、四轮都是"多出字"，第三轮方向相反；G1 四轮都成立。纠偏的收益和误报代价并存，用不用仍由用户定。
- **12-01 用户："关于阿语，没有门槛，尽量靠拢基座能力"**。阿语不判过不过，目标是尽量接近原版 Qwen3-ASR-1.7B；报告对原版的差距，配方选择往缩小差距的方向走。
- **12-01 阿语与原版的差距在哪**（只用已有输出；原版 = 任务 30 `origall` `run-20261128T124715Z-e5e6c908`，第 6 版打分，逐句配对 2,000 次）：
  - 第二到第四轮差距不变：CV + FLEURS + MGB-2 合并，原版 16.55，S2 / S2-noctx 第四轮 20.66 / 20.69，+4.11 [+3.81, +4.39] / +4.14 [+3.85, +4.42]，1.25 倍。分集 CV +4.7（1.28 倍）、FLEURS +5.0 / +4.2（1.51 / 1.42 倍，428 句）、MGB-2 +3.5（1.20 倍）。Casablanca 方言 8 个子集也都比原版差 2–12 个点（`ar-vs-orig.txt`）。第四轮加普通识别 CE 对阿语没有影响（第三轮 20.82 / 20.61）。
  - **约 0.5 个点是数字写法**：MGB-2 参考里没有一个数字（5,365 句），原版有 41 句写了数字，我们 388 句（"70%" 对 "سبعين في المائة"，一处算 3 个错）。阿语打分没有中文第 6 版那样的数字读法。去掉任一方多写数字的句子后合并差距 +3.61 [+3.30, +3.90]，MGB-2 从 +3.48 降到 +2.45（`ar-nodigit-gap.txt`）。
  - **其余约 3.6 个点是真实的识别差距**（S2 第四轮，每百词）：远替换 4.30 → 6.47（+2.2）、删词 1.47 → 2.74（+1.3，大半在 MGB-2：1.86 → 4.08）、近替换 9.00 → 10.13（+1.1）、插入 1.77 → 1.31。去掉空格算字错率也是 6.35 → 8.82，不是分词写法造成的（`ar-err-types.txt`）。
    - MGB-2 多删的词：除数字连带的"في""المية"外，多是口语里的"يعني""اللي"、重复的"ال ال""اللي اللي"。原版照原样转写（与 MGB-2 参考一致），我们会删掉或改写成书面语；个别中英夹杂的句子被改写成概括句（`ar-mgb2-del-digits.txt`）。
  - **阿语还没学到头**：
    - 评测：第 0.25 处（约 4 万条阿语 CE）合并 24.5–24.7，训完（约 16 万条）20.6–20.8，远替换 8.16 → 6.47 一直在降；删词 3.03 → 2.74 基本不随训练变化。
    - 训练：第二轮 S2-noctx 的 CE 全是阿语、每条只过一遍，近似没见过的数据上的损失，最后四成步数（学习率从 1.6e-6 降到下限 1e-6）仍在降，每千步均值 0.645 → 0.621 → 0.623 → 0.605。
    - 四轮阿语配额都是同一个数，终点都落在 20.6–20.8。学习率沿用 klreal（3.55e-6，余弦降到 1e-6），那是纠偏增量用的，不是为学新语种定的。
    - 所以差距里至少有一部分是阿语训练量 / 学习率不够；编码器冻结是否另设上限，现有输出分不出来。
- **12-01 第五轮（预先写定，起训前）：对话 CE 流修 scene-asr，阿语转写样本加倍往原版靠，wenetspeech_clean 换终版 v6**。两个臂（S2 / S2-noctx）同样改，各 1 节点 × 8 卡、梯度累积 2，18,545 步。
  - 改动 1，**对话 CE 流**（[ctx_kl_train.py](../../scripts/ctx_kl_train.py) `parameters.dialog_ce`）：
    - 拼法照搬任务 31 的对话流（`ft_enc_replay.py` `Dialogues`）：从仿真器训练池（`train_final4` 的 `mixed`，只用训练集说话人）抽 2 人（0.7）或 3 人（0.3），第一人先独白 3–25 秒，之后轮流每轮 1–2 句，总长 30–60 秒；答案是所有句子按时间顺序的终版文本，"language Chinese<asr_text>…"，格式与普通识别 CE 相同（`qwen3_asr.native_messages`）。
    - 用 CE 不用 KL：阶段 1 是对 11.17 做 KL；阶段 2 的老师是阶段 1，它自己就丢 166 轮（门槛 154），KL 最多拉回 166。拼接对话的标签是逐句的人工终版文本，准确。第四轮已经说明普通识别加 CE 不让中文变差。只用拼接对话，不用真实对话片段（MOSS 伪标签）。
    - 剂量：每个 rank 在 (step + rank) % 2 == 0 的步多一个对话微批，权重 1（和 CE 一样除以梯度累积），全程 18,545 × 8 / 2 = 74,180 段，是第三轮 allspk CE（16,464 条）的 4.5 倍；阶段 1 对话 KL 是 30,000 × 32 = 96 万段。
  - 改动 2，**阿语转写样本加倍**（[make_t32_r5_configs.py](../../scripts/make_t32_r5_configs.py)）：7 个 ar-train 语料的普通识别和热词行（13 行）共加 70,336 条，按各臂自己的权重分（S2-noctx 正好 2 倍，S2 约 2.04 倍），两臂总数相同、配对。阿语 TS 和"只转主讲人"的阿语背景人声 / 非语音池不加，避免给多人对话再加单人压力。依据是上面"阿语还没学到头"；用户 12-01 要求阿语尽量接近原版。学习率不变。
  - 改动 3：CE 和回放里的 wenetspeech_clean 换成 `train-punc-v1-20261102-final-v6-20261201`，`exclude_records` 用 v6 的评测隔离名单（1,323 条）；S2 纠偏用的说明录音名单（923 条）改成 v6 前缀，写在 `configs/records/`，和隔离名单没有重叠。其余 102 个来源版本都没有 `superseded_by`（用注册表核过）。
  - 配置：`configs/t32-ce-data{,-noctx}-r5.yaml`、`t32-replay-data-r5.yaml`、`train-t32-stage2{,-noctx}-r5.yaml`（CE 296,720 条 = 16 × 18,545），检查点 `checkpoints{,-noctx}-r5`。
  - 中途检查（第 4,636 步，0.25 处）：任务 31 门槛 + 阿语，停训线不变（见"完成条件"），scene-asr 和阿语只记录。
  - 终版守门同第四轮：任务 31 门槛、阿语（对原版的差距，`report-asrce/ar_vs_orig.py`，不设门槛）、ctx-v2 G1 / G2、交付 27 组 G3。
  - 要回答的：scene-asr 其他说话人丢轮能否 ≤ 154；阿语 CV + FLEURS + MGB-2 合并对原版的差距（第四轮 +4.1 个点）缩小多少；中英西普通识别、TS 和会议误报是否保持第四轮的水平。
  - 风险：对话 CE 是大剂量的中文长音频 CE，"所有人都转"可能抬高 TS 的误报（转了非目标说话人），中途检查的 v12 / 英文 TS 误报停训线会看到；训练每步变慢，估 2.3–2.6 秒一步，约 12–13 小时。
  - 冒烟（12-01 18:4x UTC，[configs/smoke-train-t32-stage2-r5.yaml](../../configs/smoke-train-t32-stage2-r5.yaml)，`attempts-smoke-r5/001`，开发机 GPU 7，S2-noctx 第五轮数据，起点和老师 = 阶段 1 第 3 万步目录，30 步 × 梯度累积 2，对话每步都出）：通过。
    - 对话样本：CPU 上先单独生成过 5 段（38–52 秒，约 150 字，`language Chinese<asr_text>…`，说话人池 26,585 人，生成 0.7 秒）。训练中对话 CE 第 1 步 0.41、第 30 步 0.20。
    - 速度：第 11–30 步单卡 1.8–2.2 秒一步（第四轮 S2-noctx 单卡冒烟 1.6 秒）；正式每两步出一次对话，估 2.2 秒一步，18,545 步约 11 小时。显存峰值 50.6 GiB。
    - 导出 checkpoint-30：309 个张量。W&B `…-noctx-r5-dialogce-smoke30-…-001` 远端 finished，`global_step` 30（`wandb-verification.json`）。
    - 冒烟自带的数据预检（单 rank）通过，wenetspeech_clean v6 的记录索引在这一步建好（1,450 万条）。
  - 正式预检 19:22 / 19:26 / 19:30 UTC 通过（`data-preflight-t32-{ce,ce-noctx,replay}-r5.json`，16 卡、batch 1）：wenetspeech_clean v6 加载 14,479,556 条 = 14,480,879 − 隔离名单 1,323；纠偏说明录音 923 条全部加载；S2-noctx 的 MGB-2 普通识别配额 5,948 → 11,896。
  - 启动（[launch_t32_allspk.sh](../../scripts/launch_t32_allspk.sh) `s2r5` / `noctxr5`，日志 `task32-stage2/launch-{s2,noctx}r5.log`）：19:30:56 提交，S2 `pt-el4wmplh`（`attempts/006`）、S2-noctx `pt-7g1pzkqf`（`attempts-noctx/005`），各 1 节点，放行脚本 19:31 放行。19:4x 两臂开训，2.0–2.2 秒一步，估 12-02 06:40 UTC 前后训完；中途检查（checkpoint-4636）第 3,936 步排队，终版守门第 17,745 步排队。
  - W&B 两个 run（`…-r5-dialogce-ar2x-wsv6-18545steps-8gpux2acc-codev5-{006,005}`）远端 running，`global_step`、`train/loss`、`train/ce_asr`、`train/replay_kl` 在上传（19:5x 核验，S2-noctx 已到第 100 步）。记录器只传固定的键，`ce_dialog` 和 `replay_kl_decision` 一样只在本地 `artifacts/training/logging.jsonl`（每 10 步 40 个对话批次，符合 8 卡 × 每两步一次）。日志里的 `loss` 是 CE + KL，不含对话 CE。
- **12-02 02:00 UTC 第五轮中途检查（第 4,636 步，0.25 处）：没碰任何停训线，两臂继续训；scene-asr 丢说话人基本消失**。记录 `/workspace/data/ae-runs/ts-overlap-t32-{s2,noctx}r5-ck4636/runs/`，汇总 `task32-stage2/report-r5/early-check-ck4636.txt`（另有 `ar-vs-orig-ck4636.txt`、`sceneasr-drops-ck4636.txt`）。

  | | S2 | S2-noctx | 停训线 | 第四轮 S2-noctx 中途（第 3,537 步） |
  |---|---:|---:|---|---:|
  | v12 字错率 / 误报 / 漏识 | 10.45 / 165 / 270 | 10.39 / 235 / 229 | 误报 > 413 | — |
  | 英文 TS 字错率 / 误报 / 漏识 | 13.12 / 479 / 328 | 12.99 / 587 / 277 | 误报 > 788 | — |
  | 中文普通识别 | 4.34 | 4.31 | > 4.70 | 4.17 |
  | 英文普通识别 | 7.97 | 8.59 | 只记录 | 8.02 |
  | 语种标签 中 / 英 / 西 | 99.90 / 99.24 / 99.66 | 99.89 / 99.19 / 99.54 | < 98.97 / 98.47 | 99.92 / 98.94 / 99.69 |
  | ar-asr-test 判成阿语 | 99.6% | 99.7% | < 50% | — |

  - 只记录：scene-asr 其他说话人丢掉的轮次 5 / 8（阶段 1 第 3 万步 166、11.17 140、门槛 ≤ 154；第四轮终版 235 / 279），"一人基本丢掉"的对话 59 → 4 / 4，对阶段 1 −161 [−197, −129] / −158 [−192, −127]。对话 CE 流直接修住了丢轮，终版守门再确认。
  - 只记录：阿语 CV + FLEURS + MGB-2 合并 23.54 / 23.25，原版 16.55（第四轮同在 0.25 处 24.5–24.7，终版 20.66 / 20.69）。
  - 要盯的：S2-noctx 英文普通识别 8.59，比 S2（7.97）和第四轮中途（8.02）高，几乎全在 GigaSpeech（10.16 对 9.37），空输出 282 条（S2 29 条）。终版门槛是 ≤ 8.23；不是停训条件，终版守门时查空输出落在哪类句子上。
  - 训练进度（02:03 UTC）：S2 第 9,730 步、2.03 秒一步，S2-noctx 第 10,710 步、2.17 秒一步，都约 07:00 UTC 训完；终版守门已在第 17,745 步排队。
- **12-02 03:xx UTC 中途检查补充：GigaSpeech 没有识别变差，S2-noctx 多出来的错全是"判成没人说话"**（只用已有输出；脚本和结果在 `task32-stage2/report-r5/gigaspeech-*`、`gs_*.py`，第 6 版打分）。
  - 把 GigaSpeech 有人声的句子的词错率拆成三份（每百词）：

    | | 合计 | 判成没人说话（空输出） | 标成别的语种 | 其余（正常转写里的错） |
    |---|---:|---:|---:|---:|
    | 11.17 | 9.52 | 0.59（170 句） | 0.05（73） | 8.88 |
    | S2 第四轮终版 | 9.58 | 0.53（138） | 0.17（173） | 8.88 |
    | S2-noctx 第四轮终版 | 9.63 | 0.53（219） | 0.18（193） | 8.92 |
    | S2 第五轮中途 | 9.37 | 0.07（29） | 0.31（211） | 8.99 |
    | S2-noctx 第五轮中途 | 10.16 | **1.18（282）** | 0.18（200） | 8.80 |

  - 正常转写部分各次都在 8.80–8.99，没有变差。S2-noctx 第五轮中途比 11.17 多的 0.64 个点，0.59 来自空输出。
  - 空输出的 282 句是清楚的人声：S2 同一检查点转写这些句子词错率 20.6%，只有 26 句也是空。248 句来自 YouTube（全集 59% 是 YouTube），集中在体育解说（橄榄球、世界杯）、装修、汽车、园艺、美妆视频，中位时长 6.0 秒，不是短句。其中 116 句 11.17 也判成没人说话，是 11.17 就有的弱点。
  - 这个判断在阶段 2 各检查点之间来回摆：第二到第五轮空输出 29–282 句，两个臂谁多没有固定方向。同时还有此消彼长：空输出最多的这次，在无人声片段上输出文字也最少（1,346，S2 1,516，11.17 1,314），是"有没有人说话"的整体门槛在移动。
  - 可能的原因（未验证）：CE 流里有大量目标为空的普通识别样本（MUSAN 噪声和音乐、16–24 人的背景人声，各 1,646 权重），人声叠在观众声或音乐上的片段落在边界上；阶段 2 直接用 CE 训 LLM，比阶段 1 只训编码器更容易挪动这个门槛。
  - 另一个小问题：短的英文句子被标成阿语（11.17 0 句，阶段 2 各次 57–420 句，第五轮约 140 句，常输出"أنا عايز"这类埃及口语），只占 0.1–0.3 个点，播客和 YouTube 各半，语种标签门槛仍过。
  - 处理：不改在跑的训练。终版守门如果 S2-noctx 英文普通识别仍超 8.23 且超出部分来自空输出，按未达标记录，再定修法。和刷榜线说的 GigaSpeech 差距（Musci 只在测试集上更好）不是一回事。
- **12-02 03:4x UTC GigaSpeech 空输出：用户听审否定了"背景音乐 / 观众声"的猜测；和空输出相关的是"说话之间几乎没有安静的空隙"，主要是某些视频整体如此**（用户主动要求听审；页面、答案和答案表在 `task32-stage2/report-r5/listen-gigaspeech-none/`，特征脚本 `gs_level.py`、`gs_spectrum.py`）。
  - 盲听 24 段 YouTube 片段（S2-noctx 第五轮中途判成没人说话的 12 段 + 正常转写的 12 段，3–12 秒，打乱）：有音乐 / 观众声的分别是 4 / 12 和 3 / 12（Fisher p = 1.0），两组都没有一段被选成"主讲人本身就听不清"。空输出的片段大多是干净、听得清的人声。
  - 音量也不是原因：YouTube 空输出片段的 RMS 中位 −23.9 dBFS，正常转写 −23.5。
  - 区分得开的是帧能量的起伏（20 ms 帧能量 90 分位 − 10 分位）：空输出中位 14.2 dB，正常转写 24.1 dB（AUC 0.77），也就是词与词之间能量不掉下去（连续说话、动态压缩、底噪或混响填满了停顿）。按起伏分档的空输出率：< 12 dB 12.5%，12–16 dB 3.9%，16–20 dB 1.9%，20–25 dB 1.2%，≥ 25 dB 0.7%。听审里被判"没有其他声音"的空输出片段起伏也低（9.6–15.0 dB 的 4 段）。
  - 但同一个视频里，空输出片段只比正常片段低 1.3 dB（46 个视频里 30 个更低）：这主要是"哪些视频"的属性；在这些视频里具体哪几句翻成空输出，接近检查点之间的随机摆动（第二到第五轮 29–282 句）。
  - 可能的机制（未验证）：训练里目标为空的样本（MUSAN 噪声和音乐、16–24 人背景人声）都是没有停顿的连续声音，模型可能把"没有安静空隙"当成"不是有人在对我说话"的线索之一。11.17 也有这个弱点（170 句空输出，其中 116 句与这次重合）。
  - 结论不变：问题在"有没有人说话"的判断，不在识别。不改在跑的训练；终版守门如果 S2-noctx 英文普通识别仍因空输出超 8.23，再按这个方向定修法。
- **12-02 07:4x UTC GigaSpeech 空输出原因核实（只读，不训练）：偏向"判成没人说话"的是英文这一侧——训练里低起伏的英文音频大多目标为空，中文正相反；修法定为下一轮 CE 加一行"低起伏的 GigaSpeech 英文句子"，不动空目标池**（用户要求能推进的先推进；脚本 `task32-stage2/report-r5/gs_train_spread.py`、`eval_spread.py`、`gs_train_scan.py`、`gs_lowspread_list.py`，结果在 `report-r5/train-spread/`）。
  - 指标同上一条：帧能量起伏 = 32 ms 帧能量的 90 分位 − 10 分位（上一条写成 20 ms，是笔误）。上一条猜的"目标为空的样本都没有停顿"对了一半，但不是全部原因。
  - 训练样本用训练数据管线本身生成（第五轮 S2-noctx 的 CE 配置，同样的加噪、混响、电平），20 个来源各 400 条：

    | 训练样本 | 起伏 12 dB 以下 |
    |---|---|
    | 目标为空：噪声 / 音乐 / 路噪、背景人声（中英、阿语、西语）、远场人声（中、英） | 69–99.5% |
    | 英文普通识别：GigaSpeech、common_voice_en、LibriSpeech、FLEURS | 4.5–13.8% |
    | 中文 wenetspeech / aishell2 | 28.0% / 7.5% |
    | 阿语 mgb2 / yodas_ar | 12.5% / 24.8% |
    | 人声叠背景人声（有字；中、英、西、阿） | 37–47% |
    | 远场人声（有字；中 / 英） | 82% / 73% |

  - 所以"模型没见过低起伏的有字音频"不成立。但按语言拆（CE 权重 × 12 dB 以下比例）：英文有字约 970，英文或不分语言的空目标约 3,440（噪声音乐 1,140、中英背景人声 1,600、英文远场 710），约 1 : 3.6；中文只算测过的 4 个来源，有字就有约 3,230（wenetspeech 2,050）。英文远场池本身空 : 有字 = 823 : 110（记录数 5,609 : 554）。
  - 测试集同样分档（S2-noctx 第五轮中途；GigaSpeech 抽 3,244 条有人声句 + 全部 281 条空输出，WenetSpeech test_net 抽 3,020 条 + 全部空输出，按抽样比例放大到全集）：

    | 起伏 | GigaSpeech 判空率 | WenetSpeech test_net 判空率 |
    |---|---|---|
    | < 8 dB | 26.4% | 2.43% |
    | 8–12 dB | 12.0% | 0.26% |
    | 12–16 dB | 2.96% | 0.05% |
    | 16–20 dB | 1.57% | 0 |
    | 20–25 dB | 0.95% | 0 |
    | ≥ 25 dB | 0.41% | 0.01% |

    WenetSpeech test_net 起伏 12 dB 以下的句子反而更多（12.4% 对 5.9%），却几乎不判空：偏向在英文这一侧，不是这类音频本身难。这是相关证据，因果要下一轮守门确认。另：四川话 test_hard 也有 4–5.5% 判空，不在本条范围。
  - 修法（下一轮，CE 只加一行；不动空目标池，它们管着无人声上的乱输出）：
    - 名单：从 GigaSpeech train 随机扫 1,167,183 条原始音频（起伏 12 / 16 dB 以下：YouTube 3.3% / 8.5%，播客 1.0% / 3.6%，有声书 0.1% / 0.3%），保留 YouTube 和播客里起伏 < 16 dB（测试集空输出 57% 在这一段）、≥ 2 秒、≥ 3 个词的句子：29,674 句，8,196 个视频，37.6 小时，中位 3.7 秒。名单 `configs/records/include-lowspread-gigaspeech@train-punc-v1-20261102-final-v1-20261120-train.txt`（2.4 MB，和其他大名单一样不入 git；可由上面两个脚本和 `report-r5/train-spread/gigaspeech-train-scan*.jsonl` 重建）。
    - 已用训练管线核对：`include_records` 读到 29,674 条；抽 800 条加噪后 54.1% 在 12 dB 以下，目标都是 `language English<asr_text>…`。
    - 权重 4,600（CE 的 1.5%）= (3,440 − 970) / 0.54：让 12 dB 以下英文有字和英文或不分语言的空目标大致持平。
    - 风险：GigaSpeech 5,446 段无人声上的输出可能变多（两头都算进词错率）；英文普通识别里 GigaSpeech 风格的份额变大。
  - 验证（用现有守门，不加实验）：英文普通识别 ≤ 8.23；GigaSpeech 有人声句空输出 ≤ 11.17 的 170 句；无人声段输出不高于 11.17 的 1,314 加小余量；中文、TS、会议误报照旧。
  - 何时上：第五轮终版守门出来后，和场景识别丢说话人、阿语差距的处理合进同一轮，不单独为这一项开训练。
- **12-02 12:xx UTC 第五轮终版守门：两个臂都不能交付——英文普通识别（8.31 / 8.43 > 8.23）和 AliMeeting 会议误报（5.14 / 4.75 > 4.19）没过；scene-asr 丢说话人修好了（9 / 10），阿语差距从 +4.1 缩到 +2.7，G1 成立**。记录 `/workspace/data/ae-runs/ts-overlap-t32-{s2,noctx}r5-s18545/runs/`（S2 44 个，少了 ts-asr-benchmark-ar v2 和 asr-babble-bench-ar 两项并列报告；S2-noctx 46 个），报告 `task32-stage2/report-r5/`（`plainasr-vs-1117.txt`、`lang-tags-final.txt`、`ts-final.txt`、`v12-overlap-final.txt`、`meeting-final.*`、`sceneasr-drops-final.txt`、`g12-final.txt`、`ar-vs-orig-final.txt`、`ar-nodigit-gap-final.txt`、`en-decompose-final.txt`、`gigaspeech-decompose-final.txt`），G3 全表 [g3-r5/g3.md](g3-r5/g3.md)。命令同第四轮（运行号逐项按 data_config 对应）。

  | | 11.17 | S2 第五轮 | S2-noctx 第五轮 | 门槛 |
  |---|---:|---:|---:|---|
  | 中文普通识别 | 4.34 | 4.20 | 4.13 | ≤ 4.43 |
  | 英文普通识别 | 8.07 | **8.31** | **8.43** | ≤ 8.23 |
  | 西语普通识别 | 5.26 | 5.32 | 5.355 | ≤ 5.36 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.47 / 99.83 | 99.89 / 98.78 / 99.71 | 99.90 / 98.50 / 99.77 | ≥ 98.97 / 98.47 / 98.83 |
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.38 / 202 / 238 | 10.40 / 209 / 252 | ≤ 12.84 / 371 / 369 |
  | v12 重叠 ≥ 0.9 对 11.17 | — | −4.56 [−5.22, −3.93] | −4.47 [−5.17, −3.79] | 上限 < 0 且 ≤ −3.55 |
  | 英文 TS 字错率 / 误报 / 漏识 | 13.60 / 657 / 370 | 12.99 / 578 / 316 | 12.94 / 510 / 382 | 误报 ≤ 670 |
  | 西语 TS 字错率 / 误报 / 漏识 | 27.30 / 207 / 268 | 25.46 / 124 / 197 | 25.20 / 152 / 197 | ≤ 27.85 / 211 |
  | 客户 TS | 18.75 / 0 / 1 | 18.75 / 0 / 1 | 17.71 / 0 / 1 | 不差于 11.17 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 3.80 / 7.13 / 6.92 | 2.26 / **5.14** / 7.22 | 2.09 / **4.75** / 7.40 | ≤ 2.57 / 4.19 / 7.42 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 5.74 / 5.21 / 3.96 | 8.48 / 6.21 / 2.92 | 8.67 / 6.64 / 2.62 | ≤ 10.10 / 7.34 / 4.36 |
  | scene-asr 其他说话人丢掉的轮次 | 140 | **9** | **10** | ≤ 154 |
  | 阿语标签（ar-asr-test） | 0.6% | 99.7% | 99.6% | ≥ 93% |
  | 阿语 CV+FLEURS+MGB-2 对原版（16.55） | — | 19.22，×1.16，+2.66 [+2.39, +2.94] | 19.24，+2.69 [+2.40, +2.98] | 不设门槛（第四轮 +4.11 / +4.14） |
  | G1 / G2（S2 − S2-noctx） | — | +1.37 [+0.48, +2.26] / +1.06 [0.00, +2.11] | | G1 下限 > 0；G2 不显著变差 |

  - 对 11.17 配对：中文 −0.05 / −0.09，英文 +0.30 / +0.38，西语 +0.06 / +0.10（`plainasr-vs-1117.txt`，按全部英文来源）。阿语去掉"多写数字"的句子后差距 +2.16 / +2.21。
  - **英文没过，原因是英文被判成阿语，不是空输出**（`en-decompose-final.txt`）。GigaSpeech 有人声句：空输出 125 / 113 句（11.17 是 170），正常转写部分 8.85 / 8.81（11.17 8.88），都没变差；判成别的语种 358 / 461 句（阿语 307 / 392；11.17 阿语 0，第四轮 108 / 138），贡献 +0.34 / +0.57 个点，输出是整句阿语译文。common_voice_en 正常转写部分从第四轮起就高 0.35（6.95 → 7.30），不在门槛口径里。
    - 判成阿语的比例几乎全看句长（S2 / S2-noctx）：< 1.5 秒 9.3% / 11.1%，1.5–3 秒 2.7% / 3.4%，3–6 秒 0.7% / 1.0%，> 6 秒 0.15% / 0.35%。第一轮那种"英文语音配阿语字幕"的数据污染和句长无关；这次是短句上证据不足、先验被拉偏。
    - 先验：CE 里阿语普通识别（含热词）对英文普通识别的权重比从第四轮的 10.9 倍翻到 21.9 倍（阿语 70,335 → 140,671，英文都是 6,432，占 CE 2.2%）。
    - 前几条的 GigaSpeech 空输出在终版自己回落（282 → 113），证实是检查点间的摆动；而这一轮"有没有人说话"整体往"输出"偏（下一条），补"低起伏英文正样本"会同向再推，**这一行不上**，名单留着。
  - **会议误报：这一轮整体往"输出"偏**。对阶段 1 配对（`meeting-final.json` 的 `vs_s30k`），三个会议集误报都升、漏识都降：S2-noctx 误报 AISHELL-4 +0.25 [+0.11, +0.39]、AliMeeting +0.45 [+0.07, +0.81]、RAMC +0.57 [+0.22, +0.97]，S2 +0.42 / +0.84 / +0.38；漏识 −0.27 到 −0.72。GigaSpeech 无人声片段上的输出 1,314 → 1,528 / 1,793 段，方向相同。两个臂对第四轮方向不一致（S2-noctx AliMeeting 3.89 → 4.75，S2 5.30 → 5.14），原因还没定位。AliMeeting 门槛 4.19 低于阶段 1 自己的 4.30，各轮在 3.89–5.30 之间。
  - **G3（S2 对 S2-noctx）：回退 3 项**：customer-asr +2.04 [+0.28, +4.40]、customer-hotwords +1.62 [+0.29, +3.15]、badcase +8.33 [+3.89, +13.33]（60 条）；三组共有的主要是同一个警务词"e警保"，S2 写成"易景保 / 易警保"。英文 TS 误报 +0.70 / 漏识 −0.50 为门槛移动。第四轮那 6 项误报类回退这次没有复现。
- **12-02 15:xx UTC 第六轮（预先写定）**。用户 12-02："希望下一版尽快有一个可交付版"；"这一版的中英输出是符合书写规范的，即你要用上清洗好的数据，不要出现现在线上的那些带空格的英文"。
  - **书写规范现状**（`task32-stage2/report-r6/`，asrfull 中文各集的输出，用规范自己的函数判：规则 7 空格 = `build_v2.rule5`，规则 5 字母连写 = `zhen_fix.fix`，规则 9 数字 = `zh_numbers.convert`，函数改得动就算不合规；`zh_norms.py` → `zh-norms-asrfull.txt`）：

    | | 11.17（线上） | 阶段 1 | S2 第五轮 | S2-noctx 第五轮 |
    |---|---:|---:|---:|---:|
    | 中英混说输出里汉字和英文之间有空格 | 20.6%（1,296 / 6,287） | 20.3% | 7.5% | 7.7% |
    | 字母分开写（D P C） | 168 句 | 182 | 98 | 117 |
    | 该写阿拉伯数字却写汉字数字（占中文输出） | 6.27% | 6.26% | 5.01% | 4.65% |

  - **训练数据是干净的**：第五轮 CE 按训练管线实际渲染，每个非阿语来源 300 条，中英混说 340 条，汉字和英文之间有空格的 0 条（`ce-s2r5-spacing.txt`；分开的大写字母只在纯英文句里）。不是终版的只有 TALCS（没有终版），它的训练文本 15.4 万条中英混说里有空格的 91 条（0.1%）。其余中英来源都是 `superseded_by` 链的最后一版（`check_finals.py` → `finals-r5.txt`）。
  - **空格和汉字数字来自回放 KL 的老师**：阶段 2 的回放流只有 KL(阶段 1 ‖ 学生)、全词表，阶段 1 本身就是 20% 加空格、6.3% 汉字数字，KL 把学生往这个习惯上拉，CE 只能拉回一部分。核对（`teacher_space_mass.py` → `teacher-space-mass.log`，回放流里 TALCS / wenetspeech / emilia2_mix / 警务 111 条样本、287 处汉字和英文交界，喂干净标签）：交界处给"空格开头的 token"的概率，阶段 1 平均 4.0%（8.0% 的交界超过 0.1，2.8% 超过 0.5），第五轮学生 2.8–3.2%。
  - **改动 1（规范）**：`ctx_kl_train.py` 新参数 `kl_teacher_text_rules: true`。回放 KL 之前，把老师的分布按规范改一下再归一：只在含汉字的转写里、只在标签 token 起头的位置；(a) 标签这里没有空格、而空格会违反规则 7（前后是汉字或全角符号）或规则 5（单个大写字母后接大写字母）时，去掉老师"空格开头"的 token；(b) 标签以阿拉伯数字开头（规则 9 写成数字的数）时，去掉老师"汉字数字开头"的 token；(c) 标签以汉字数字开头（规则 9 保留汉字的，如"三四个""第一次"）时，去掉"阿拉伯数字开头"的 token。老师其余的分布不动，CE 不变。每 10 步记 `text_rule_{space,numeral,digit}_{positions,teacher_mass,over_5pct}`（本地 `logging.jsonl`）。
    - 静态核对（`check_space_rule.py` → `check-space-rule.txt`）：回放 300 条渲染样本里 118 处汉字和英文交界全部命中，命中位置的标签本身带空格的 0 处；手写例句（"我在Google工作，用PPT""他有10个苹果，第一次""三四个人""百分之五十""再来看Mate40 Pro"、纯英文、阿语）逐 token 看过，纯英文和阿语不动，英文词之间、英文和数字之间的空格不动。
  - **改动 2（英文）**：英文普通识别 6 个 CE 来源的权重各乘 2（6,432 → 12,864：gigaspeech、common_voice_en、librispeech、fleurs_en、babble 英文、远场英文有字），把阿语 / 英文比从 21.9 倍拉回约 10.9 倍（第四轮）。不加 GigaSpeech 低起伏那一行（见上条）。
  - 其余同第五轮（对话 CE、阿语 ×2、wenetspeech v6、回放流 `t32-replay-data-r5.yaml`）。CE 共 303,152 条 = 16 × 18,947 步，一轮一个 epoch。配置 `configs/train-t32-stage2{,-noctx}-r6.yaml`、`t32-ce-data{,-noctx}-r6.yaml`，由 [make_t32_r6_configs.py](../../scripts/make_t32_r6_configs.py) 生成。两个臂同时跑，各 1 节点，约 11–12 小时。
  - **判定**：任务 31 全部门槛、阿语对原版（不设门槛）、G1 / G2 / G3 同第五轮，判最后一个 checkpoint。新增"书写规范"一项，在 asrfull 中文输出上用上面同一个脚本算：汉字和英文之间有空格 ≤ 2% 的中英混说输出、该写数字写成汉字 ≤ 2% 的中文输出（第五轮 7.5% / 5.0%）。中途检查（checkpoint-4737）的停训线同第五轮，书写规范只记录。
  - **AliMeeting 会议误报（门槛 4.19）这一轮不改**：阶段 2 已有的 16 个 checkpoint 在 3.60–6.26 之间（同一次训练里 0.25 处和最后能差 1.7 个点：S2 第四轮 3.60 → 5.33，S2-noctx 第四轮 5.65 → 3.92），只有 3 个 ≤ 4.19；n = 3,113 条时抽样标准差约 0.37 个点，摆动比它大，是检查点间的在场判断阈值在摆。阶段 1 自己 4.30，线上 11.17 是 7.13。没有找到能稳定压低它的改法（加判断项 KL 在纠偏线后续 2 更差），门槛是否改成"对阶段 1 不显著变差"或"不差于 11.17"要用户定。
  - 冒烟（12-02 15:52–16:14 UTC，[configs/smoke-train-t32-stage2-r6.yaml](../../configs/smoke-train-t32-stage2-r6.yaml)，`attempts-smoke-r6/003`，开发机 GPU 7，S2-noctx 第六轮数据，30 步 × 梯度累积 2）：通过。001 / 002 没进训练就停了（GPU 7 当时被数据线的识别任务占着；002 之后又把数字规则并进代码）。
    - 修正在起作用（本地 `logging.jsonl`；W&B 的记录器只传白名单里的键，这几项不上传）：第 4–30 步，空格规则每 10 步约 1,400–2,600 个位置，老师在这些位置给空格的概率平均 0.02–0.07%；**数字规则：标签写阿拉伯数字的 118 个位置，老师平均把 27–38% 的概率给了汉字数字**（46 个位置超过 5%），线上和阶段 1 爱写汉字数字主要就是从这里来的；标签写汉字数字的位置，老师给阿拉伯数字的概率不到 1%。
    - 回放 KL 起步 0.04–0.08（第五轮冒烟 0.0001–0.0006），多出来的就是这些被改掉的位置；梯度范数 29–62，和第五轮冒烟（22–60）同量级（都裁到 1）。
    - 速度第 21–30 步单卡 2.0 秒一步（第五轮冒烟 1.8–2.2），显存峰值 50.6 GiB。导出 checkpoint-30：309 个张量。W&B `…-noctx-r6-en2x-kltextrules-smoke30-…-003` 远端 finished，`global_step` 30（`wandb-verification.json`）。
  - 正式预检 15:52 / 15:57 UTC 通过（`data-preflight-t32-ce{,-noctx}-r6.json`，16 卡、batch 1）；回放流沿用第五轮的预检。
  - 启动（[launch_t32_allspk.sh](../../scripts/launch_t32_allspk.sh) `s2r6` / `noctxr6`，日志 `task32-stage2/launch-{s2,noctx}r6.log`）：16:20 UTC 提交，S2 `pt-sws61qi0`（`attempts/007`）、S2-noctx `pt-o9o9j4re`（`attempts-noctx/006`），各 1 节点，放行脚本 16:20 放行。16:3x 两臂开训，第 11–20 步 2.04–2.06 秒一步，估 12-03 03:20 UTC 前后训完。W&B 两个 run 16:36 UTC 远端 running、`global_step` 20、`train/ce_asr` / `train/replay_kl` 在更新。中途检查（checkpoint-4737）第 4,037 步排队（约 18:50 UTC），终版守门第 18,147 步排队。
  - 训完要做：同第五轮的终版分析（命令同第四轮），另在 asrfull 上跑 `report-r6/zh_norms.py`（书写规范两项 ≤ 2%）。
- **12-03 06:4x UTC 第六轮终版守门：书写规范达标（空格 0.3% / 0.6%，汉字数字 1.42% / 1.56%）。S2-noctx 只差 AliMeeting 会议误报（4.59 > 4.19），S2 差英文普通识别（8.60 > 8.23）。按现行门槛两个臂都不能交付；AliMeeting 门槛要用户定**。记录 `/workspace/data/ae-runs/ts-overlap-t32-{s2,noctx}r6-s18947/runs/`（S2 46 个，S2-noctx 47 个）。W&B 远端核验（06:3x UTC）：两个训练 run `finished`、`global_step` 18,947，92 个终版评测 run 全部 `finished` 且有指标。报告在 `task32-stage2/report-r6/*-final*`，命令是 `final-r6.sh`（运行号按 data_config 从第五轮映射），G3 全表 [g3-r6/g3.md](g3-r6/g3.md)。

  | | 11.17 | S2 第六轮 | S2-noctx 第六轮 | 门槛 |
  |---|---:|---:|---:|---|
  | 中文普通识别 | 4.34 | 4.31 | 4.24 | ≤ 4.43 |
  | 英文普通识别 | 8.07 | **8.60** | 8.08 | ≤ 8.23 |
  | 西语普通识别 | 5.26 | 5.324 | 5.326 | ≤ 5.36 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.47 / 99.83 | 99.93 / 98.68 / 99.71 | 99.90 / 99.22 / 99.70 | ≥ 98.97 / 98.47 / 98.83 |
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.38 / 169 / 275 | 10.38 / 227 / 227 | ≤ 12.84 / 371 / 369 |
  | v12 重叠 ≥ 0.9 对 11.17 | — | −4.54 [−5.19, −3.93] | −4.45 [−5.12, −3.86] | 上限 < 0 且 ≤ −3.55 |
  | 英文 TS 字错率 / 误报 / 漏识 | 13.60 / 657 / 370 | 13.00 / 440 / 381 | 12.91 / 641 / 287 | 误报 ≤ 670 |
  | 西语 TS 字错率 / 误报 / 漏识 | 27.30 / 207 / 268 | 25.88 / 65 / 234 | 25.27 / 203 / 178 | ≤ 27.85 / 211 |
  | 客户 TS | 18.75 / 0 / 1 | 18.75 / 0 / 1 | 17.71 / 0 / 1 | 不差于 11.17 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 3.80 / 7.13 / 6.92 | 1.87 / **4.30** / 6.90 | 2.05 / **4.59** / 7.40 | ≤ 2.57 / 4.19 / 7.42 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 5.74 / 5.21 / 3.96 | 9.07 / 6.28 / 3.36 | 9.10 / 6.62 / 2.75 | ≤ 10.10 / 7.34 / 4.36 |
  | scene-asr 其他说话人丢掉的轮次 | 140 | 11 | 14 | ≤ 154 |
  | 阿语标签（ar-asr-test） | 0.6% | 99.6% | 99.6% | ≥ 93% |
  | 阿语 CV+FLEURS+MGB-2 对原版（16.55） | — | 19.26，×1.16，+2.71 [+2.43, +2.99] | 19.11，×1.15，+2.56 [+2.28, +2.83] | 不设门槛（第五轮 +2.66 / +2.69） |
  | 书写规范：中英混说输出里有空格 / 该写数字写成汉字 | 20.6% / 6.27% | 0.3% / 1.42% | 0.6% / 1.56% | ≤ 2% / ≤ 2% |
  | G1 / G2（S2 − S2-noctx） | — | +1.79 [+0.83, +2.80] / +1.36 [+0.15, +2.57] | | G1 下限 > 0；G2 不显著变差 |
  | G3（S2 对 S2-noctx，交付 27 组） | — | **回退 7 项**：crosslingual 字错率 +3.05 [+0.50, +5.54]、漏识 +1.89；crosslingual-en +1.59 / 漏识 +2.73；crosslingual-es +2.09 / 漏识 +3.33；chime4 漏识 +2.80 [+1.97, +3.79]；门槛移动 3 对 | | 没有"显著且 > 0.5 个点"的变差 |

  - **书写规范（改动 1）起作用**（`zh-norms-final.txt`）。中途检查时已降到空格 0.8% / 1.2%、汉字数字 1.71% / 1.22%（`zh-norms-ck4737.txt`），终版是 0.3% / 0.6% 和 1.42% / 1.56%。字母分开写的有 66 / 101 句（11.17 是 168 句）。
  - **英文（改动 2）在 S2-noctx 上起作用，在 S2 上没有**（`en-decompose-final.txt`、`gigaspeech-decompose-final.txt`）。
    - S2-noctx：GigaSpeech 判成阿语的从 392 句降到 165 句，空输出 97 句（11.17 是 170 句），英文 8.43 → 8.08，标签 98.50 → 99.22。
    - S2：判成阿语的从 307 句升到 367 句，空输出从 125 句升到 183 句，英文 8.31 → 8.60。
    - 正常转写部分两个臂是 8.81 / 8.92，11.17 是 8.88，识别本身没变差。
    - 两个臂只差纠偏 5 个来源（6,225 条）。S2 两轮都比 S2-noctx 更容易把英文判成阿语或输出空，这一轮差距变大。还没分清是纠偏数据把第一个 token 推偏了，还是检查点之间的摆动。
  - **会议误报对阶段 1 的配对结果**（`meeting-final.json` 的 `vs_s30k`）：
    - S2 三个集都不显著：AISHELL-4 +0.03 [−0.10, +0.15]、AliMeeting 0.00 [−0.36, +0.27]、RAMC +0.07 [−0.36, +0.49]。AliMeeting 漏识 −0.63 [−0.86, −0.39]。
    - S2-noctx 三个集都显著变差：+0.22 [+0.06, +0.38] / +0.29 [+0.06, +0.54] / +0.57 [+0.17, +1.11]。漏识变化 −0.10 / −0.29 / −0.42。
    - AliMeeting 门槛 4.19 比阶段 1 自己的 4.30 还低。S2 和阶段 1 一模一样，也过不了这个门槛。
  - **中途检查**（checkpoint-4737，`early-check-ck4737.txt`）没有碰到停训线：中文 4.38 / 4.32，v12 误报 159 / 113，英文 TS 误报 490 / 485。
  - **结论**：没过的两项都是第一个 token 上的判断，即"有没有人说话、说哪种语言"。这一项在各轮、各臂之间来回摆：AliMeeting 误报在阶段 2 的 18 个 checkpoint 里落在 3.60–6.26，GigaSpeech 判成阿语的在第四到六轮的 6 个终版里是 108–392 句。现有证据里没有能稳定压住它的改法，再开一轮只是重抽一次。
    - S2-noctx 除 AliMeeting 外全部过线。它的 AliMeeting 误报 4.59，线上 11.17 是 7.13，阶段 1 是 4.30。
    - 如果门槛改成"不差于 11.17"，S2-noctx 第六轮就是可交付候选。代价是放弃纠偏收益：G1 +1.79 只在 S2 上有。
    - 如果改成"对阶段 1 不显著变差"，两个臂都不过：S2 卡英文，S2-noctx 卡会议误报。
    - 这个门槛由用户定。
  - G3 的 7 项回退都是 S2 漏识更多，和 S2 英文空输出偏多同一个方向。第五轮那 3 项（"e警保"）这次没有复现。这一项只关系到 S2，不影响 S2-noctx。
  - **用户决定（12-03 06:5x UTC）**：
    - AliMeeting 会议误报门槛改为"不差于线上 11.17"（7.13），原门槛是 ≤ 4.19。原话"按你的建议"。
    - 照此判定，**S2-noctx 第六轮（`checkpoints-noctx-r6/checkpoint-18947`，`attempts-noctx/006`）全部过线，是阿语交付候选**，下一阶段葡语从它接着训。纠偏这次不带。
    - 新语种都要支持热词和目标说话人识别（原话"新语种都要支持热词和ts-asr"）。


## 12-04：阿语交付候选按新门槛不再达标

- 用户 12-04 定：没有人声片段上的误输出按"不差于线上 11.17"判，普通识别和热词模式两项都要过（任务 34 README"用户 12-04 的决定"）。
- 第六轮 S2-noctx（checkpoint-18947）：普通识别 1,672 / 5,446（11.17 1,314，同栈），热词模式 48.8%（11.17 40.0%，11.17 这个数是 11-17 的旧推理栈）。两项都不过，所以它不再是交付候选。
- 多出来的输出主要是阿语短词（起点在 11.17 不输出的段上多输出 377 段，其中阿语 226、中文 100）。修法和葡语下一轮一起做，见任务 34。
- **12-04 哪一轮开始变差**（只用已有输出，GigaSpeech 空参考的空白层 4,678 段，普通识别，按输出的语种分）：

  | | 有输出 | 阿语 | 英文 | 中文 |
  |---|---:|---:|---:|---:|
  | 11.17 | 577 | 0 | 417 | 156 |
  | 阶段 1 第 3 万步 | 542 | 0 | 369 | 170 |
  | S2-noctx 第四轮 | 533 | 221 | 189 | 121 |
  | S2-noctx 第五轮 | 1,033 | 585 | 187 | 257 |
  | S2-noctx 第六轮 | 906 | 420 | 258 | 225 |

  - 第四轮和 11.17 持平（热词模式 22.8%，11.17 30.6%），第五轮翻倍。第五轮的改动是对话 CE 和阿语转写样本加倍；多出的 500 段里阿语 +364、中文 +136。
  - 阿语输出多是感叹词和语气词："الله."（第六轮 77 段）、"ه"（37）、"آه"、"ههه"；中文是"哈哈哈""呵呵""嗯"。和葡语一样，指向训练文本里只有一个引擎核对过的短句和整行笑声，按 [empty-audio.md](../../../../docs/guides/empty-audio.md) 清理阿语数据是对症的改法（未验证）。
  - 第四轮没过的是 scene-asr 丢说话人（279，11.17 140），第五轮加对话 CE 修好了它（第六轮 14）。

## 第七轮：阿语交付轮（12-04 预先写定，起训前）

- **用户 12-04**："优化阿语交付线，这条线最近要开始交付；其他语种的支持是长线推进的；你最近就要交付一个更优，支持更多语种的版本"。现有 checkpoint 没有一个全面不差于 11.17：第六轮差"没人说话时的误输出"，第四轮差 scene-asr 丢说话人。这一轮的目标是一个阿语可用、各项门槛都不差于 11.17 的交付版本。葡语（任务 34）和其他语种放在交付之后，不在这一轮里。
- **做法**：第六轮 S2-noctx 的配方原样重训（同一起点、老师、学习率、数据流、配额），只把训练数据按 [empty-audio.md](../../../../docs/guides/empty-audio.md) 改对。依据是上面"哪一轮开始变差"：多出来的输出是阿语感叹词和中文笑声，和训练文本里只核对过一个引擎的短句、整行笑声对得上。第六轮其他门槛都已过，所以只改这一处，结果能直接归因。
- **数据改动**（[make_t32_r7_configs.py](../../scripts/make_t32_r7_configs.py)）：
  1. 阿语普通识别和热词行排除：清洗时没有任何引擎核对就放行的"太短"行，以及整行笑声、整行事件词（[t32_ar_empty_audio_exclude.py](../../scripts/t32_ar_empty_audio_exclude.py)）。emilia2 547,594 行（5.3%）、masc 28,641、opendatalab 4,125、yodas 1,744、mgb2 117（其中 92 行是"الله"）。common_voice_ar 不排（CV 有听众投票核对，和葡语同样处理），fleurs_ar 没有这类行。阿语 TS 场景池里目标是这些行的记录也排除：1spk 873 条、alt-twins 355、solo 311、handover 165、hard 125、near 7。
  2. 中文三个普通识别来源（CE 和回放）排除整行笑声：wenetspeech_clean 891、magicdata_ramc 8、aishell2 4（名单同任务 34）。
  3. 背景音乐里听得清唱词的不再当空目标：ts_nonspeech_pool v1 的 24,000 段 MUSAN 音乐，两个引擎（Qwen3-ASR-1.7B、FireRedASR2-AED）都写出 3 个词以上且彼此一致的排除；这些片段所在的文件也从 nonspeech_sources 的 musan music 里去掉（[t32_musan_lyrics_exclude.py](../../scripts/t32_musan_lyrics_exclude.py)，引擎原始输出由 amphiondata cd 跑）。结果（12-04 13:3xZ）：排除 2,191 段（9.1%，英语 2,121），涉及 660 个文件里的 232 个。其中 1,664 段两个引擎一致；另 527 段 FireRed 还没判到（它在开发机上因显存不足重试，13Z 时每小时只判约 400 段，剩 1,696 段），Qwen3 单独写出 3 个词以上就先排除——少一个空目标不会标错任何东西，所以缺的判定一律往安全的一边放。232 个文件里有 18 个只因这 527 段被去掉（门槛里若音乐类误输出有变化，可据此追溯）。12-04 16:13Z 完整结果到后复核（out/musan-music.jsonl.gz，FireRed 24,000 段全部成功）：按两个引擎的规则应排除 1,837 段，第七轮全部排除了（漏排 0）；多排的 354 段只是少了些空目标样本，不会标错任何片段，第七轮照常训练，不重开。
  4. 加"给了热词但没人说话"的样本：每个空目标 CE 行复制一份 `hotword_negative: true`，权重乘热词样本数 / 普通识别样本数，让带热词的 CE 里空目标的占比和普通识别相同，来源构成也相同。第六轮带热词的样本全都有人说话。
  - 代码快照 [code-v7](../../shared/code-v7/SNAPSHOT.md) = code-v5 + `hotword_negative` + W&B 不再能让训练失败（12-04 用户：W&B 只是记录，不能影响实验和推进）。步数按"一个 CE epoch 就是整个训练"由总样本数定：CE 总样本 309,312（第六轮 303,152，加 6 行热词空目标共 6,160），19,332 步。
  - 试跑（12-04，开发机 1 卡 30 步，故意把 W&B 代理指向不存在的端口，[smoke-train-t32-stage2-r7-wbdown.yaml](../../configs/smoke-train-t32-stage2-r7-wbdown.yaml)，音乐清单用 1 条的占位）：attempts-smoke-r7/002 跑满 30/30 步，退出码 0，状态记为 W&B 待补录；随后在开发机用记录进程从日志补录，远端 run 状态 finished、12 项指标核对一致。code-v6 的那次试跑（001）死在 W&B 启动核验，正是这次要修的问题。
  - W&B 断线时训练仍会先等 `tracking.startup_timeout`（600 秒）再开训，只是不再失败；code-v7 不为此再改。评测这边改为每组离线记录、跑完后台上传（eval_lanes.sh），按评测工具的原参数离线重放、上传后远端分组和指标一致（12-04）；门槛作业第一次走这条路就是本轮门槛，起跑后先看第一条 `exit=` 和 logs/wandb-sync.txt。
- **完成条件**（交付判定，全部对 11.17、同一推理栈、第 6 版打分）：
  - 任务 31 的门槛照旧（AliMeeting 会议误报按 12-03 用户决定为"不差于 11.17"）。
  - 没人说话时的误输出：GigaSpeech 空参考空白层，普通识别和热词模式的有输出条数都不高于 11.17（[t34_nonspeech_gate.py](../../scripts/t34_nonspeech_gate.py)，热词模式的 11.17 用 `pt-b19eme9j` 交付 27 组里同栈的 hotword-bench）。
  - 交付 27 组对 11.17 没有"显著且超过余量"的变差（[g3_compare.py](../../scripts/g3_compare.py) 的规则）。
  - 阿语：标签 ≥ 93%；对原版的差距只报告，不设门槛（12-01 用户）。
  - 书写规范两项 ≤ 2%。
- **不做**：不加葡语，不改配额和学习率，不做参数扫描。评测规范里的新类目（笑声、掌声、纯音乐、歌声）还没建好，这一轮不拿它判；建好后补测，作为交付说明的一部分。
- **风险**：排除的都是短句，可能让模型对真实的单词回答（"是""好"）更不愿输出，会表现在 chime4、短句漏识上；热词负样本可能让带热词时的漏识上升（hotword-bench 召回）。这两项都在守门里。

## 第七轮结果（12-05 07:5x UTC）：执行完成，质量未达标

- **执行**：训练 19,332 步跑完（`pt-lrj4v017`，02:43 UTC 退出码 0，`attempts-noctx/007`）。3 个门槛作业（`pt-vyrkai6m` / `pt-h6qbhvqk` / `pt-9lbwnhdk`）全部 rc=0，06:07 UTC 结束，节点随作业退出释放。
  - W&B 远端核验（07:3x UTC）：训练 run `finished`、`global_step` 19,332；46 个评测 run 全部 `finished` 且有指标。这是门槛第一次走"离线记录、跑完补传"，没有缺漏。
- **报告**：`/workspace/data/ts-overlap-20261119/task32-stage2/report-r7/`，命令 `final-r7.sh`（第六轮 `final-r6.sh` 只留 S2-noctx，运行号按 data_config 映射），交付 27 组全表 [g3-r7/g3.md](g3-r7/g3.md)。
- **判定**：两项没过。一是普通识别在没人说话的片段上的误输出（657 段，11.17 是 577 段）；二是交付 27 组对 11.17 有 5 项回退，分属 3 组。西语普通识别卡在门槛线上。按预先写定的条件，第七轮**不能交付**；要不要放宽由用户定。

  | 项 | 11.17 | 第六轮 | 第七轮 | 门槛 | |
  |---|---:|---:|---:|---|---|
  | 没人说话时有输出：普通识别（GigaSpeech 空白层 4,678 段） | 577（12.3%） | 905（19.3%） | **657（14.0%）** | ≤ 577 | 未过 |
  | 同上，热词模式（4 种热词条件共 18,700 行） | 5,713（30.6%） | 7,557（40.4%） | 1,412（7.6%） | ≤ 5,713 | 过 |
  | 中文 / 英文普通识别 | 4.34 / 8.07 | 4.24 / 8.08 | 4.28 / 8.16 | ≤ 4.43 / 8.23 | 过 |
  | 西语普通识别（未取整） | 5.2575 | 5.3258 | **5.3618**；交付 27 组里同一评测集那次 5.3696 | ≤ 5.3632（5.258 × 1.02） | 卡线：门槛那次比线少 4 个错误，另一次超线 |
  | 语种标签 中 / 英 / 西 | 99.97 / 99.47 / 99.83 | 99.90 / 99.22 / 99.70 | 99.94 / 99.13 / 99.66 | ≥ 98.97 / 98.47 / 98.83 | 过 |
  | v12 字错率 / 误报 / 漏识 | 12.76 / 344 / 357 | 10.38 / 227 / 227 | 10.43 / 203 / 261 | ≤ 12.84 / 371 / 369 | 过 |
  | v12 重叠 ≥ 0.9 对 11.17 | — | −4.45 | −4.38 [−5.09, −3.76] | 上限 < 0 且 ≤ −3.55 | 过 |
  | 英文 TS 字错率 / 误报 / 漏识 | 13.60 / 657 / 370 | 12.91 / 641 / 287 | 12.73 / 636 / 289 | 误报 ≤ 670 | 过 |
  | 西语 TS 字错率 / 误报 | 27.30 / 207 | 25.27 / 203 | 25.34 / 192 | ≤ 27.85 / 211 | 过 |
  | 客户 TS | 18.75 / 0 / 1 | 17.71 / 0 / 1 | 18.75 / 0 / 1 | 不差于 11.17 | 过 |
  | 会议误报 AISHELL-4 / AliMeeting / RAMC | 3.80 / 7.13 / 6.92 | 2.05 / 4.59 / 7.40 | 2.08 / 5.17 / 6.59 | ≤ 2.57 / 7.13 / 7.42 | 过 |
  | 会议漏识 AISHELL-4 / AliMeeting / RAMC | 5.74 / 5.21 / 3.96 | 9.10 / 6.62 / 2.75 | 8.59 / 6.30 / 3.46 | ≤ 10.10 / 7.34 / 4.36 | 过 |
  | scene-asr 其他说话人丢掉的轮次 | 140 | 14 | 20 | ≤ 154 | 过 |
  | 阿语标签（ar-asr-test） | 0.6% | 99.6% | 99.6% | ≥ 93% | 过 |
  | 阿语 CV+FLEURS+MGB-2 对原版（16.55） | — | 19.11，+2.56 | 19.09，+2.53 [+2.26, +2.81] | 不设门槛 | |
  | 书写规范：中英混说里有空格 / 该写数字写成汉字 | 20.6% / 6.27% | 0.6% / 1.56% | 0.5% / 1.47% | ≤ 2% / ≤ 2% | 过 |
  | 交付 27 组对 11.17 | — | 回退 7 项（5 组） | **回退 5 项（3 组）** | 没有"显著且超过余量"的变差 | 未过 |

- **未过 1：普通识别在没人说话的片段上仍多输出 80 段**（`nonspeech-gate-final.txt`）。
  - 和 11.17 比：两边都有输出的 524 段；第七轮新增 133 段（阿语 68、中文 52、英文 12），11.17 有而第七轮没有的 53 段。差距不是抽样波动。
  - 按输出语种：11.17 英文 417、中文 156；第七轮英文 275、中文 202、阿语 176。只要去掉阿语的 176 段，就是 481 段，低于 11.17。缺口全在"把英文环境里的非人声听成阿语"上。
  - 数据改动起了作用：第六轮的 905 段里有 254 段在第七轮不再输出，新增只有 6 段。第六轮的"الله."（77 段）已经没有了。
  - 剩下的 176 段阿语输出有 167 种不同文本，只有 40 段与清洗后保留的训练文本逐字相同（`ar_short_counts.txt`）。所以不再是"背下了某几句短句"，继续加排除清单没有证据能补上这 80 段。**目前没有已验证的改法**。
  - 中文多出的是"嗯""哈哈哈""好好好""呵呵呵呵"。中文普通识别来源里，只有 3D-Speaker 有较多行内"哈哈"（3,455 / 34,600 行），但那些是朗读聊天文本时真的念出来的，不算违反空白定义。只是线索，没有证据说明它和误输出有关。
- **未过 2：交付 27 组对 11.17 回退 3 组**（[g3-r7/g3.md](g3-r7/g3.md)）：
  - ctx-v1：字错率 7.82 → 14.35，漏识 5.29 → 11.73。全部来自带注册音的合成 TS 子集（1,532 条）：模型判"目标不在"的从 11.23% 升到 24.87%（第六轮 22.06%）。普通识别子集和真实挖掘子集没变（2.53 → 2.64、5.29 → 5.29）。
  - first-other：字错率 20.11 → 22.72，误报 2.61 → 4.32。
  - asr-benchmark 英文误报 24.13 → 25.65，和"未过 1"是同一件事，只是把有人声的空参考段也算进去了。
  - 这两组在阶段 2 的每一轮、每个臂上都比 11.17 差：ctx-v1 在 11.28–14.35 之间，first-other 在 22.00–22.72 之间（共 14 个终版）。第七轮在两组上都是历轮最差。阶段 1 从没跑过这两组，所以问题出在阶段 1 还是阶段 2，**未知**。
- **代价**（README 第七轮"风险"里预先写的方向）：
  - 热词模式下，对"参考为空、但两个引擎都听出了词"的 768 段，给了热词列表时第七轮的输出率降到 86–89%：l20 680、l50 664、l100 658；11.17 是 744 / 752 / 754，第六轮 768。不给热词时两者相同（738 对 737）。热词负样本让模型在有热词提示时对轻声或背景人声更不愿输出。不过有参考的热词评测上召回和字错率都更好：hotword-bench 召回 87.90 → 88.85，ts-hotwords 90.00 → 94.42。
  - 漏识普遍略升（对第六轮）：中文普通识别漏识 18 → 39 句；GigaSpeech 空输出 97 → 134；v12 漏识 227 → 261；RAMC 漏识 2.75 → 3.46；chime4 字错率对 11.17 +1.74、漏识 +1.59（在 2 个点余量内）。
- **改进**：热词模式没人说话时的误输出从 30.6% 降到 7.6%，线上用户反映的问题正是这一项。交付 27 组里明显更好的有：v12（字错率 −2.38）、crosslingual（−10.10）、scene-ts 误报（−15.71）、各 TS 热词集，以及西语 TS v1 / v2（−2.05 / −2.01）。
- **更正（12-03 的判定）**：12-03 说"第六轮 S2-noctx 除 AliMeeting 外全部过线"，当时交付 27 组只比了 S2 对 S2-noctx，没有对 11.17（11.17 同栈的 27 组 12-04 才跑完）。第六轮对 11.17 的 27 组结果（12-05 补跑，[g3-r6-vs-1117/g3.md](g3-r6-vs-1117/g3.md)）：回退 7 项，按当时的门槛它其实也不能交付。
  - 两轮都有：ctx-v1 字错率 +5.19 [+4.39, +5.98] / 漏识 +5.11（第七轮 +6.53 / +6.43，更差）；first-other 字错率 +2.31 / 误报 +1.61（第七轮 +2.61 / +1.71，更差）。
  - 第七轮修掉的：asr-benchmark 英文误报 +6.56 → +1.52；babble4 误报 +0.93 → 已不显著（−0.68，更好）；babble-es 误报 +1.00 → 0.00。

## 12-05：第七轮按现状交付，回退项开始白盒分析

- **用户 12-05**："可以交付，按照 flow 的流程来"；"对已有的问题，同步开始做调研和白盒分析，思考方案"。

### 交付（执行完成）

- **交付包** `cos://amphion-delivery-1373259071/AmphionASR-1.7B/releases/20261205/amphionasr-1.7b-v3-ar-r7-candidate/`（本地 `/workspace/data/packages/amphionasr-1.7b-v3-ar-r7-candidate/`）：35 个文件、4,832,030,883 字节；`model/model.safetensors` SHA256 `92627e54…c5d0`（远端按字节重算一致），`SHA256SUMS` 远端与本地逐字节相同。
  - 结构同 11.17 包，`model/` 换成 checkpoint-19332（配置、tokenizer 与 11.17 逐字节相同），`model/mtp/` 是 11.17 的 MTP（未重训）。
  - `runtime/` 取 11.17 包的（TS 提示词与训练、评测一致）；加 `output_cap.py`，`serve.sh` 默认开输出上限（评测数字都在开启时测得）。`shared/pack-mtp-cap/runtime/ts_prompt.py` 是旧提示词的副本，服务端不读它，但不能拿去当交付包的 runtime。
  - README 与 11.17 对比的一列是同栈重测（第 6 版打分），不是 11.17 交付说明里的第 3 版数字。
- **包自检**（ACP `pt-46m2tpxn`，[job_t32_r7_pkgcheck.sh](../../scripts/job_t32_r7_pkgcheck.sh)，包内 `serve.sh` 默认参数：MTP k=2、输出上限开）：v12 10.39 / 203 / 262（正式 10.42 / 204 / 264），英文 TS 12.76 / 634 / 290（12.72 / 633 / 293），西语 5.37（同），阿语全集 37.21（同），阿语 TS v1 49.93 / 291 / 348（49.87 / 290 / 345）。W&B 7 个评测 run 远端 finished、有指标。
  - MTP 接受长度：西语 2.77、中英 TS 2.58（11.17 包 2.78 / 2.71）；阿语普通识别 1.14、阿语 TS 1.56，草稿层没学过阿语。README 写明阿语为主的服务设 `AMPHION_MTP_TOKENS=0`。延迟和吞吐没测。
- **Flow「模型交付」**：`ar-r7-20261205` 修订 1，状态候选（12-05 11:59 UTC 登记）。档案由 `scratch/algo-model-releases/cards/make-spec-1205.py` → `spec-1205.json` → `tools/make_asr_card.py` 生成：37 行取自评测记录并与 README 对上，34 行只在 README（跟错人、客户集、跨语言拆分、空白层、会议），无不一致；`algo_pipeline.releases check` 通过。Flow 把它和 11.17 档案的逐项对比标"不可比（打分口径不同）"，因为 11.17 档案是第 3 版打分；同口径对比在包 README。
- 替换线上 11.17 仍由负责人和部署侧定。

### 白盒分析

文献调研 [docs/research/2026-12-05-nonspeech-hallucination-ts-rejection.md](../../../../docs/research/2026-12-05-nonspeech-hallucination-ts-rejection.md)；已有输出上的分析 [whitebox-1205/plain-asr.md](whitebox-1205/plain-asr.md)、[whitebox-1205/ts-regressions.md](whitebox-1205/ts-regressions.md)；语种概率探针 [lang_logprob_probe.py](../../scripts/lang_logprob_probe.py) / [lang_probe_report.py](../../scripts/lang_probe_report.py)，输出和报告 `/workspace/data/ts-overlap-20261119/task32-stage2/gate-r7pkg/probe/`，W&B `6m9jqa3s`。

1. **两组 TS 回退主要来自阶段 1（只训编码器），不是阿语阶段**（阶段 1 第 3 万步补测，ACP `pt-46m2tpxn`）：

   | | 11.17 | 阶段 1 第 3 万步 | 第七轮 |
   |---|---:|---:|---:|
   | ctx-v1 合成 TS 子集判"不在"（1,532 条） | 11.23% | 20.10% | 24.87% |
   | ctx-v1 字错率 / 漏识条数 | 7.82 / 172 | 11.64 / 308 | 14.35 / 381 |
   | first-other 字错率 / 误报条数 | 20.11 / 105 | 22.04 / 162 | 22.72 / 174 |
   | 跟错人：人多、目标说得少（3,252） | 4.00% | 6.64% | 6.95% |
   | 跟错人：注册相似度 <0.5（978） | 6.75% | 10.53% | 12.27% |

   - 阶段 1 的门槛（任务 31）没有这两组，所以当时没发现。
   - ctx-v1 新增判"不在"的 216 条里 201 条是 KeSpeech 的声音（30 个声音里判"不在" 22.2% → 50.0%）。请求里没有上下文文字，"补上下文格式样本"不成立。
   - first-other 新增误报 94 条里 88 条与非目标说话人的文本相近，就是跟错人。
2. **空白层的阿语输出多半是换语种**：176 段里 108 段 11.17 本来就输出英文 / 中文，68 段是新冒出的。这些段电平中位 −27.5 dBFS，有声音，不是静音。
   - 阶段 1 在空白层输出 540 段，比 11.17 少，语种分布不变；阿语在阶段 2 才出现。
   - 第七轮在 768 段"听得清、但没标注"的英文背景人声上有 84 段输出阿语（11.17 为 0，第六轮 50）；有标注的英文语音 2,000 句里 12 句（0.6%）。英文被转成阿语，不只发生在没人说话的段上。
3. **解码规则补不平空白层**：
   - 按语种位的 P(None) 设阈值，空白层降到 ≤ 576 时有标注英文漏识 15 → 34。
   - 现有置信度中间件（前 16 个 token 平均 logprob）按第七轮重标到 −1.287，空白层 576。代价是听得清的背景人声输出 736 → 697，有标注英文漏识 15 → 18（11.17 是 19）。
   - 这是运行时改动，不改模型本身；要不要用由负责人定。
4. **西语 +0.10**：41% 在阶段 1 就有；26% 来自 30 句 Common Voice 被判成阿语、输出无关阿语句；其余分散。

### 方案（按先后）

| # | 做什么 | 依据 | 代价 |
|---|---|---|---|
| 1 | 阶段 1 门槛补上 ctx-v1、first-other 和跟错人拆分 | 回退出在阶段 1，现门槛看不到 | 每次评测多约 10 分钟 |
| 2 | ~~定位阶段 1 里哪一步引入~~（已做，见下）；~~查阶段 1 的 TS 池覆盖~~（已做，见下文「12-06：方案第 2 项」：KeSpeech 本来就占阶段 1 TS 池 87%，ctx-v1 的回退是克隆声音不像本人，不是缺口音声音） | 回退随编码器训练逐步出现，不是某一处改动 | CPU 核对数据 |
| 3 | 下一轮阶段 2 加"有声音但不该出字"的负样本，阿语和中英同类一起加，目标 `language None`；同时加"听得清的英文背景人声"正样本 | 61% 是换语种，单补阿语会泄漏到中英（r6→r7 已见）；英文被转成阿语 84 / 768；文献里 Calm-Whisper 用空标签非语音数据把幻觉率 99.97% 降到 15.51%（整个 decoder 都调会伤 WER） | 一轮阶段 2 训练 |
| 4 | 阿语训练数据再做一次不强制语种的 LID 抽查，查残留英文语音 | 英文被转成阿语；yodas_ar 有先例 | CPU + 少量 GPU |
| 5 | 西语不单独开轮，随 3、4 一起看 | 一半在阶段 1，四分之一是被判成阿语 | — |
| 6 | 可选：在第七轮权重上重训 MTP（加阿语） | 只影响阿语速度（接受长度 1.14） | 8 卡，按 attempt 123 配方 |

- 文献里的"LLM 插值 / 任务向量缩放"对 TS 回退无效：阶段 1 的 LLM 就是 11.17 的，TS 回退出在编码器。对空白层可能有用，但会伤阿语，排在 3 之后。

### 阶段 1 中途点补测（12-05 12:17 UTC，ACP `pt-s0crsqd8`，[job_t32_s1_tssweep.sh](../../scripts/job_t32_s1_tssweep.sh)）

同守门栈（pack-mtp-cap、第 6 版打分、关闭复用），8 个评测 run W&B 远端 finished、有指标。跟错人用 follow_wrong.py 对 11.17 同栈 run 算。

| 阶段 1 checkpoint | ctx-v1 合成 TS 判"不在" | ctx-v1 字错率 | first-other 字错率 / 误报 | 跟错人：人多 / 相似度 <0.5 |
|---|---:|---:|---:|---:|
| 11.17（起点） | 11.23% | 7.82 | 20.11 / 105 | 4.00% / 6.75% |
| 任务 29 第 1 万步 | 12.01% | 8.03 | 25.94 / 355 | 9.04% / 13.91% |
| 任务 29 第 3 万步 | 20.17% | 11.83 | 22.18 / 165 | 6.33% / 9.92% |
| encreplay001 第 3 万步 | 16.71% | 10.47 | 21.98 / 172 | 5.47% / 8.79% |
| 任务 31 第 2 万步 | 24.80% | 13.91 | 22.90 / 180 | 7.01% / 11.35% |
| 任务 31 第 3 万步 | 20.10% | 11.64 | 22.04 / 162 | 6.64% / 10.53% |

- **两组回退不是任务 31 的某一处改动带来的，而是整个阶段 1 编码器训练都有。**
  - ctx-v1 判"不在"随训练步数逐步升高：任务 29 第 1 万步还和 11.17 一样，到第 3 万步 20%。三种配方都在 17–25%。
  - 跟错人在训练早期最差（任务 29 第 1 万步 9.04%），之后回落，但没有一个点回到 11.17 的 4.00%。
  - encreplay001 两项都最轻。
- 推测：编码器在训练里没见过的声音上漂移了，比如 ctx-v1 的 KeSpeech 口音声音、TTS 克隆的目标音，这类声音在 TS 判定时掉到线下。待查阶段 1 的 TS 池覆盖（方案第 2 项）。
- 对修法的含义：修在阶段 1。可选的做法有两种：
  - 编码器训练里加这类声音的 TS 样本；
  - 在 TS 判定上对 11.17 做约束。
  
  阶段 2 怎么调都补不回阶段 1 带来的约三分之二。

## 12-06：方案第 2 项——ctx-v1 合成 TS 回退是"克隆声音不像本人"，不是缺 KeSpeech 声音

**结论**：ctx-v1 合成 TS 子集的回退，不能靠给阶段 1 补 KeSpeech 声音来修。上一节"阶段 1 只把 KeSpeech 当普通识别回放"的说法不对，"编码器没见过这类声音"的推测也不成立：

1. KeSpeech 本来就是阶段 1 TS 仿真流的主体：`tse_data.py` `train_final4` 的 phone 池里有 KeSpeech，按 `speaker-embeddings.npz` 统计，26,585 个训练说话人中 23,101 个（87%）来自 KeSpeech。ctx-v1 的 30 个 KeSpeech 声音不在训练集里（0/30），这和其他测试集一样。
2. 真正和训练不同的，是混合音用的是 Qwen3-TTS 克隆的声音。用评测集同款说话人模型（ECAPA-TDNN512-LM）算"真实注册音 vs 克隆混合音"的相似度（[scripts/ctxv1_clone_similarity.py](../../scripts/ctxv1_clone_similarity.py)，全文 [whitebox-1205/ctxv1-clone-sim.md](whitebox-1205/ctxv1-clone-sim.md)）：
   - KeSpeech 的克隆和注册音余弦中位只有 0.61（p10 0.45），AISHELL-3 是 0.72。
   - 阶段 1 的硬负样本（不同人、声音相近，模型要输出空）余弦是 0.48 / 0.56 / 0.64（p10 / 中位 / p90）。按说话人模型，KeSpeech 的克隆和"另一个声音相近的人"分不开；1,532 条里 29% 落在硬负样本的 p10–p90 区间。
   - 测法：注册音先去掉 ≥10 毫秒的全 0 段再算嵌入。这个说话人模型对补零很敏感：一段音频后面补 5 秒全 0，和原段的余弦就从 1.0 掉到 −0.03。ctx-v1 有 23 个注册音含超过 0.1 秒的全 0 段。第一版没去掉，第七轮在 ≥0.7 档的数据报成了 2.7%，下表是更正后的。
3. 每个模型判"不在"的比例都随相似度单调变化，11.17 也一样；阶段 1 改变的是 0.5–0.7 这一段的判定：

   | 余弦 | 条数 | 11.17 | 任务 29 第 1 万步 | 任务 29 第 3 万步 | encreplay 第 3 万步 | 任务 31 第 3 万步 | 第七轮 |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | < 0.5 | 126 | 59.5% | 59.5% | 69.8% | 65.1% | 72.2% | 77.8% |
   | 0.5–0.6 | 238 | 24.8% | 25.6% | 39.5% | 31.5% | 40.8% | 47.5% |
   | 0.6–0.7 | 547 | 6.8% | 7.3% | 19.9% | 15.5% | 18.6% | 26.1% |
   | ≥ 0.7 | 621 | 0.2% | 1.3% | 2.9% | 2.3% | 2.9% | 4.3% |

   - 各模型新增的判"不在"，余弦中位都是 0.62–0.63，仍有输出的是 0.69–0.70；新增里 89–95% 是 KeSpeech。
   - 声音级（60 个声音）平均相似度和判"不在"比例的 Spearman，在 11.17 上就是 −0.55，第七轮是 −0.66。
4. 这一段正是阶段 1 用硬负样本教模型拒掉的范围（任务 29 起 `SIM_NEG 0.15`），所以阶段 1 在这里变严，符合训练目标。没有硬负样本的 encreplay001 变化最小（16.7%），但也偏了，所以硬负样本不是唯一的来源。
5. 两个测试集在这一段的要求是矛盾的：ts-asr-benchmark 把余弦 0.53–0.56 的"不同人"算作应该输出空，ctx-v1 却把同样相似度的克隆声音算作应该输出。ctx-v1 合成 TS 里余弦 < 0.6 的 364 条（329 条、90% 是 KeSpeech），按我们自己的 TS 标准，算不上明确的"目标在场"。
6. 真实录音上没有看到同样的变严：first-other 在场样本里，注册音对目标本人的相似度中位是 0.53（比克隆还低），但第七轮的漏识比 11.17 少（1.58% → 0.90%），新增的问题反而是跟错人（更宽）。模型不是按单一的相似度阈值判定，变严只发生在 TTS 克隆的声音上。

**对修法的含义**：
- 不建议为了 ctx-v1 合成 TS 去改阶段 1 的数据，也不建议放松硬负样本：放松的话，ts-asr-benchmark 和会议里"声音相近的人"的误报会回来。
- 只有当线上会出现"注册用真人录音、实际说话的是 TTS 合成声"这种场景时，才需要把"TTS 克隆目标"加进训练。目前没有证据表明有这种场景。
- 守门口径：ctx-v1 合成 TS 按克隆相似度拆开报告。余弦 ≥ 0.7 那一档（621 条）才是明确的在场样本：11.17 0.2%、阶段 1 2.9%、第七轮 4.3%（27 条）。这一档也有回退，阶段 1 和阶段 2 各占一部分，要继续盯。
- AF-435 剩下的真实问题是 first-other 的**跟错人**（阶段 1 就从 4.00% 升到 6.64%，encreplay001 5.47%）。它出在真实会议上，和上面的克隆声音不是一回事。下一步查这一项。

## 12-06：AF-435 第 1 项（跟错人）初查——只用已有输出和 CPU 抽样

**目前的判断**（12-06 17:3x UTC 更新）：跟错人的增加集中在"注册音不像目标本人"的真实会议窗口，阶段 1 的四种配方都是同一个形态。仿真流里这类难例比真实会议少：注册音不像本人的约少 2/3，"干扰人比目标更像"的约少一半（第 4 条），但并不是没有。所以"训练里目标总是最像的人，模型学成了跟最像的人"这个解释站不住，仿真流也不能单凭难例少就认定是原因。机制还没定位，也还没有修法。

1. first-other 在场窗口（非 control，4,230 个）的跟错人比例：

   | 窗口 | n | 11.17 | 任务 29 1 万步 | 任务 29 3 万步 | encreplay 3 万步 | 任务 31 3 万步 | 第七轮 |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | 全部 | 4,230 | 4.6 | 10.2 | 7.2 | 6.2 | 7.5 | 8.2 |
   | 目标相似度 < 0.4 | 886 | 10.3 | 18.5 | 16.0 | 14.0 | 16.4 | 18.7 |
   | 0.4–0.6 | 1,810 | 3.1 | 7.8 | 4.7 | 4.3 | 5.7 | 5.5 |
   | ≥ 0.6 | 1,128 | 0.8 | 2.1 | 1.3 | 1.2 | 1.0 | 1.4 |
   | 目标比最像的干扰人高不到 0.1 | 741 | 12.3 | 22.9 | 17.8 | 16.2 | 19.4 | 20.9 |
   | 高 0.3 以上 | 1,541 | 1.0 | 3.0 | 2.1 | 1.8 | 2.6 | 2.7 |

   （follow_wrong.py 的定义；目标相似度是记录里注册音对目标的 `speaker_sims`。）
2. 没有会议流、也没有硬负样本的 encreplay001 也升了（6.2%）。带会议流的任务 29、31 不比它好，任务 29 第 1 万步最差。所以三者共有的仿真交叉熵流嫌疑最大，会议流没有把它拉回来。
3. 仿真流里注册音对目标本人的相似度（[sim_enroll_similarity.py](../../scripts/sim_enroll_similarity.py)，`train_final4` 抽 400 个在场场景，ECAPA，两边都先去掉全 0 段）：p10 / 中位 / p90 = 0.43 / 0.63 / 0.77，低于 0.4 的 6.8%。真实会议是 0.33 / 0.53 / 0.73，低于 0.4 的约 21%。
   - 两边的参照不完全一样：仿真是注册音对场景里的目标音，会议记录是注册音对说话人档案。只能看作方向性的证据。
   - 第一次抽样没去掉全 0 段，中位数测出 0.05，那组结果作废（同 ctx-v1 那次的测法问题）。

4. 仿真流里目标和最像的干扰人的相似度差（[sim_interferer_margin.py](../../scripts/sim_interferer_margin.py)，`train_final4` 抽 800 个有干扰人的在场场景，每个说话人轨单独渲染后算 ECAPA，去掉全 0 段；结果 `/workspace/data/ts-overlap-20261119/task32-stage2/sim-interferer-margin.json`）：

   | 来源 | 条数 | 对目标本人 p10 / 中位 / p90 | 对最像的干扰人 | 差（目标 − 干扰） | 干扰人更像 | 差 < 0.1 | 目标 < 0.4 且差 < 0.1 |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | 阶段 1 仿真流 | 800 | 0.39 / 0.63 / 0.78 | 0.10 / 0.23 / 0.38 | 0.14 / 0.38 / 0.58 | 3.4% | 7.8% | 6.2% |
   | first-other 真实会议（11.17 记录） | 4,511 | 0.33 / 0.53 / 0.73 | 0.11 / 0.23 / 0.42 | 0.04 / 0.28 / 0.52 | 7.1% | 16.6% | 10.4% |

   - 两边对干扰人的相似度几乎一样，差别在对目标本人：仿真里注册音更像目标，所以差值整体大 0.1 左右。
   - 仿真里"干扰人更像"的场景集中在注册条件差的分组（`enroll-*` 5.6%、`dyn-*` 4.2%），其余分组 0–2.6%。
   - 参照同第 3 条，不完全一样，只看方向。
   - 结论：训练里有这类样本，只是真实会议的一半左右。11.17 的 TS 训练构成还没核对；如果它的仿真数据也是这个比例，这一点就解释不了阶段 1 比 11.17 差（见下一步）。

5. 11.17 和阶段 1 的 TS 训练构成（12-06 17:2x UTC，只读任务 25、28、29 的 README 和配置）：
   - encreplay001（任务 25）只在仿真流上算交叉熵。11.17 原配方（v96，含真实 TS 录音和中英 TS 在线混音）只在回放里算 KL，用 11.17 自己当老师，作用是拉住漂移，不教新东西。
   - 任务 29、31 另加了会议流的交叉熵（真实会议，[ft_enc_replay.py](../../scripts/ft_enc_replay.py) `Meetings`）。任务 29 当时统计过：会议流在场样本里相似度 < 0.7 的占 26.6%，比评测的 19–20% 还多。也就是说，真实的低相似度样本在交叉熵里是有的。
   - 但三者的跟错人增量差不多（第 1 条），任务 29 第 1 万步反而最差。所以"阶段 1 缺真实低相似度样本的交叉熵"也解释不了。
   - 仿真流的相似度集中在中段：< 0.7 的比评测多（任务 29：33.6%），< 0.4 的比评测少（第 3、4 条）。跟错人恰好集中在 < 0.4 这一段。这只是一个相关现象，不能当成原因。

**现状**：只用已有输出、配置和 CPU 抽样，能查的都查了，机制仍没定位。剩下的未知项是"阶段 1 的编码器在注册音不像本人时，为什么更容易转向别人的声音"，已有输出答不了。要回答它，得新做一次白盒对比：同一批低相似度窗口，比 11.17 和阶段 1 编码器输出对各说话人的偏向。按实验规则，这需要先说明理由、由用户决定，这里不自行开跑。
- "核对会议流在低相似度窗口上的标注和注册取法"降为次要：没有会议流的 encreplay001 也升了，会议流不是增量的来源。

## 12-07：AF-435 第 1 项（跟错人）白盒——强制打分 + 换注册（用户 12-07 同意做）

**问题**：注册音不像目标本人时，阶段 1 的编码器为什么更容易转向别人。

**做法**（[followwrong_score.py](../../scripts/followwrong_score.py)，汇总 [followwrong_report.py](../../scripts/followwrong_report.py)，ACP `pt-ynjjk7qq` [job_t32_followwrong.sh](../../scripts/job_t32_followwrong.sh)）：
- 样本：11.17 first-other 在场、非 control 的窗口（真实中文会议），5 个模型用同一批输入：11.17、任务 29 第 1 万步（跟错人最重）、encreplay001 第 3 万步（最轻）、任务 31 第 3 万步（阶段 1 终点）、12.05。
- 每个窗口强制打分三段文字：目标的参考、窗口里说得最多的其他人（D）、和注册音最像的其他人（S，与 D 不同时）；每段在真注册音和换成别人的注册音（不同说话人、不同录音、同 5 秒）下各打一次。
- 看：偏好差 m = 每 token 平均 logp（目标）− logp（D）；注册依赖 = m（真注册）− m（换注册）；编码器各层在"只有目标说 / 只有别人说"的混音 token 上受注册音影响的程度（1 − 余弦）。
- 能区分的几种解释：① 编码器对注册音的依赖变弱（注册依赖下降、选择性下降）→ 模型更多跟着声音大或说得多的人走；② 依赖没变，但目标词本身更难认（真 / 换注册下目标 logp 一起降）；③ 注册音不像时把别人当成了目标（只在低相似度档里，别人段上的选择性升高）。
- 冒烟（11.17，3 条）：HF 前向与线上输出逐 token 一致 88/88，每条约 4 秒。

**结果**（12-07 04:1x UTC，ACP `pt-ynjjk7qq` 03:40–04:14，5 个模型各 4,230 个窗口全部完成；报告 `/workspace/data/ts-overlap-20261119/task32-stage2/followwrong-1207/report.md`）：
- HF 前向与各模型自己的线上输出逐 token 一致 98.4–98.8%（各约 1.7 万 token）。

| 全部 4,230 窗，对 11.17 的配对差 | 跟错人（线上） | 偏好差 m | 注册依赖 | 目标词 logp（真注册） | 别人词 logp（真注册） | 目标段选择性 / 别人段 |
|---|---:|---:|---:|---:|---:|---:|
| 11.17（绝对值） | 4.6% | 1.114 | 2.603 | −1.776 | −2.890 | 0.169 / 0.103 |
| 任务 29 第 1 万步 | 10.2% | −0.39 | −0.44 | −0.23 | +0.16 | +0.014 / +0.015 |
| encreplay 第 3 万步 | 6.2% | −0.21 | −0.41 | +0.00 | +0.21 | +0.004 / +0.008 |
| 任务 31 第 3 万步 | 7.5% | −0.18 | −0.21 | −0.11 | +0.07 | +0.035 / +0.025 |
| 12.05 | 8.2% | −0.23 | −0.25 | −0.06 | +0.17 | +0.035 / +0.025 |

（区间都不含 0，见报告。）

1. **机制是"注册音的拉力整体变弱"，不是"把别人认成了目标"。** 四个模型的注册依赖（真注册与换注册的偏好差之差）都下降 0.2–0.44，而且在各相似度档上都降（≥0.6 档 −0.16 至 −0.37，<0.1 差档 −0.33 至 −0.66），不只在低相似度档。11.17 在低相似度 / 小差值窗口里本来余量就小（偏好差 0.15，"差<0.1"档），整体变弱一点就翻到别人那边；高相似度窗口余量大（1.7–1.8），所以只在那一段表现为跟错人。
2. **表现是别人的话变得更"可信"。** 真注册下别人词的 logp 普遍升高（+0.07 至 +0.21），目标词或降或不变。换成无关注册音时目标词反而更可信（encreplay +0.32）：模型更倾向"谁说就转谁"，注册音压制非目标的作用变弱。
3. **编码器层面**：换注册音引起的表示变化（选择性）在阶段 1 模型里反而略大，但目标段 / 别人段之比从 1.64 降到 1.55–1.59，即注册音对目标段的特异性下降；幅度小，不是主因的直接证据。
4. **阶段 2 加重了一点**：12.05 比它的起点（任务 31 第 3 万步）偏好差再低 0.05，主要是别人词 logp 再升 0.10（阶段 2 只训 LLM）。
5. 跟错人增量的大小顺序（t29 1 万步 > 12.05 > t31 3 万步 > encreplay）与偏好差下降基本一致；新增跟错人窗口上的偏好差降幅是其余窗口的 1.5–2.4 倍。

**对修法的含义**（推断，未验证）：问题出在训练没有直接奖励"跟着注册音走"。仿真交叉熵只教"转目标"，没有"同一段混音、换注册音就换人"的对照。可选修法：① 阶段 1 加成对样本：同一混音配两个在场说话人各自的注册音，各自转对应的人（直接训练注册依赖）；② 换注册条件下对 11.17 做 KL（保住 11.17 的注册依赖）。两者都要下一次阶段 1 训练，排在第九轮判完之后，由用户定。


## 12-05：正式交付，置信度拒识作为部署方可选项

- **用户 12-05**："1. 交付 2. 可以在部署时提供这个方法，让部署侧自己抉择"。

### 交付包与 Flow 登记（执行完成）

- **新交付包** `cos://amphion-delivery-1373259071/AmphionASR-1.7B/releases/20261205/amphionasr-1.7b-v3-ar-r7-confgate/`（本地 `/workspace/data/packages/` 同名）：36 个文件，`SHA256SUMS` 哈希 `079f7a78…`，权重与上一节的包相同（`92627e54…`，新路径上按字节重算一致）。
  - 和不带门控的包比，多了 `runtime/confidence_gate.py`（`shared/code-v7` 的中间件原样复制）。
  - `serve.sh asr` 加了开关 `AMPHION_CONFIDENCE_GATE=on`，**默认关闭**；阈值 `AMPHION_CONFIDENCE_THRESHOLD` 默认 −1.50。
  - README 新增「可选：置信度拒识」一节，写明效果、代价、适用场景和对客户端的影响；`model_info.json` 加了 `confidence_gate` 字段。
- **Flow「模型交付」**：
  - `ar-r7-confgate-20261205` 修订 1 → 正式；
  - 11.17（`v18aes-mtp-20261117`）→ 退役；
  - `ar-r7-20261205` → 仅归档（同权重、不带开关，没上线）。
  - 档案由 `cards/make-spec-1205-confgate.py` 生成，`make-spec-1205.py` 保留为修订 1 的版本。
- **一个纠正**：我先在原路径上覆盖了 5 个文件，再登记修订 2，被 Flow 拒绝——包内容变了就必须登记新版本。处理方式：
  - 按修订 1 的 `SHA256SUMS` 哈希 `e1622896…` 逐字节重建原文件，本地和 COS 上的原路径都恢复成修订 1 的状态（35 个文件，和已登记的档案一致）；
  - 带门控的包放到新路径，登记为新版本。

### 阈值标定

- 门控的打分只看转写开头 16 个 token 的 logprob，不计结束符。上一节里的 −1.287 是按探针统计量估的，那个统计量把结束符也算了进去，所以两者不一样。
- 在探针输出上按门控自己的规则重算（`lang_logprob_probe.py` 的输出，脚本留在 scratch）：阈值 −1.50 时空白层 660 → 576（11.17 探针 576），背景人声 736 → 702，有标注英文漏识 15 → 17；11.17 在这个阈值下不变。

### 开启时的评测（ACP `pt-lsdwc8i9`，[job_t32_pkg_gate.sh](../../scripts/job_t32_pkg_gate.sh)）

- **怎么跑的**：
  - 包内 `serve.sh` 默认参数（MTP k=2、输出上限开），加 `AMPHION_CONFIDENCE_GATE=on`。
  - 所有走普通识别服务的套件都跑了。每条通道一张卡、只起普通识别服务（`eval_lanes.sh` 新增 `ASR_ONLY=1`）。
  - asr-benchmark 按标签拆成 4 份，每份约 6.5 万行；hotword-bench 每个来源抽 1,500 个样本（seed 42）。这两份配置由 [make_pkg_gate_templates.py](../../scripts/make_pkg_gate_templates.py) 生成，放在 `configs/gate-templates/`。
- **运行结果**：19 个评测全部 rc=0。8 个服务的日志里都有 `ASR confidence gate on`，共拒识 409 次。W&B 19 个 run 远端 finished、有指标。
- **怎么对照**：[pkg_gate_compare.py](../../scripts/pkg_gate_compare.py) 拿开启结果和第七轮门控关闭的正式 run 比，全文在 [confgate-1205/report.txt](confgate-1205/report.txt)。

| 项 | 关闭（正式） | 开启 | 11.17 |
|---|---:|---:|---:|
| 不带热词 GigaSpeech 空白层输出（4,678） | 657 | 570 | 577 |
| 不带热词 背景人声输出（768） | 737 | 704 | 737 |
| 带热词 空白层输出（抽样 1,068 行） | 79 | 73 | 340 |
| 带热词 背景人声输出（抽样 152 行） | 127 | 117 | 147 |
| 中文 / 英文普通识别 字错率 | 4.28 / 8.16 | 4.28 / 8.17 | |
| 整句漏识 中文 / 英文 / 四川话 | 39 / 134 / 140 | 62 / 166 / 161 | |
| 西语 / 阿语（全集）WER | 5.39 / 37.21 | 5.39 / 37.25 | |
| 有参考文本的行被拒：asr-benchmark / 阿语 / 西语 / scene-asr | — | 99 of 247,969 / 147 of 23,109 / 2 / 5 | |
| 热词召回：hotword-bench（抽样）/ 西语 / 阿语 / 鼎桥内置热词表 | 88.0 / 83.3 / 73.7 / 78.8 | 88.0 / 83.3 / 73.8 / 80.3 | |

- 门控只改被拒的行。其余差异来自 MTP 开（开启那次）和关（正式那次）的数值差别。
  - 例：警务集 0.40 → 0.61，新增的 1,522 个错误里有 1,439 个出在一句上。这句两次都把身份证号念成英文、循环输出，只是循环内容不同；门控没有拒它。
  - 客户普通识别 21.75 → 22.04，同样没有拒识。
- 适用场景写进了包 README：以中英为主、更在意空白段出字的部署可以开；以阿语为主（被拒率是中英的 16 倍）或需要转写很轻的人声的部署不建议开。延迟和吞吐没测。

### 后续

修复工作在 Flow AF-435 跟进（上一节的"方案"）。AF-303 已关闭。
