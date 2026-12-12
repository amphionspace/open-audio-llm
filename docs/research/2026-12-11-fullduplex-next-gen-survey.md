# 下一代全双工语音交互模型调研：架构、Benchmark、前沿方案与路线建议

- 调研日期：2026-12-11
- 要回答的问题：AmphionLive-1.0 有三处缺陷（ASR 编码器听不到事件、LLM 不够大、TTS 只吃文本所以没有“人味”）。下一代应该继续基于 AmphionLive，还是换底座重新对齐？各模块换成什么？用什么评测？我们的算力和数据够不够？
- 做法：6 路并行子调研（开源全双工架构、闭源前沿、Benchmark、编码器与底座、语音生成、训练数据），共读约 300 个来源；主要结论依赖的数字由我回原文抽查。
- 标注约定：
  - **（已核）**：我回到原文核对过。
  - 没有标的：子调研读到并附了来源，我没有逐条复核。
  - **（自报）**：厂商或作者自己测的，没有独立复现。
  - **【推断】**：我的判断，不是来源原文。
- 分项笔记（每条事实都带来源链接和未核实清单）在同名目录 [2026-12-11-fullduplex-next-gen-survey/](2026-12-11-fullduplex-next-gen-survey/)。
- 最终方案做过一次独立评审，采纳情况见 8.5。

## 1. 结论

1. **权重不继承，配方和数据继承。**【推断】AmphionLive-1.0 的可训练部分是 projector、LoRA 和 yield 头，它们都绑定在具体的编码器和 LLM 上。只要换编码器或 LLM，这些就必须重训，所以“新对齐一个模型”在权重层面是必然的。值得留下的是三阶段配方、EmiliaDuplex 数据工厂、harness 和评测脚本。
2. **骨架建议保留**：80 ms 级并行时钟 + 文本 Thinker + 解耦 talker。【推断】理由有三条：
   - 文本 LLM 每几个月换代，这个骨架能在单节点上几天内跟上；NVIDIA VoiceChat-11B、Sophon-Realtime v2、阶跃 StepAudio 3、Qwen-Audio-3.1 都是这一路。
   - 从头做端到端音频 LLM（Moshi、Haru 一路）要 700 万到 4,000 万小时音频和上百张卡，超出我们一个量级以上。
   - 现成全双工模型要么 1 秒切片（MiniCPM-o 4.5 系），要么只有英文（VoiceChat-11B），要么训练代码没放（Sophon v2）。
3. **三个缺陷的对症方案和原先设想不完全一样：**

   | 缺陷 | 调研结论 | 建议 |
   | --- | --- | --- |
   | 听不到情绪、语气 | 主要原因是训练目标只监督文本，不是编码器把信息丢了（已核，见 4.1） | 对齐阶段加“直接监督答案”的副语言任务；双工数据里加“必须靠声音才能答对”的样本 |
   | 听不到声音事件、中文识别弱 | 只见过语音的 ASR 编码器确实弱；Nemotron 编码器偏英文 | 换成 AuT 系编码器（Qwen3-Omni 或 Qwen3-ASR），蒸馏成 80 ms 流式；先做探针再定 |
   | LLM 不够聪明 | 一部分是底座小，一部分是“听”这一步丢分：同一个 9B，打字输入 OpenBookQA 88.4，语音输入 71.9（已核） | 换 27B 级文本 LLM（仍用 LoRA）；同时靠更好的编码器收回语音输入的损失 |
   | 语音没有人味 | 把 LLM 隐状态直接喂 talker 这条路公开证据也是失败的；有效的是给 talker **声学上下文**和**文本标签**（已核，见 4.3） | 先做文本标签（会笑、会叹气），再给 TTS 加“用户上一句音频 + 对话历史”条件 |

4. **算力够用，但要腾位置。** 推荐路线每一步都是单节点 8×A800 能做的量级。问题在于 ACP 的 40 张卡此刻被 ASR 线占满（见第 7 节）。
5. **先花一周做四个便宜实验再定细节**（第 8.3 节），其中两个可以直接在 `open-audio-llm` 现有框架里跑，不依赖 AmphionLive 的训练代码。
6. **需要你定的事**在第 9 节。

## 2. AmphionLive-1.0 现状（基线）

来源：[arXiv 2612.13684](https://arxiv.org/abs/2612.13684)（已核，全文）。

| 模块 | 现状 | 对应缺陷 |
| --- | --- | --- |
| 听 | 冻结的 Nemotron 3.5 ASR 流式 FastConformer（0.6B，12.5 Hz，右看 80 ms）+ 两层 MLP projector | 只为转写训练；论文自述中文听错更多 |
| 想 | Qwen3-1.7B / 4B、MiMo-V2.6-Distill-Qwen-9B，rank-64 LoRA；每 80 ms 输出文本 token 或 PAD | 底座小 |
| 让话 | 57.8M 的 yield 头，看最近 2.96 s 的编码器特征和 Thinker 隐状态 | — |
| 说 | 冻结的 Dots TTS（2.2B），只读 Thinker 的文本流，每 160 ms 出一段 | 看不到用户语气和对话上下文 |
| 训练 | 三阶段：projector 对齐 → ASR LoRA → 双工 LoRA；8×A100-80GB，16k 步，每步 64 个会话 | 监督信号全是文本 |
| 数据 | EmiliaDuplex，5.58 万小时合成，训练用 4.65 万小时 | 用户侧是 TTS，没有真实情绪和真人时机 |

论文里和缺陷直接相关的数字：

| 现象 | 数字 |
| --- | --- |
| 语音输入比文字输入掉分（9B） | OpenBookQA 88.35 → 71.9；IFEval 64.52 → 44.0 |
| 随 LLM 变大稳定变好 | Full-Duplex-Bench v3 工具调用 Pass@1：0% → 24% → 38% → 52%（0.6B → 9B） |
| 中文识别 | FLEURS 中文 CER 7.0%（Whisper-large-v3 为 4.8%） |
| 对旁人说话、背景人声误响应 | 88.0%、80.0% |
| 真人停顿上抢话 | CANDOR 39.8%，合成停顿 13.1% |
| 部署成本 | 9B 一路通话占一张 A100 |
| talker 吃隐状态 | 试过，talker 基本忽略，所以改成解耦 |

公开仓库 [AmphionTeam/AmphionLive](https://github.com/AmphionTeam/AmphionLive) 里是 harness 和推理服务，没有看到训练代码（已核 README）。

## 3. 外部全貌

### 3.1 五个架构流派

详见 [A 笔记](2026-12-11-fullduplex-next-gen-survey/A-open-fullduplex-models.md)。

| 流派 | 代表 | 听非文字信息 | 智能 | 人味 | 成本 |
| --- | --- | --- | --- | --- | --- |
| ① 端到端并行多流，LLM 直接出音频 | Moshi、PersonaPlex、Haru | 原理上不丢，但没人评测过 | 弱，被小底座锁死 | 最强，笑、附和、重叠能自己长出来 | Moshi 700 万小时；Haru 4,000 万小时、256×B200 约 8 天 |
| ② 文本主干 + 外挂 TTS | **AmphionLive**、VoiceChat-11B、Sophon v2、StepAudio 3 | 取决于编码器和监督 | 随文本 LLM 换代 | 取决于 TTS | 最低；VoiceChat 主干连音频损失都不算（已核） |
| ③ omni 半双工底座 + 时间片 + 吃隐状态的 talker | MiniCPM-o 4.5、Gander、Realtime-Venus、D2 | 证据最厚（MELD、MMAU 等） | 强 | 中 | 改造便宜，但多数是 1 秒切片 |
| ④ 交错 token 的单 LLM | SyncLLM、OmniFlatten、BayLing-Duplex | 离散语义 token 丢得多 | 易降智 | 受 token 限制 | 低到高不等 |
| ⑤ 快慢分工、异步委派（可叠加在上面任何一类） | Gander、Realtime-Venus、Sophon v2、MoshiRAG、AmphionLive | — | 绕开“前端小”的主流办法 | — | 系统复杂度 |

### 3.2 和我们同一路线的四个参照

| 系统 | 做法 | 对我们的启示 |
| --- | --- | --- |
| NVIDIA VoiceChat-11B（[2609.21967](https://arxiv.org/abs/2609.21967)，2026-08） | 同系列的 Nemotron 流式编码器（英语版，无右看）+ 9B LLM + 只吃文本的 977M TTS；约 55 万小时音频，64 张 GPU；仅英文（已核） | 同一路线，但编码器和 1.0 不是同一个，另有独立的工具流。它用了十倍数据和八倍算力，没有报情绪、事件评测，所以不能据此判断加量有没有用（12-11 评审后更正，见 8.5） |
| Sophon-Realtime v2（[GitHub](https://github.com/adventists-ai/sophon-realtime)，2026-12-08，Apache-2.0） | Qwen3.8-27B + 冻结的 Qwen3-ASR 编码器 + MLP + LoRA；LLM 在文本里写 `[laughter]`、`[sigh]`，外挂 TTS 去演；副语言理解 51.5，高于 GPT-audio-1.5 的 40.9（自报）（已核 README） | 32B 的 LoRA 在一张 80 GB 卡上可训（自报）；“耳朵”用的就是 ASR 编码器；人味走文本标签 |
| 阶跃 StepAudio 3 Realtime（[2609.14005](https://arxiv.org/abs/2609.14005)） | 文本 LLM（Step 3.7 Flash，196B 总参 / 11B 激活）+ **Qwen3-Omni 的 AuT 编码器** + adapter；训练数据分层标了副语言、声音事件、音乐（已核） | “文本 LLM + AuT 编码器”在前沿规模上走通 |
| Qwen-Audio-3.1-Realtime（[2609.25176](https://arxiv.org/abs/2609.25176)） | 双工决策模型 + 文本回复模型 + **能读对话和声学上下文的语音渲染器**；约 100 万小时配对数据，专训情绪、语用意图、声学场景（已核） | 模块化路线的前沿形态：渲染器要看得到声学上下文 |

注意一个口径冲突：Qwen 报告自测 Full-Duplex-Bench v1.5 背景人声误响应从 73% 降到 13%（已核）；而我们论文实测其线上 API 是 96%。自报数字不能直接当对手水平用。

### 3.3 闭源前沿与 interaction model 范式

详见 [B 笔记](2026-12-11-fullduplex-next-gen-survey/B-frontier-closed-systems.md)。

- 范式由 Thinking Machines Lab 在 2026-05 命名：常驻的语音前端 + 异步后端。OpenAI GPT-Live、Qwen-Audio-Agent、Realtime-Venus、Gander、AmphionLive 都是这个形态。
- **前端该多聪明有分歧。** TML（276B 总参 / 12B 激活）和 OpenAI 偏“前端轻、推理交后端”。Boson（45B）和阶跃主张前端自己想、超出能力才委派。Qwen 自测混合路由 91.04%，比全委派高 10.45 个点（自建 134 例）。
- **双工粒度不是只有 80 ms。** Boson 160 ms、TML 200 ms、阶跃 320 ms。【推断】LLM 变大后，把决策粒度放到 160 ms 能省一半 Thinker 前向步数，值得做一组对照；我们的 talker 本来就是 160 ms 一段。
- **“输出侧会笑会叹气”没有一家给出一手评测。** 这仍是差异化机会。
- 所有榜单都是英文；Artificial Analysis 页面、推文和各家自报的数互相对不上，引用必须带日期。

### 3.4 成本对照

| 系统 | 数据 | 算力 | 单节点 8×A800 能否复现 |
| --- | --- | --- | --- |
| AmphionLive-1.0 | 4.65 万小时合成 | 8×A100，16k 步 | 能 |
| PersonaPlex（Moshi 微调） | 约 3,500 小时 | 8×A100 约 6 小时（已核） | 能 |
| D2（Qwen3-Omni 改全双工） | 约 400 小时蒸馏 + 约 680 小时对话（已核） | 2–4 卡，约半天 | 能 |
| Sophon v2 | 未披露 | 未披露；LoRA 单卡可训（自报） | 大概率能 |
| VoiceChat-11B | 约 55 万小时 | 64 GPU，时长未披露 | 不能 |
| Moshi 全流程 | 700 万小时 + Fisher 2,000 小时 | H100 集群，未披露 | 不能 |
| Haru-4B | 4,000 万小时真实语音 | 256×B200 约 8 天 | 不能 |

### 3.5 GPT-Live 的自然度来自哪里（补充）

来源（均已核，全文）：[发布页，2026-07-08](https://openai.com/index/introducing-gpt-live/)、[工程博客，2026-08-03](https://openai.com/index/continuous-voice-interaction-with-gpt-live/)、[API 发布页，2026-09-10](https://openai.com/index/introducing-gpt-live-1-in-the-api/)、[GPT-Live-1.1 系统卡](https://deploymentsafety.openai.com/gpt-live-1-1/)。

**OpenAI 没有公开模型内部**：参数量、音频怎么表示、帧率、语音怎么生成、用了什么对话数据，都没有披露。系统卡的训练数据一节只有通用表述（公开网络、第三方合作、用户和人工训练者提供的数据）。

公开了的部分：

| 方面 | 官方说法 |
| --- | --- |
| 模型 | 一个全双工语音模型同时处理输入和输出音频，每秒多次决定说、听、停、打断或调工具；去掉了独立的话轮检测器 |
| 语音 | 沿用语音到语音模型原生理解和生成语音的做法，保留转写会丢掉的语气和节奏；九个预设音色为 GPT-Live 重新制作 |
| 行为 | 用户说话时会说“mhmm”“yeah”表示在听；用户停下来想时保持安静；对背景噪声和旁人说话更能专注在用户声音上 |
| 智能 | 深度推理、搜索、工具调用委派给后台前沿模型，语音模型继续对话 |
| 系统 | 音频走专用快路径，委派和业务逻辑走异步路径；有状态推理，换实例和压缩上下文时不断音；帧投递的 p95 等于旧系统的 p50；建连从六次往返降到一个 UDP 包 |
| 评测 | 新建了人评：5–10 分钟的成对对话，评总体偏好、话轮、打断、流畅度、自然感 |

我们论文实测的 GPT-Live-1（Full-Duplex-Bench，已核）：

| 指标 | GPT-Live-1 | AmphionLive-1.0-9B |
| --- | --- | --- |
| 接话延迟 | 1.20 s | 1.00 s |
| 被打断后停下的延迟 | 2.12 s | 0.99 s |
| 用户附和时继续说 | 82.7% | 92.9% |
| 对旁人说话误响应 | 41.0% | 88.0% |
| 对背景人声误响应 | 59.0% | 80.0% |
| 真人停顿上抢话（CANDOR） | 34.3% | 39.8% |

【推断】GPT-Live 在反应速度这类机械指标上并不比我们好，它听起来自然主要来自这些指标量不到的地方：

1. 语音由听到用户声音的同一个模型原生生成，语调能跟着用户和上下文走。我们的 TTS 只看到文字。
2. 模型会在用户说话时主动附和。AmphionLive 论文里的 backchannel 全是用户侧的负样本，没有训练模型自己附和。
3. 很少被旁人和噪声误触发。
4. 系统层保证每一帧按时到，没有卡顿和杂音。
5. 直接拿“人觉得自然不自然”的成对人评当开发指标。
6. 有每周 1.5 亿人使用语音功能带来的真实对话数据可用于时机学习；这一条官方没有说明是否使用，只是数据来源里包含用户提供的数据。

对下一代的含义：把“模型自己附和”加进双工数据；talker 要看得到用户声音（见 4.3）；评测以 5–10 分钟成对人评为主指标之一；服务端按尾部延迟而不是平均延迟来做。

## 4. 三个缺陷逐个看

### 4.1 听：换不换编码器

详见 [D 笔记](2026-12-11-fullduplex-next-gen-survey/D-encoders-and-bases.md)。

**情绪和语气：信息在编码器里，是训练没让模型用。**

- DuplexJev（[2610.02638](https://arxiv.org/abs/2610.02638)，2026-10-02，已核）：在冻结的 Qwen3-ASR-0.6B 编码器末层上做探针（在冻结特征上训一个小分类器，看信息在不在），性别 97.5%，四类情绪 92.5%。
- 同一篇：用“转写蒸馏”训连接器，性别停在 53%（随机水平），换数据、提学习率、重新初始化都没用。只把损失换成直接监督答案 token，性别到 88–89%，情绪到 72–86%；可训参数约 2,000 万。代价是情绪数据会让内容理解掉 6–10 分，需要混合目标来平衡。
- 另外三篇独立工作结论一致：信息在编码器或投影输出里可读，丢在 LLM 的读出上（[2608.19211](https://arxiv.org/abs/2608.19211)、[2609.00727](https://arxiv.org/abs/2609.00727)、[2609.05871](https://arxiv.org/abs/2609.05871)）。
- 对照我们：三个阶段的监督全是文本，用户语音又是 TTS 合成的。模型从没被要求用过这些信息。**只换编码器不改训练目标，大概率还是听不到。**【推断】

**声音事件和中文：ASR 编码器确实不够。**

- Spark-Audio 的同条件对照（[2610.31292](https://arxiv.org/abs/2610.31292)，已核）：8 个音频理解集平均，Spark 编码器 61.49%，比 Qwen3-Omni AuT 高 6.95 个点，比 Whisper-large-v3 高 28.00 个点。也就是 AuT 比 Whisper 高约 21 个点。Spark 编码器权重没有公开。
- 用 codec token 当输入没有好处：同一管线里 Whisper 全面领先 EnCodec、DAC-VAE、WavTokenizer（[2609.05871](https://arxiv.org/abs/2609.05871)）。
- 我们的 Nemotron 编码器没有任何公开探针结果，需要自己测。

**候选排序**【推断】：

| 优先级 | 方案 | 好处 | 代价和风险 |
| --- | --- | --- | --- |
| 1 | 改训练目标：对齐阶段加答案监督的副语言、事件任务 | 最便宜，不改延迟；换不换编码器都要做 | 需要带标签的数据；会挤占内容理解，要配混合目标 |
| 2 | 换 AuT 系编码器并蒸馏成 80 ms 流式 | 中文强，事件强，Apache-2.0；D2 已示范蒸馏只要约 400 小时、几小时 | 原生是 1–8 秒窗口，必须先蒸馏；流式后的事件能力要重测 |
| 3 | 保留 Nemotron，旁边并联一个小事件分支 | 不动已验证的路径 | 没有现成的流式事件编码器可用，要自己蒸 |
| 4 | 换 codec token | — | 文献不支持，不建议 |

AuT 系有两个来源：Qwen3-Omni 的 AuT（训练含 10% 音频理解数据），以及 Qwen3-ASR 的编码器（纯 ASR，也是我们 AmphionASR 的底座）。`open-audio-llm` 两个都已支持。

### 4.2 想：LLM 多大、从哪来

- **同路线的人已经放大了。** Sophon v2 用 Qwen3.8-27B（Apache-2.0），VoiceChat 用 9B，D2 用 Qwen3-Omni-30B-A3B。我们论文里 0.6B → 9B 的每一档都在涨。
- **语音输入本身在丢分。** 见第 2 节：同一个 9B，语音输入比打字输入低 16–20 分。这部分靠更好的编码器和对齐收回，不靠加大 LLM。
- **可选文本底座**（许可证和规格以 Hugging Face 卡为准，发布日期是二手信息）：

  | 底座 | 规模 | 许可证 | 备注 |
  | --- | --- | --- | --- |
  | Qwen4-35B-A3B | 35B MoE，每 token 激活约 3.8B；另有 20.5B 的 n-gram 嵌入表，合计 56.8B | Apache-2.0 | 2026-12-03 发布（已核模型卡和配置）；详见 4.2.1 |
  | Qwen3.8-27B | 27B 稠密 | Apache-2.0 | Sophon v2 在用 |
  | Qwen3.5-27B / 35B-A3B | 27B 稠密 / MoE | Apache-2.0 | MoE 每步只激活约 3B，实时更省 |
  | MiMo-V2.6-Distill-Qwen-9B | 9B | MIT | 现有 9B 路径，可留作小档 |
  | Qwen3-Omni-30B-A3B | 30B MoE，自带 AuT 和 Talker | Apache-2.0 | 是 omni 底座，见第 8 节路线 B |

- **实时约束。**【推断】Thinker 每 80 ms 要前向一步。9B 已经是一路一张 A100；27B 稠密模型的并发会更低。上线前要先测吞吐，并对比 160 ms 粒度和 MoE 底座。
- **不靠前端变大的两个办法**：后端委派（我们已有）；“边说边想”（阶跃、Sophon v2 都在做；Sophon 自报 Big Bench Audio 从 v1 的 81.8 提到 v2 的 97.1，代价是 IFEval 降 16.8 分）。

#### 4.2.1 Qwen4-35B-A3B 作为 Thinker（补充）

来源（已核）：[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)、配置文件、[Hugging Face 介绍文章，2026-12-04](https://huggingface.co/blog/qwen4)。性能对比是厂商自报。

| 特性 | 事实 | 对全双工前端的含义【推断】 |
| --- | --- | --- |
| 计算量 | 每 token 激活约 3.8B；BF16 在一张 H200 上单请求约 260 token/s，64 并发合计约 2,180 token/s（含多 token 预测加速） | 每步比现在的 9B 还轻，80 ms 时钟和并发不再是问题 |
| 层结构 | 40 层，每 4 层里 3 层是 Gated DeltaNet（读一个 token 更新一块固定大小的记忆），1 层是稀疏注意力（每次最多回看约 2,048 个 token） | 每帧开销和会话状态不随通话变长而增长，适合常驻的音频流 |
| 存储 | 56.8B 参数，BF16 约 114 GB；官方配方是 BF16 用一张 H200 141 GB 或两张 H100 80 GB，FP8 用一张 H100 80 GB | 在 A800-80GB 上，BF16 一份要两张卡，训练时一个节点只能放 4 份；FP8 能否在 A800 上跑要实测 |
| n-gram 嵌入表 | 在第 2 层，20.5B 参数；每个位置按最近两个和三个 token 的 **id** 查 16 行 | 音频帧没有 token id，这张表也训不动。占位符怎么选是对齐成败的关键点，要先试 |
| 使用方式 | 默认带思考，可关；隐藏维度 2,048；自带视觉编码器；上下文 100 万 token | 前端只能用关思考模式，这个模式下的工具调用水平未知；以后加视觉不用换底座 |
| 成熟度 | 发布一周；需要开发版 Transformers；分词器要远程代码 | 双工训练和逐帧推理代码都要移植 |

结论【推断】：比 Qwen3.8-27B 更适合当主力 Thinker，前提是过三个检查：关思考模式下的文本工具调用和指令遵循；对齐阶段能否把中英 ASR 做到 9B 的水平；A800 上的显存和逐帧延迟。

### 4.3 说：怎么有人味

详见 [E 笔记](2026-12-11-fullduplex-next-gen-survey/E-speech-generation.md)。

**隐状态直连不通，不只是我们。**

- Qwen3-Omni 技术报告原话：Talker 不再读 Thinker 的高层文本表征，只以音频和视觉特征为条件（[2509.17765](https://arxiv.org/abs/2509.17765)，已核）。注意它保留了**多模态特征**这个条件，也就是 talker 能直接看到用户的声音。
- SASLM 消融（[2604.11424](https://arxiv.org/abs/2604.11424)，已核）：把 LLM 隐状态直接加到文本 embedding 上，综合分 4.17 → 4.20，WER 从 3.61% 恶化到 8.29%。先过一个信息瓶颈再调制，才到 4.31。给 talker 声学上下文有用（4.31）；给语义上下文反而伤发音（WER 11.97%）。

**有效的三种做法：**

| 做法 | 谁在用 | 证据 | 局限 |
| --- | --- | --- | --- |
| 文本标签：LLM 在回复里写 `[laughter]`、`[sigh]`、风格指令，TTS 执行 | Sophon v2、JoyAI-Talker、CosyVoice 3、Higgs v3 | 数据现成（Emilia2 有 93.3 万条非语言发声标签） | 笑、叹气的实现率只有四到五成（[2611.35660](https://arxiv.org/abs/2611.35660)）；传不了用户语气的细节 |
| 声学上下文：TTS 以“用户上一句音频 + 对话历史”为条件 | Qwen-Audio-3.1、Qwen3-Omni、MOSS-TTS-Realtime、Hello-Chat、Sesame CSM | Sesame 人评：不给上下文时听众分不出合成和真人；给 90 秒上下文后稳定偏好真人。说明差距就在上下文适配 | 开源件的有效性没有公开消融 |
| 表达意图瓶颈：从 Thinker 抽一个低维向量调制 TTS | SASLM、Empathy Omni | SASLM 用 3B 模型和 800 小时表现力数据超过 Qwen3-Omni-30B（作者自报） | 要联合训练，会失去“随时换 TTS”的好处 |

现成可试的开源件：**MOSS-TTS-Realtime**（1.7B，Apache-2.0）。模型卡写明以先前对话轮的文本和声学历史为条件，首包 180 ms（单张 L20，厂商自测），训练用 250 万小时单人语音加 100 万小时对话（已核模型卡）。

我们现在用的 Dots TTS 只有“提示音频 + 文本”接口；同仓库的 edit 模型有情感、停顿、语速标签。

### 4.4 时机与拒识（论文自己列的两个缺陷）

详见 [F 笔记](2026-12-11-fullduplex-next-gen-survey/F-training-data.md)。

- **合成数据的时机没人用真人统计校准。** MultiTalk 把重叠写死在 0.2–0.6 秒，VoiceChat 把打断写死在 640 ms。做了校准的只有两家：腾讯的合成 harness（[2609.28806](https://arxiv.org/abs/2609.28806)）从真实换手间隙分布采样，微调 Moshi 后话轮 F1 从 0.893 到 0.962；Agentic-DuplexGen（[2608.16053](https://arxiv.org/abs/2608.16053)）把间隙分布与真实对话的距离降了 47%。
- **旁人说话和背景人声要专门造负样本。** Realtime-Venus 和腾讯 harness 都在用户声道里混入“对别人说的话”和背景人声，并标成不该回应。

## 5. Benchmark

详见 [C 笔记](2026-12-11-fullduplex-next-gen-survey/C-benchmarks.md)。推荐组合是【推断】。

| 维度 | 主评测 | 为什么选 | 缺口 |
| --- | --- | --- | --- |
| 双工行为 | HumDial-FDBench；Full-Duplex-Bench v1.5、v2 | HumDial 是唯一同时有中文、真人录音、旁人与噪声拒识、数据公开的（已核：100 多小时真人录制，中英）；FDB 用来和论文数字对齐 | 主动开口、多人、长会话可用 Duplex-MPE、MultiTalkBench 辅助 |
| 智能 | VoiceBench；VocalBench-zh 或 URO-Bench 中文子集 | VoiceBench 是通用线 | VoiceBench 头部挤在 88–91，Big Bench Audio 头部 97–99%，都接近饱和；中文集规模小 |
| 副语言与事件感知 | HumDial-EIBench；Hear2Act；MTalk-Bench 环境声子集 | EIBench 是真人录制、以选择题为主；Hear2Act 测“听到之后是否改变行动”，最贴第一个缺陷 | **中文 + 真人 + 声音事件 + 对话式回应，没有公开基准，要自建** |
| 表现力与类人度 | SPEARBench；自建人评 A/B | 自动指标不可靠：三个自动自然度分数里有两个越高反而越不像人（[2611.16051](https://arxiv.org/abs/2611.16051)）；音频大模型当裁判比人低 32 个点（[2606.24648](https://arxiv.org/abs/2606.24648)） | 中文对话类人度没有公开基准，要自建人评 |
| 工具与委派 | Full-Duplex-Bench v3；τ-Voice 2.0；Joi-Bench-Task | 前两个有可验证判据，论文已在用 | “前端继续聊 + 后端长任务 + 中途改需求”没有标准评测；Joi-Bench-Task 最接近但代码状态未核 |
| 中文 | τ-Voice 的 τ-i18n 中文包；HumDial 中文部分；MultiTalkBench 中文部分 | τ-Multilingual 显示中文比英文低 8.4 分且更爱抢话，是现成的诊断点 | 同上 |

评测时要注意三件事：

- 带外部 API 裁判的基准（FDB v2/v3、τ-Voice、URO-Bench）要固定裁判版本并预留费用。
- 涉及情绪的 LLM 裁判先用小样本人评校准。
- 自报口径和第三方口径要分开报（见 3.2 的冲突）。

## 6. 数据

| 目标 | 本地已有 | 外部可用 | 缺口 |
| --- | --- | --- | --- |
| 真人时机 | DuplexConv 2,000 h、SmoothConv 100 h、MagicData-RAMC 403 h（均中文）；Seamless Interaction 250 h（英，仅 dev/test） | Open Yap 1K（英，1,000 h，48 kHz 分轨，页面称可商用）；otoSpeech 280 h（CC BY 4.0）；Fisher 约 2,000 h（付费）；HumDial 训练集 | 中文真实分轨合计约 2.3 千小时，几乎都是非商用许可 |
| 听懂情绪和事件 | 评测集齐全（Emotion1200、IEMOCAP、MELD、MSP-Podcast、BIIC-Podcast、M3ED、AudioSet 背景声描述）；训练数据少 | EChat-200K、OpenS2S、ParaS2S（合成为主）；StreamAudio-2M、DuplexDrama 的“事件库 × 触发词对齐 × 信噪比混入”做法 | 真实对话里“情绪变化 + 合适回应”没有公开大数据；多数共情集的问句文字本身就带情绪，模型可能只靠文字 |
| 有人味的输出 | emilia_nv 573 h、smiip_nv 33 h、nonverbaltts 17.6 h、CSEMOTIONS 10 h；Emilia 约 10 万 h、Emilia-YODAS 约 11 万 h、原神配音 1,040 h | Emilia2-Dialogue 约 9.6 万 h 对话（带风格指令和非语言发声标签）；Open Yap 1K | 中文干净分轨、带笑声叹气的自发对话很少 |
| 合成双工 | EmiliaDuplex（本地 compact 版） | MultiTalkPT 5.4 万 h（CC BY-NC，约 7.3 TB） | 磁盘只剩 16 T；时机是写死的区间 |

最省钱的补法【推断】：

1. 从 DuplexConv、SmoothConv、Open Yap 统计真实的换手间隙、轮内停顿、附和位置，替换 EmiliaDuplex 里写死的 0.72 秒和 1.04 秒。成本基本只是算力。
2. 在用户声道里加旁人说话和背景人声负样本，沿用论文已有的增强链路。
3. 造“文字中性、语气不同、正确回应不同”的成对样本，和“听到事件该反应或该沉默”的样本。
4. 用 Emilia-NV 的副语言识别器给自有对话数据自动补标笑声、呼吸、填充词，用于 talker。

## 7. 我们的资源（2026-12-11 实测）

| 项 | 情况 |
| --- | --- |
| ACP 集群 | 40 张 A800-80GB，40/40 占满，全部是 ASR 线的训练和评测，另有 3 个作业在排队 |
| 开发机 | 8 张 A800-80GB，4 张在用 |
| 磁盘 | 100 T，剩 16 T |
| 训练框架 | `open-audio-llm`：任意编码器（已支持 Qwen3-ASR、Qwen3-Omni）+ connector + 任意 CausalLM，支持 LoRA 和 ACP 提交；只出文本，没有双工时钟和 talker |
| AmphionLive 训练代码 | 不在本机，公开仓库里也没有 |
| 评测 | AmphionEval；论文用过的 FDB、τ-Voice、VoiceBench 脚本在同事手里 |

## 8. 路线比较与建议

### 8.1 四条路线

| 路线 | 做法 | 听 | 想 | 说 | 成本 | 主要风险 |
| --- | --- | --- | --- | --- | --- | --- |
| A. 沿用骨架，全部重新对齐 | 文本 LLM（27B 级）+ 流式 AuT 系编码器 + 答案监督 + 上下文 talker | 靠编码器和监督补 | 随文本 LLM 换代 | talker 独立升级 | 单节点；每轮时长要先测吞吐 | 27B 的实时并发；双工训练代码要到位 |
| B. omni 半双工底座改全双工 | Qwen3-Omni-30B-A3B 按 D2 做 | AuT 自带 | 30B MoE，但是 2025 年的底座 | 自带 Talker，音色和可控性受限 | 2–4 卡约一天 | D2 代码和权重是否公开未核；80 ms 下停顿处理成功率只有 21.3%（已核）；换底座等于重来 |
| C. 现成全双工模型接着训 | MiniCPM-o 4.5、Sophon v2、VoiceChat-11B | 视模型 | 视模型 | 视模型 | 最小 | 1 秒切片、仅英文、无训练代码，三者各占一条 |
| D. 端到端音频 LLM 从头做 | Moshi、Haru 一路 | 原理上最好 | 弱 | 最强 | 超出一个量级以上 | 不可行 |

### 8.2 建议【推断】

- **主线走 A。** 权重全部重新对齐，配方、数据工厂、harness 沿用。
- **B 作为对照臂跑一次。** 它便宜，能回答“直接拿 omni 底座能到哪”，给主线一个参照。
- **C 只当评测基线。** D 不做。

主线分四步，每步有明确的通过条件：

| 步骤 | 内容 | 通过条件 |
| --- | --- | --- |
| 0. 先行实验（约一周，不超过 4 张卡） | 见 8.3 | 定下编码器、LLM 规模、talker 方向 |
| 1. 对齐 | 编码器流式蒸馏；projector 对齐；LoRA 阶段同时做 ASR 和答案监督的副语言、事件任务 | 中英 ASR 不差于现在；情绪、事件探针任务明显高于随机；语音输入和文字输入的 OpenBookQA 差距缩小 |
| 2. 双工 | EmiliaDuplex + 真人时机校准 + 旁人和背景人声负样本 + 靠声音才能答对的样本 | FDB v1/v1.5 不回退；旁人和背景人声误响应明显下降；HumDial 中文可用 |
| 3. 说 | 先文本标签，再给 TTS 加声学上下文条件 | “换用户语气、同一回复文本”的人评 A/B 有显著偏好 |

### 8.3 四个先行实验

| 实验 | 做什么 | 回答什么 | 依赖 |
| --- | --- | --- | --- |
| E1 编码器探针 | 在 Nemotron、Qwen3-ASR、Qwen3-Omni AuT 三个编码器的冻结特征上训小分类器：情绪、性别、声音事件、笑声；同时比中英 ASR | 换不换编码器，换哪个 | 本地评测集齐全；1–2 张卡 |
| E2 答案监督 | 冻结编码器和 LLM，只训 connector，对比“转写监督”和“答案监督” | DuplexJev 的结论在我们的编码器和数据上是否成立 | `open-audio-llm` 现有框架可直接跑 |
| E3 D2 对照臂 | 按 D2 把 Qwen3-Omni-30B-A3B 改成 80 ms 全双工，跑我们的评测 | omni 底座路线的参照线 | 要先确认 D2 代码是否公开；2–4 张卡 |
| E4 talker 试听 | 不训练，把 Dots TTS 换成 MOSS-TTS-Realtime 接进现有服务，做带上下文的试听对比 | 只加声学上下文，听感有没有可闻的提升 | 现有推理服务 |

### 8.4 最终方案（2026-12-11 呈现，待确认）

以下全部是【推断】基础上的设计；门槛和工期是建议值，等拿到 1.0 的训练日志和先行实验结果后校正。

**一句话**：沿用 AmphionLive 的骨架和数据工厂，权重全部重新对齐；先用 9B 把“听”和“说”换掉并验证，再把同一套配方放大到 27B。

**架构**

| 模块 | 1.0 | 下一代 | 可推翻这个选择的实验 |
| --- | --- | --- | --- |
| 编码器 | 冻结的 Nemotron 流式 ASR 编码器 | Qwen3-Omni 的 AuT 编码器，蒸馏成 80 ms 流式后冻结；备选是 Qwen3-ASR 编码器 | E1 |
| 连接器 | 两层 MLP，只用 ASR 对齐 | 两层 MLP 不变，训练目标加答案监督 | E2 |
| Thinker | 1.7B / 4B / 9B，LoRA | S1–S2 两个底座各跑一遍：9B（MiMo-V2.6-Distill-Qwen-9B，对照）和 Qwen4-35B-A3B（主力候选）；S3 只带胜出的一个；Qwen3.8-27B 作后备；都用 LoRA | Qwen4 可行性检查（见 4.2.1） |
| 时钟 | 80 ms | 80 ms 不变 | 同上 |
| 让话头 | 看编码器特征和隐状态 | 结构不变，重训 | — |
| 附和 | 无 | Thinker 在听的状态下可以输出附和标记，talker 发一声短附和，不抢话轮 | 人评 |
| talker | 冻结的 Dots TTS，只读文本 | 第一步读文本里的声音标签；第二步加“用户上一句音频 + 对话历史”条件；不直连隐状态 | E4 |
| 委派 | 有 | 不变 | — |

**训练分五段**

| 段 | 内容 | 数据 | 训练什么 |
| --- | --- | --- | --- |
| S0 编码器流式化 | 离线 AuT 当老师，蒸出逐帧流式的学生 | 中英语音 + 噪声 + 声音事件 + 音乐，千小时级 | 编码器学生 |
| S1 对齐 | 编码器和 LLM 都冻结 | 多语种 ASR、音频描述 | 连接器 |
| S2 听 | 内容用转写蒸馏，决策用答案监督，两者混合 | ASR；情绪、性别年龄、声音事件、非语言发声、说话风格描述的问答 | 连接器 + LoRA |
| S3 双工 | 在 EmiliaDuplex 上加五类新样本（见下） | EmiliaDuplex 4.65 万小时 + 新增 | LoRA + 让话头 |
| S4 说 | 与 S1–S3 并行 | 带标签的非语言发声数据；真实对话的“上文音频 → 回复音频”对 | talker |

S3 新增的五类样本：

1. 时机校准：接话间隔和轮内停顿从真实分布采样，替换写死的 0.72 秒和 1.04 秒。
2. 旁人说话和背景人声的负样本，量要明显加大。
3. 文字中性、语气不同、正确回应不同的成对样本。
4. 听到声音事件后该反应或该沉默的样本。
5. 模型自己附和，以及回复文本里带声音标签。

**通过门槛（建议值，基线是 1.0 的 9B）**

| 维度 | 指标 | 1.0 | 门槛 |
| --- | --- | --- | --- |
| 不回退 | FDB v1.0 接话延迟、及时接话率、抢话率 | 1.00 s、97.5%、4.2% | 延迟不超过 1.1 s，其余不变差 |
| 不回退 | FDB v1.5 打断响应率、用户附和时继续说 | 88.0%、92.9% | 不变差 |
| 拒识 | 旁人说话、背景人声误响应 | 88.0%、80.0% | 不高于 GPT-Live-1 的实测 41%、59% |
| 时机 | CANDOR 真人停顿抢话 | 39.8% | 不高于 34.3% |
| 智能 | 语音输入 OpenBookQA | 71.9（文字输入 88.35） | 9B 不低于 80 |
| 中文 | FLEURS 中文 CER | 7.0% | 不高于 5.0% |
| 听 | 四类情绪问答准确率；HumDial-EIBench；Hear2Act | 未测 | 情绪不低于 70%，其余先测基线再定 |
| 说 | 5–10 分钟成对人评，对 1.0 的偏好率 | — | 不低于 60%，且“换用户语气”测试有显著差异 |
| 工具 | FDB v3 Pass@1 | 52% | 9B 不变差；27B 不低于 60% |

**里程碑（粗估）**

| 阶段 | 内容 | 算力 | 时长 |
| --- | --- | --- | --- |
| 0 | 四个先行实验；搭 HumDial、EIBench 和人评流程；测 1.0 基线 | 不超过 4 张卡 | 约 1 周 |
| 1 | S0–S2，9B | 1 个节点 | 2–3 周 |
| 2 | S3，9B，出第一版 | 1 个节点 | 2–3 周 |
| 3 | S4 talker，与 1、2 并行 | 4 张卡 | 4–6 周 |
| 4 | 27B 放大 | 1 个节点，可能要 2 个 | 2–3 周 |

**主要风险与回退**

| 风险 | 回退 |
| --- | --- |
| AuT 流式蒸馏后事件能力掉得多 | 保留 Nemotron，旁边并联小事件分支 |
| 答案监督挤占内容理解（DuplexJev 里掉 6–10 分） | 调混合比例；副语言任务只在 S2 做，S3 用回放保持 |
| 27B 实时并发不够 | 160 ms 时钟，或换 MoE 底座，或 27B 只当后端 |
| talker 忽略声学上下文 | 条件随机丢弃；不行再上低维表达意图瓶颈 |
| 拿不到双工训练代码 | 在 `open-audio-llm` 里补，约 1–2 周工程量 |
| Qwen4 的 n-gram 嵌入表对音频帧不友好，或 A800 上放不下 | 退回 Qwen3.8-27B 或 9B |

### 8.5 独立评审后的修改（2026-12-11）

8.4 的方案和实现代码请另一个模型（GPT 6.3 astra）独立调研并评审了一遍，原文见 [G 笔记](2026-12-11-fullduplex-next-gen-survey/G-independent-review.md)。它的结论是：骨架可以保留，但不能按原配方直接开多卡长训。我回到代码和原文逐条核对了它列为“必须改”的部分，采纳情况如下。

**已经改掉的代码问题**（分支 `feat/duplex-thinker`，提交 `58fc184`，都补了测试或冒烟）：

| 问题 | 后果 | 处理 |
| --- | --- | --- |
| 多卡蒸馏时数据没有分片 | 每张卡按相同顺序读同一批数据，4 卡等于只用了 1 卡的数据量 | 交给 accelerate 分片；按两个进程模拟，两边不重叠、合起来覆盖全部 |
| 两帧一块的对照臂会读到批内补零 | 较短样本的最后一帧受同批其他样本影响 | 屏蔽补零帧 |
| 蒸馏每轮都裁同一段 | 长录音永远只用到同一个 30 秒 | 训练每次随机裁，验证固定 |
| 连接器可能被冻结在随机初值 | 不给对齐检查点、学习率又是 0 时不报错 | 这种情况直接报错 |
| “无前瞻”的说法不严格 | mel 取帧要读下一块开头 40 个采样点（2.5 毫秒） | 文档写明；默认延后一帧时已包含这段等待 |
| 开口、收尾 token 权重 20，让话正样本权重 20 | 权重 20 约等于把得分抬高 3，是 1.0 解码时开口偏置的两倍，有抢话风险；1.0 的让话阈值也不能照搬 | 默认值改回 1.0 论文的做法（只降填充符），加权改成对照 |

**方案上的修改**：

| 修改 | 原因 |
| --- | --- |
| 有卡之前先做探针对比：冻结 Nemotron 3.5、AuT 原版、AuT 96 切块、AuT 因果版，各接一个线性分类器，比声音事件、情绪和中英识别 | 第 4 节的两个关键判断借的是别人论文里别的编码器的数字（DuplexJev 用 Qwen3-ASR-0.6B，Spark-Audio 比的是 Whisper）。这个实验只要几个 GPU 小时，直接回答“换编码器到底值不值” |
| 蒸馏前先核对老师 | 96 切块的老师不是原版设置，要先确认它在识别和事件上没有变差 |
| 蒸馏数据量分两个数记：实际听过的小时数、不重复的小时数。先比 0、约 500、1,500 小时，差距还在缩小再加 | 原示例配置（4 卡、每卡 8 条、3 万步）是 8,000 小时的曝光量，不等于 5,000 小时不重复数据；MagicData-RAMC 等来源的可用时长也要按实际算 |
| “听”这一段加退出条件：内容问答不能掉，约三分之二的样本用内容任务回放 | DuplexJev 表 3：情绪训练后真实语音事实题掉 6 到 17 分 |
| Qwen4 不作为承诺交付，先过三关 | 环境（要 transformers 5.26 开发版）；输入接口（必须显式传 `ple_input_ids`，否则它会拿连续向量去反查词表；填充符 248044 同时是它的 EOS，会切断 n-gram 历史）；显存（BF16 约 103 到 106 GiB，单张 80 GB 放不下） |
| 9B 也要另建环境 | 仓库环境的 transformers 是 4.57.6，不认识 Qwen3.5；1.0 的服务用 5.14.1 |
| 评测用配对比较 | 基线用同一套回放、同一个判分模型重测；FDB v3 如果只有 100 题，52 分的 95% 区间约 42 到 62，60 分不足以单独证明提升 |
| 评测集补充 | ECHO（中文，同一句插话该不该让）、MultiPartyTurnBench（多人）、FDB v2（多轮） |
| 撤回 3.2 里“VoiceChat 说明单纯加量补不上听和说”的说法（原文已更正） | 它的编码器是英语版 Nemotron，和 1.0 不是同一个；没报情绪和事件结果不等于做不到 |

**没有采纳或暂缓的**：

| 意见 | 处理 |
| --- | --- |
| 先在 1.0 的 9B 上只换监督、只训读出门，再决定换不换编码器 | 部分采纳。上面的探针对比回答的是同一个问题，而且不需要 1.0 的训练代码。只训读出门（BRIDGE，[2612.07578](https://arxiv.org/abs/2612.07578)）放进双工阶段做对照，不作为前置条件 |
| 让话损失的帧范围按 1.0 推理“能触发的帧”重建 | 暂缓。差别是每轮开口那一帧多算一个负例，已记在指南的未验证清单里 |
| 多卡时损失按全局 token 数归一 | 不改。各卡按自己的批归一再平均是惯常做法 |
| 真实双轨对话逐帧打标签的流程、Talker 四臂对比 | 方向认可。前者等听审结果和数据许可的决定，后者等 Talker 负责人确定 |

评审新指出、此前调研没有覆盖的工作：BRIDGE [2612.07578](https://arxiv.org/abs/2612.07578)、冻结底座的词级双工 [2611.14774](https://arxiv.org/abs/2611.14774)、ASR 编码器的韵律信息逐层丢失 [2611.02602](https://arxiv.org/abs/2611.02602)、ECHO [2609.17360](https://arxiv.org/abs/2609.17360)、MultiPartyTurnBench [2610.20172](https://arxiv.org/abs/2610.20172)、FD-VAD [2609.35791](https://arxiv.org/abs/2609.35791)。我只抽查了前三篇的摘要，其余没有逐条复核。

## 9. 需要你定的事

| 事项 | 背景 | 我的建议 |
| --- | --- | --- |
| 骨架 | 保留“80 ms 并行 + 文本 Thinker + 解耦 talker”，还是换 omni 底座 | 保留；omni 底座只跑对照臂 |
| GPU 配额 | ACP 40 张卡被 ASR 线占满；主线需要一个节点常驻，先行实验要 4 张卡 | 先行实验用开发机空着的 4 张；主线开始前从 ASR 线腾一个节点 |
| 训练代码 | 双工阶段的训练代码不在本机，也不在公开仓库 | 已定（12-11）：不找 AmphionLive 同事，按公开做法自己实现，代码在本地分支 `feat/duplex-thinker` |
| 是否开源、用哪些数据 | DuplexConv、SmoothConv、MultiTalk、Emilia-NV、Seamless 都是非商用许可；用自家 AmphionASR 的编码器等于公开它的一部分 | 先行实验不受影响；主线选数据前定 |
| 这份文档放哪 | `open-audio-llm` 是公开仓库，本文含缺陷分析和路线 | 目前只在本地分支，没有推送 |

## 10. 未核实与风险

- **厂商自报**：Sophon v2 的全部评测数字；Qwen-Audio-3.1 的自测（与我们论文的实测冲突）；MOSS-TTS-Realtime 的延迟和“上下文有用”；SASLM 超过 Qwen3-Omni 的结论。
- **编码器类比**：DuplexJev 用的是 Qwen3-ASR-0.6B 编码器，不是我们的 Nemotron 编码器。结论能否迁移要等 E1、E2。
- **发布状态未核**：D2、DuplexSLA 的代码和权重；Fun-Audio-Chat 的双工版和 30B 权重；Spark-Audio 编码器权重；DuplexDrama、EChat-200K 数据。
- **日期和规格是二手信息**：Qwen3.5 / 3.8 各尺寸的发布日期；Gemini 4 Live、Grok Voice 3.0、Phonic 1.1 的榜单数字。
- **没有估出来的**：27B 在 80 ms 时钟下的训练时长和推理并发。AmphionLive 论文没有披露 9B 的训练时长，需要实测。
- **本文更正分项笔记的两处**：F 笔记说本地 SmoothConv 只有 27 小时，实际登记是 100.5 小时（是我给子调研的背景写错了）；F 笔记写 MagicData-RAMC 180 小时，本地登记是 403.5 小时（多个版本合计）。
- B 笔记写 GPT-Live 官方发布页拿不到；后来已取到并读了全文，见 3.5。
- D 笔记没有采信“Qwen4-35B-A3B”；后来核实它已于 2026-12-03 发布，见 4.2.1。
- 各分项笔记末尾都有自己的未核实清单。

## 11. 主要来源

- 基线：AmphionLive [2612.13684](https://arxiv.org/abs/2612.13684)、[GitHub](https://github.com/AmphionTeam/AmphionLive)
- 同路线：VoiceChat-11B [2609.21967](https://arxiv.org/abs/2609.21967)；Sophon-Realtime v2 [GitHub](https://github.com/adventists-ai/sophon-realtime)、[2612.12517](https://arxiv.org/abs/2612.12517)；StepAudio 3 [2609.14005](https://arxiv.org/abs/2609.14005)；Qwen-Audio-3.1-Realtime [2609.25176](https://arxiv.org/abs/2609.25176)
- 其他架构：Moshi [2410.00037](https://arxiv.org/abs/2410.00037)；PersonaPlex [2602.06053](https://arxiv.org/abs/2602.06053)；MiniCPM-o 4.5 [2604.27393](https://arxiv.org/abs/2604.27393)；Gander [2609.08977](https://arxiv.org/abs/2609.08977)；Realtime-Venus [2609.13814](https://arxiv.org/abs/2609.13814)；D2 [2610.17124](https://arxiv.org/abs/2610.17124)；Haru [博客](https://blog.higurashi.ai/melte/haru4b/)
- 闭源前沿：TML [博客](https://thinkingmachines.ai/blog/interaction-models/)；Boson [博客](https://www.boson.ai/blog/higgs-realtime-duplex)；[Artificial Analysis 语音到语音榜](https://artificialanalysis.ai/speech-to-speech)
- 听：DuplexJev [2610.02638](https://arxiv.org/abs/2610.02638)；Spark-Audio [2610.31292](https://arxiv.org/abs/2610.31292)；[2609.05871](https://arxiv.org/abs/2609.05871)；[2608.19211](https://arxiv.org/abs/2608.19211)；[2609.00727](https://arxiv.org/abs/2609.00727)；Qwen3-Omni [2509.17765](https://arxiv.org/abs/2509.17765)
- 说：SASLM [2604.11424](https://arxiv.org/abs/2604.11424)；[MOSS-TTS-Realtime 模型卡](https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_realtime_model_card.md)；[Sesame CSM](https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice)；JoyAI-Talker [2608.01119](https://arxiv.org/abs/2608.01119)；标签实现率 [2611.35660](https://arxiv.org/abs/2611.35660)
- 评测：FDB v1 [2503.04721](https://arxiv.org/abs/2503.04721)、v1.5 [2507.23159](https://arxiv.org/abs/2507.23159)、v2 [2510.07838](https://arxiv.org/abs/2510.07838)、v3 [2604.04847](https://arxiv.org/abs/2604.04847)；HumDial-FDBench [2604.21406](https://arxiv.org/abs/2604.21406)；HumDial-EIBench [2604.11594](https://arxiv.org/abs/2604.11594)；τ-Voice [2603.13686](https://arxiv.org/abs/2603.13686)；τ-Multilingual [2609.35820](https://arxiv.org/abs/2609.35820)；Hear2Act [2608.19515](https://arxiv.org/abs/2608.19515)；SPEARBench [2607.05365](https://arxiv.org/abs/2607.05365)；Joi-Bench-Task [2611.12118](https://arxiv.org/abs/2611.12118)
- 数据：腾讯合成 harness [2609.28806](https://arxiv.org/abs/2609.28806)；Agentic-DuplexGen [2608.16053](https://arxiv.org/abs/2608.16053)；DuplexChat [2607.04941](https://arxiv.org/abs/2607.04941)；[Open Yap 1K](https://theagenticdatacompany.com/open-yap-1k)；DuplexDrama [2609.12872](https://arxiv.org/abs/2609.12872)；StreamAudio-2M [2606.05121](https://arxiv.org/abs/2606.05121)；Emilia2 [2611.13614](https://arxiv.org/abs/2611.13614)

抓取的原文文本缓存在本机 `scratch/fd-survey/txt/`（约 400 个文件），没有进仓库。
