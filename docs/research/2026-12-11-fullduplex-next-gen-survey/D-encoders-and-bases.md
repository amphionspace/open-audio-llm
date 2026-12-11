# D：感知侧编码器 / tokenizer 与可选底座调研（2026-12-11）

约定：每条事实后跟来源；只见二手来源标“（未核实）”；找不到写“未披露/未找到”。“推断”单独标注。原文抓取存于 `/workspace/workspace/mingdong/scratch/fd-survey/txt/d-*.txt`。

---

## Part 1  Q1：输入侧（编码器 / tokenizer）

### 1.1 一句话结论（先看这里）

- **事实**：对“ASR 编码器丢了副语言信息”这个前提，最新证据并不支持“信息已被丢掉”。DuplexJev（arXiv 2610.02638）用冻结的 Qwen3-ASR-0.6B 编码器末层做线性探针，性别 97.5%、四类情绪 92.5%；但把它接到冻结 LLM 上、用转写蒸馏训练连接器，性别只有 55%、情绪 27%（接近随机）。改用“答案 token 交叉熵”训练 21M 参数的连接器后，性别/情绪都到约 90%，内容问答只掉 1 分。来源：https://arxiv.org/html/2610.02638
- **事实**：NAVER 的对照（Where Does the Sound Go?，arXiv 2609.05871）在同一个 Qwen3.5-4B 管线里，把 Whisper-Tiny/Small 换成 EnCodec / DAC-VAE / WavTokenizer，情绪与声音事件并没有变好，Whisper 反而全面领先；信息在 LM 最后一层仍线性可分，瓶颈在“读出”。来源：https://arxiv.org/html/2609.05871
- **事实**：真正在“事件 + 副语言”上更强的是**训练目标带了这些任务**的编码器（Spark-Audio 编码器、Step-Audio 2 编码器、AF-Whisper、Qwen3-Omni AuT），而不是换成 codec。
- **推断**：对我们（冻结流式 FastConformer ASR 编码器）最便宜的第一步是：**不换编码器，先加一个用副语言/事件目标训练的轻量分支或改训练目标**（见 1.5、1.6）；是否要换编码器，取决于 Nemotron 编码器末层探针结果（我们自己要先跑，文献里没有）。

### 1.2 候选编码器 / tokenizer 总表

| 编码器 | 结构 / 参数 | 帧率 | 流式与延迟 | 训练数据与目标 | 许可证 / 权重 | 副语言 / 事件 / 说话人证据 |
|---|---|---|---|---|---|---|
| **Nemotron-Speech-Streaming-en-0.6b**（我们当前同族） | cache-aware FastConformer + RNN-T，0.6B | 80 ms 一帧（见 VoiceChat 论文 8x 下采样） | chunk 80/160/560/1120 ms 可选，推理时切换 | ~530k 小时英文 ASR | nvidia-open-model-license，权重公开 | 未找到针对该编码器的情绪/事件探针（未披露） |
| **Qwen3-Omni AuT** | attention-encoder-decoder，编码器约 0.6B（表中 650M） | 12.5 Hz | 动态注意力窗口 1–8 s，支持 prefill 缓存；非低右看 | 从零训 2000 万小时监督音频：80% 中英伪标 ASR、10% 他语 ASR、10% 音频理解 | 随 Qwen3-Omni 以 Apache 2.0 公开 | 在 Spark-Audio 的统一对照里（Qwen3-4B + 仅训适配器）：8 个音频理解集平均约 54.5%，比 Whisper large-v3（约 33.5%）高约 21 pp（由文中差值推算）；情绪（CASIA）/性别 AuT 优于 Spark 编码器 |
| **Qwen3.5-Omni AuT** | 同族，规模未披露 | 6.25 Hz | chunk 式流式 | 4000 万小时 Qwen3-ASR 生成的音频-文本对，>20 语种 | 仅见 API 与 demo，权重未见公开 | 无编码器单独数字 |
| **Qwen3-ASR 编码器** | AuT 编码器 300M（1.7B 版）/180M（0.6B 版） | 12.5 Hz | 动态窗口 1–8 s；流式 2 s chunk；WER 2.69→3.33（1.7B，离线→流式） | ~4000 万小时伪标 ASR，30 语种 + 22 中文方言 | Apache 2.0，权重公开 | DuplexJev 探针：冻结 0.6B 编码器末层 性别 97.5%、情绪 92.5% |
| **Spark-Audio 1.0 编码器**（科大讯飞） | Whisper large-v3 结构，0.65B | 50 Hz，适配器降到 12.5 Hz | 同一套参数支持流式/非流式（右看未披露） | 表示增强 BEST-RQ 自监督（最多 1300 万小时）→ 多语 ASR → 多任务（ASR+性别/年龄/情绪/声音事件） | 未见权重发布（仅在线体验页）（未核实） | 与 Whisper-v3/AuT 同一 Qwen3-4B + 仅适配器训练对照：8 集平均 61.49%，比 Whisper 高 28.00、比 AuT 高 6.95；声音/场景 4 集比 AuT 高 16.72 pp；情绪 CASIA 比 AuT 低 7.5 pp，性别低 17.3 pp |
| **Step-Audio 2 编码器** | 编码器冻结，参数量未披露；整体 8.32B（二手） | 25 Hz → 适配器 12.5 Hz | 未披露流式右看 | 预训练任务含 ASR、年龄性别预测、声音事件检测等 | mini / mini-Base：Apache 2.0；完整 Step-Audio 2 未开放 | StepEval-Audio-Paralinguistic 平均：Step-Audio 2 83.09，mini 80.00（性别 100、年龄 94） |
| **AF-Whisper（Audio Flamingo 3 / Next）** | Whisper large-v3 编码器 + 解码器，用音频 caption 训练 | Whisper 50 Hz，适配器未细查 | 30 s 非重叠窗，非流式 | 语音+声音+音乐联合 caption 训练；AF-Next 约 100 万小时 | NVIDIA OneWay 非商用，仅研究 | 在 AF3 论文评测 IEMOCAP、CochlScene 等（具体数字未逐项核） |
| **Kimi-Audio 输入** | 双路：GLM-4-Voice 式离散语义 token（12.5 Hz，Whisper 里插 VQ）+ 连续 Whisper 特征（50 Hz，经适配器下采样） | 12.5 Hz | 论文称按 1 s chunk 做流式解码（输出侧） | 1300 万小时音频预训练 | 论文写开源；许可证未在本次核到 | 混合“离散语义 + 连续声学”是其对副语言的设计，论文未给专门探针 |
| **MiMo-Audio-Tokenizer** | 1.2B Transformer 编码器-RVQ-解码器，双向注意力 | 25 Hz，8 层 RVQ（200 token/s），LLM 侧 patch 后 6.25 Hz | 编码器双向，非流式 | 1000 万小时从零训，重建 + 音频到文本（A2T）联合 | MiMo-Audio-7B-Instruct 为 MIT | MiMo-Audio-7B-Base 在 MMAU 66.0（语音 67.6、声音 65.2、音乐 65.3），高于 Step-Audio2-mini-base 60.3 |
| **MiniCPM-o 4.5 编码器** | Whisper-medium | 约 10 个特征/秒（Venus 论文）；duplex 以 1 s 为决策周期 | 流式 chunk 式 Whisper | 来自 MiniCPM-o 4.5 | Apache 2.0 | 无单独探针；Gander/Venus/LWS 都沿用它 |
| **Dasheng / MiDashengLM / DashengTokenizer**（小米） | MAE 自监督 ViT，Dasheng 0.6B/1.2B；Tokenizer 以其为语义骨干并“注入声学” | 25 Hz | 未披露流式 | 27 万小时（Dasheng）；MiDashengLM 用 caption 而非 ASR 对齐 | 论文 CC BY；权重许可证未核（未核实） | DashengTokenizer 在 X-ARES 22 项线性评测中 CREMA-D、RAV（情绪）、LibCnt 等取得最好成绩 |
| **BEATs / EAT** | 事件类自监督编码器 | — | 非流式 | AudioSet 级 | 未逐项核 | 本次只取到摘要页，未读全文（未核实），仅列名 |
| **SALMONN 双编码器** | Whisper（语音）+ BEATs（事件）→ 窗口级 Q-Former | — | 非流式 | — | — | 摘要页：旨在通用听觉；本次未读全文数字（未核实） |
| **Mimi** | 流式 codec，8 层 RVQ，第 1 层蒸馏 WavLM | 12.5 Hz，1.1 kbps | 因果，首帧 80 ms | — | 公开 | 17 codec 探针研究（2610.20955）：性别最浅就能恢复，年龄/音质需更深码本，情绪、口音、非语言声音居中——即只取前几层码本会丢副语言 |
| **XCodec2 / BiCodec / DualCodec** | XCodec2：Wav2Vec2-BERT 语义 + FSQ，单码本；BiCodec：wav2vec2 语义 token 50 TPS + 全局 token；DualCodec：12.5/25 Hz | 50 / 50 / 12.5-25 Hz | 未披露因果（未核实） | 偏 TTS | 论文页 CC BY-NC-SA（XCodec2）；权重许可证未核 | 主要面向合成，无情绪/事件探针；仅 17 codec 探针研究涉及 DualCodec |
| **UniAudio-Token**（腾讯，2605.31521） | 以 whisper-large-v3 初始化，单码本 8192 | 25 Hz | 非流式（未提及） | 用“语言内容 + 声音属性（年龄、性别、情绪、口音等）+ 场景”结构化 caption 监督 | 开源代码与权重（链接在论文） | 在 ESC-50 token 聚类上是唯一轮廓系数为正的；LLM 评测 MMAU/MMAR/MMSU 优于单码本基线（未抄数字） |
| **PE-AV（Meta Perception Encoder 音频版）** | PE 视觉 + DAC-VAE 音频特征 + ModernBERT，大约 0.9B–2.2B | PE-A-Frame 为帧级 | 非流式，音视频对比学习 | 约 1 亿级音视频对 | 2025-12-16 发布，权重在 HF（许可证未核） | 面向音频-文本检索/事件检测，没有情绪探针（未找到） |
| **UniAE-MoE**（2609.39199） | 融合 Qwen2-Audio 与 AF3 两个编码器的 MoE | — | 非流式 | — | CC BY 论文 | Interspeech 2026 音频编码器挑战赛表现好（细节未读） |
| **JASPER**（2609.27260） | 联合音频/语音预训练编码器 | — | — | — | — | 仅见检索摘要（未核实） |

注：Qwen3-Omni AuT 一行的“+21.05”由我对 Spark 论文的 28.00 与 6.95 相减得到，应为 **Whisper 平均 33.49%，AuT 平均 54.54%**，即 AuT 比 Whisper-v3 高约 21.05 pp（推算，非原文数字）。来源：https://arxiv.org/html/2610.31292v1

主要来源：
- Spark-Audio 1.0：https://arxiv.org/html/2610.31292v1
- Qwen3-Omni：https://arxiv.org/html/2509.17765 ；HF：https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
- Qwen3.5-Omni：https://arxiv.org/html/2604.15804v1
- Qwen3-ASR：https://arxiv.org/html/2601.21337v2
- Step-Audio 2：https://arxiv.org/html/2507.16632 ；https://huggingface.co/stepfun-ai/Step-Audio-2-mini
- AF3：https://arxiv.org/html/2507.08128 ；AF-Next：https://arxiv.org/html/2604.10905v1 ；https://huggingface.co/nvidia/audio-flamingo-next-hf
- Kimi-Audio：https://arxiv.org/html/2504.18425
- MiMo-Audio：https://arxiv.org/html/2512.23808v1 ；https://huggingface.co/XiaomiMiMo/MiMo-Audio-7B-Instruct
- Nemotron streaming ASR：https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b
- Dasheng：https://arxiv.org/abs/2406.06992 ；MiDashengLM https://arxiv.org/html/2508.03983v1 ；DashengTokenizer https://arxiv.org/html/2602.23765
- Mimi：https://arxiv.org/html/2410.00037 ；codec 探针 https://arxiv.org/html/2610.20955
- XCodec2：https://arxiv.org/html/2502.04128 ；BiCodec：https://arxiv.org/html/2503.01710
- UniAudio-Token：https://arxiv.org/html/2605.31521 ；AffectCodec（情绪保留 codec）：https://arxiv.org/html/2605.11098
- PE-AV：https://arxiv.org/html/2512.19687v1 ；UniAE-MoE：https://arxiv.org/html/2609.39199 ；SALMONN：https://arxiv.org/abs/2310.13289 ；BEATs：https://arxiv.org/abs/2212.09058 ；EAT：https://arxiv.org/abs/2401.03497

### 1.3 “ASR 编码器 vs 通用编码器 vs codec token”直接对照

1. **Spark-Audio 论文 Sec.5（最直接）**：同一个 Qwen3-4B，仅训适配器，比较 Whisper large-v3、Qwen3-Omni AuT、Spark 编码器。Spark 编码器 8 集平均 61.49%，AuT 54.54%，Whisper 33.49%（后两项由文中差值推算）。声音/场景（ESC-50、NonSpeech7K、CochlScene、TUT）Spark 比 AuT 平均高 16.72 pp，年龄高 13.50 pp；情绪与性别 AuT 反而更好或持平（情绪自有集都是 30.77%，CASIA 差 7.5 pp，性别差 17.3 pp）。含义：**“带副语言/事件任务的监督”能显著拉升事件和年龄，但情绪绝对值仍很低**（30% 量级），说明编码器侧不是全部。来源：https://arxiv.org/html/2610.31292v1
2. **NAVER（2609.05871）**：Whisper-Tiny/Small vs EnCodec/DAC-VAE/WavTokenizer，同一 Qwen3.5-4B，任务为 ASR、情绪（MELD、IEMOCAP S5）、声音 caption。Whisper 在所有任务族平均领先；最好的编码器在情绪和 caption 上仍有很大空间；线性探针（如 IEMOCAP 69%）远高于最终选择题准确率，差距可达 83 pp（NSynth）；仅更新约 1–2.6 万个标量的“读出对齐”就能恢复 30–42 pp。**注意：用的是很小的 Whisper（Tiny/Small），不能外推到大编码器。** 来源：https://arxiv.org/html/2609.05871
3. **DuplexJev（2610.02638）**：见 1.1，证明瓶颈在**连接器训练目标**（转写蒸馏的老师听不到声音）。来源：https://arxiv.org/html/2610.02638
4. **Represented but Ignored（2608.19211）**：在 Qwen2.5-Omni-7B、Phi-4-multimodal、AF3、DeSTA2.5 上做分层探针：三个 Whisper 塔模型的编码器/投影输出保留了韵律与情感对比；Phi-4 的 conformer 在投影前削弱了同内容情绪（唯一真正的感知失败）；主要失败是 LLM 内部“有但没用上”。来源：https://arxiv.org/html/2608.19211
5. **codec 侧**：17 个多码本 codec 的探针（2610.20955）显示副语言随码本深度逐层出现，只用浅层码本会丢；AffectCodec（2605.11098）专门说明“常规 codec 在量化中会损失情绪线索”，要加情绪引导目标。来源：https://arxiv.org/html/2610.20955 ；https://arxiv.org/html/2605.11098

**推断**：codec token 做输入对 LLM 并无副语言优势（NAVER 对照），且帧率/码本层数要付代价（MiMo 8 层 RVQ 25 Hz 需 patch 压到 6.25 Hz 才可喂 LLM）；连续特征 + 带副语言目标的监督更划算。

### 1.4 “冻结 ASR 编码器旁加轻量副语言/事件分支”的现有做法

- **Dual Information SLM（arXiv 2508.08095）**：冻结 Whisper 与冻结 LLM，只训两个异构适配器——副语言适配器（自适应池化成定长嵌入）+ 语言适配器（时间下采样）；只训适配器、数据与参数都省；局限：若编码器本身已丢细节，适配器恢复不了。来源：https://arxiv.org/html/2508.08095
- **DuplexJev**：冻结编码器 + 3.2M 融合块（跨层交叉注意力，融合 3 层编码器输出）+ 17.8M 投影，共 21.1M 可训参数；连接器 A 用 8×H200、B 用 8×A800；情绪/性别 ~90%。来源：https://arxiv.org/html/2610.02638
- **XY-Tokenizer（ACL 2026）**：两条并行分支均由 Whisper 编码器初始化，语义分支冻结、声学分支可训来捕捉副语言（二手搜索摘要，未读原文）（未核实）。
- **SALMONN 式**：Whisper + BEATs 并联，窗口级 Q-Former；是“事件编码器”并联的经典做法（本次只读到摘要，未核实效果数字）。
- **Kimi-Audio**：离散语义 token + 连续 Whisper 特征并联，同样是“语义 + 声学”双路输入。来源：https://arxiv.org/html/2504.18425
- 未找到：专门对“流式 FastConformer ASR 编码器 + 旁路事件分支”做的公开消融。**（未找到，不推断结果。）**

### 1.5 已有全双工模型里谁感知情绪/环境声，输入侧是什么

| 模型 | 输入侧 | 副语言/环境声 | 来源 |
|---|---|---|---|
| NemotronLabs VoiceChat 11B | 流式 FastConformer（来自 Nemotron-Speech-Streaming-en-0.6b）+ Nemotron Nano v2 9B | 未声称；模型卡与论文都未提情绪/事件 | https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B ；https://arxiv.org/html/2609.21967 |
| MiniCPM-o 4.5 / Gander / Realtime-Venus | 流式 Whisper-medium（MiniCPM-o 4.5 沿用） | Gander 论文称同一声学流承载“环境场景与用户语音”，并训练了“非定向环境输入下保持沉默”的数据；无情绪专项数字 | https://arxiv.org/html/2609.08977 ；https://arxiv.org/html/2609.13814v2 |
| JoyAI-Talker（京东） | ASR 预训练的 AED 编码器 + MLP 投影 + 48.9B-A3.3B MoE，8x 下采样 | **PAER 框架**：Thinker 先从音频抽取性别/年龄/情绪，再进 CoT；报告在 AIR-Bench（年龄、性别）与 MER2025（情绪）上的感知成绩（数字未抄）；论文自述当前感知聚焦语音与说话人属性，缺少通用声音事件/环境声理解，列入未来工作；编码器为 ASR 预训练 AED，8x 下采样到 12.5 Hz | https://arxiv.org/html/2608.01119 |
| D2（MIT） | Qwen3-Omni AuT，蒸馏成流式学生 | 蒸馏数据中加入 AVQA 非语音事件来保留通用音频理解 | https://arxiv.org/html/2610.17124 |
| UAF（阿里） | 流式 600 ms chunk，Qwen3-Omni 变体 | 目标是 VAD/说话人/ASR/QA，环境噪声鲁棒；摘要未提情绪 | https://arxiv.org/abs/2604.19221 |
| Listen-Write-Speak（LWS） | 流式 Whisper-medium + Qwen3-8B | 无情绪设计 | https://arxiv.org/html/2606.07547v1 |
| Sophon-Realtime | 自称“hear your tone and speak with one”（听语气并以语气回应） | 见 Part 2 | https://github.com/adventists-ai/sophon-realtime |

另见：“Steering Follows Geometry, Not Labels”（2610.08887）研究了某全双工模型里的情绪方向，本次只拿到参考文献，未读正文（未核实）。

### 1.6 Q1 排序建议（**推断，非文献结论**）

| 优先级 | 方案 | 理由 | 风险 |
|---|---|---|---|
| 1 | **保留冻结流式 ASR 编码器；先做末层/中间层探针，再在连接器侧加“答案 token 监督”的副语言/事件训练（DuplexJev 式）**，并行加一个小事件分支 | DuplexJev 证明瓶颈在目标而非编码器；21M 参数、8 卡 A800 级可做；不改延迟 | 我们的 Nemotron 编码器是否也保留 92% 级的情绪信息未知，需先自测；事件类（笑声、环境声）该编码器只见过英文 ASR 数据，可能不足 |
| 2 | **并联一个小型流式事件/副语言编码器**（例如把 BEATs/Dasheng 类或 Spark 式多任务编码器做成因果版，12.5 Hz 与 ASR 流时间对齐后拼接/交叉注意力） | 与 SALMONN、Kimi-Audio 同思路；不动已验证的 ASR 路径 | 无公开的流式因果版开源权重可直接用（未找到）；需自己蒸馏，可参考 D2 的编码器蒸馏（2 小时/4 卡级） |
| 3 | **换成 Qwen3-ASR/AuT 类编码器（中文更强，Apache 2.0）并做流式蒸馏** | 中文识别、噪声鲁棒更好；已有 12.5 Hz、1–8 s 动态窗口；D2 已示范把 AuT 变成 80 ms 流式学生 | 需解决右看：原生是 1–8 s 窗口，蒸馏后 VoiceBench 仍可比较；训练量见 Part 2 的 D2 |
| 4 | 换成 codec token（Mimi/XCodec2/MiMo tokenizer） | 仅在需要同一 token 做输入输出时才值得 | 文献不支持其副语言/事件更好（NAVER 对照）；MiMo tokenizer 双向、非流式 |

---

## Part 2  Q2：可选底座

说明：“自报”= 厂商 README / 论文自述、未经独立复现。日期以一手来源为准，二手来源标（未核实）。

### 2.1 语音 / omni 底座对照表

| 模型 | 发布时间 | 参数 | 许可证（商用 / 再分发微调权重） | 音频输入（副语言/事件证据） | 音频输出 | 原生流式 / 双工 | 微调代码 | 推理资源 |
|---|---|---|---|---|---|---|---|---|
| **Sophon-Realtime v2**（Adventists AI） | 2026-12-08 | 29B（27B 脑 + 2B 语音模型）；脑 DuplexJev-27B = Qwen3.8-27B + 冻结语音编码器 + MLP 连接器 | Apache-2.0（HF 卡与 README） | 自报“副语言理解”11 个公开集平均 51.5，高于 GPT-audio-1.5 的 40.9；语调 91.9、重音 96.0（自报，未独立复现） | 有，自带 TTS，可零样本克隆；首字约 0.25 s（H100，自报） | **原生全双工**；中英完整支持，另 12 种语言自报可用 | README：用 ms-swift 做 LoRA，32B 脑可在 1×80 GB 上训，4B 脑 1×24 GB | 1×80 GB 全精度；4bit 32 GB |
| **MiniCPM-o 4.5** | 模型卡新闻最晚 2026-02-06；论文 arXiv 2604.27393 | 9B（SigLip2 + Whisper-medium + CosyVoice2 + Qwen3-8B） | Apache-2.0 | 编码器是 0.3B 流式 Whisper-medium，10 token/s；论文含情绪/风格控制 TTS 评测（ESD、Expresso）；无副语言理解专项数字（未抄到） | 有（流式，CosyVoice2 系，情绪/风格可控） | **原生全双工**，1 s 级 chunk；同一模型可切回半双工 | 模型卡：LLaMA-Factory、SWIFT 微调 | 边缘端 <12 GB RAM（论文）；int4/GGUF |
| **Qwen3-Omni-30B-A3B**（Instruct/Thinking/Captioner） | arXiv 2509.17765（2025-09） | 30B-A3B MoE，AuT 约 0.6B | Apache-2.0 | AuT 通用编码器；论文称在 32 个开源基准上 SOTA（逐项数字未抄）；Captioner 可做通用音频 caption | 有，Talker 多码本流式；冷启动首包 234 ms（音频） | **半双工**（chunk 式 prefill + 流式输出） | 官方 README 未见专门微调脚本（未找到） | BF16 最低约 78.85 GB 起（模型卡表），关 Talker 省约 10 GB |
| **Qwen3.5-Omni**（Flash/Plus） | arXiv 2604.15804（2026-04） | 数百 B 级（Plus） | 论文仅给 API 与 demo，**未见权重** | AuT 4000 万小时、6.25 Hz | 有，流式 | chunk 流式 | — | — |
| **NemotronLabs VoiceChat-11B** | 2026-08-03 | 11B（FastConformer 0.6B + Nemotron Nano v2 9B + 977M TTS） | OpenMDW-1.1（宽松，细则需法务读） | 无副语言/事件宣称；编码器沿用英文 ASR 编码器 | 有，22 kHz，单一 “Aria” 声音（二手） | **原生全双工**，80 ms 倍数 chunk，工具调用 | NeMo 代码分支 | 单 H100；论文训练用 64 GPU（8 节点），约 55 万小时音频；**仅英文** |
| **Fun-Audio-Chat-8B** | 2025-12-23 | 8B；30B-A3B 与 Duplex 变体在论文中 | 8B：Apache-2.0；30B 与 Duplex 权重未见发布（二手/未核实） | Whisper-large-v3 编码器；评测含 MMAU、MMSU、VStyle、语音共情 DPO（数字未抄） | 有（5 Hz 骨干 + 25 Hz 精修头） | 8B 半双工；论文有 Duplex 变体 | **训练与推理代码已开源** | 推理 ~24 GB；训练 4×80 GB（README） |
| **MiMo-Audio-7B**（Base/Instruct） | arXiv 2512.23808（2025-12） | 7B（MiMo-7B-Base）+ 1.2B tokenizer | MIT | MMAU 66.0（Base），语音/声音/音乐均衡 | 有（RVQ 8 层生成） | 非双工 | 未专项核查 | 未核查 |
| **Kimi-Audio-7B** | arXiv 2504.18425（2025-04） | 7B（Qwen2.5-7B 起点） | MIT（代码源自 Qwen2.5 部分 Apache） | 模型卡列有 SER、声音事件分类；1300 万小时预训练 | 有，chunk 流式 detokenizer | 半双工 | 未专项核查 | 未核查 |
| **Step-Audio 2 mini** | arXiv 2507.16632（2025-07） | 8.32B（二手） | Apache-2.0（mini / mini-Base） | StepEval-Audio-Paralinguistic 平均 80.00（Step-Audio 2 为 83.09） | 有 | 半双工 | 未专项核查 | 未核查 |
| **Step-Audio 3 Realtime** | 2026-09-15（二手） | ~196B-A11B（二手） | 仅商业 API，未见权重（二手，未核实） | — | — | 全双工（论文） | — | — |
| **Audio Flamingo 3 / Next** | AF-Next arXiv 2604.10905 | Qwen2.5 系 7B 级 | NVIDIA OneWay **非商用**，仅研究 | AF-Next 在 LongAudioBench 73.9、MMAU-Pro Think 58.7（二手汇总，未核原表） | HF 检查点无语音输出 | 非流式 | — | — |
| **Ming-flash-omni 2.0**（Ant） | 2026-02-11（二手） | 100B-A6B | MIT | 有音频理解（Audio Context ASR、方言 ASR）；无副语言专项数字 | 有，语音+音效+音乐统一生成 | 流式视频对话（未见全双工声明） | — | 100B 级，8 卡才跑得动（推断） |
| **Nemotron 3 Nano Omni** | 2026-04-28（二手） | 31B-A3B | nvidia-open-model-agreement（商用可，非 OSI） | Parakeet 编码器；**仅英文**；输出只有文本 | 无语音输出 | 否 | — | 1×H100 80G BF16；FP8 单 L40S |
| **Gemma 4（E2B/E4B/12B）** | 2026-04-02（技术报告 2607.02770；Apache-2.0 见报告） | E2B 2.3B 有效、E4B 4.5B、12B | Apache-2.0 | E2B/E4B：305M USM 式 conformer，40 ms 帧；12B 无编码器，直接投影 40 ms 原始音频；用途描述是 ASR 与翻译，音频限 30 s；无副语言评测 | 无语音输出 | 否 | — | 端侧可跑 |
| **Voxtral Realtime** | 2026-02（arXiv 2602.11298） | 4B | Apache-2.0 | 仅 ASR（13 语种），因果编码器，延迟 80 ms 倍数，480 ms 与 Whisper 相当 | 无 | 原生流式 ASR | 论文称训练与推理代码已发布 | 消费级单卡（二手） |
| **Phi-4-multimodal** | 2025-02 | ~5.6B（未核） | MIT（二手） | Represented-but-Ignored 论文测过：其 conformer 在投影前削弱同内容情绪 | 无 | 否 | — | — |
| **Higgs Audio v3** | 2026 | 4B TTS | 研究/非商用（二手） | 主要是 TTS，未见开源理解模型 | 有（表达力强） | — | — | — |
| **D2（Qwen3-Omni-D2）** | arXiv 2610.17124（2026-10） | 同 Qwen3-Omni 30B-A3B（改造） | 论文页只给 demo，**未找到权重发布** | 蒸馏数据含 AVQA 以保通用音频理解 | 沿用 Talker | 全双工，80 ms chunk，VoiceBench 70.1；转场延迟 521 ms | — | 单卡 RTX PRO 6000 96 GB 即可实时 |

主要来源：Sophon https://github.com/adventists-ai/sophon-realtime ，https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B ，https://arxiv.org/html/2612.12517；MiniCPM-o 4.5 https://huggingface.co/openbmb/MiniCPM-o-4_5/raw/main/README.md ，https://arxiv.org/html/2604.27393；Qwen3-Omni 见 1.2；VoiceChat https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B ；Fun-Audio-Chat https://arxiv.org/html/2512.20156v1 ，https://github.com/FunAudioLLM/Fun-Audio-Chat ，https://huggingface.co/FunAudioLLM/Fun-Audio-Chat-8B ；Kimi-Audio https://huggingface.co/moonshotai/Kimi-Audio-7B-Instruct ；Step-Audio 2 mini https://huggingface.co/stepfun-ai/Step-Audio-2-mini ；Step-Audio 3 https://arxiv.org/pdf/2609.14005 （只读到检索摘要）；Ming https://huggingface.co/inclusionAI/Ming-flash-omni-2.0 ；Nano Omni https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning ；Gemma 4 https://arxiv.org/html/2607.02770v1 ；Voxtral https://arxiv.org/html/2602.11298 ；Higgs https://github.com/boson-ai/higgs-audio （许可细节来自搜索摘要）；Phi-4-mm https://huggingface.co/microsoft/Phi-4-multimodal-instruct （只见搜索摘要）；D2 https://arxiv.org/html/2610.17124。

### 2.2 强文本 LLM 底座（10B–40B，宽松许可，工具调用）

| 模型 | 发布 | 规模 | 许可证 | 备注 |
|---|---|---|---|---|
| **Qwen3.8-27B** | HF 卡存在；发布日 2026-08-14（二手） | 27B 稠密，原生视觉-语言，262k 上下文（可扩到 1M） | Apache-2.0 | 官方卡称强化编码/长程智能体；**Sophon-Realtime v2 的脑就是它**。https://huggingface.co/Qwen/Qwen3.8-27B |
| **Qwen3.5-27B** / 35B-A3B / 9B | 2026-02（二手） | 27B 稠密 | Apache-2.0；vLLM/SGLang 有 `qwen3_coder` 工具解析器（二手） | 官方卡指向更新版 Qwen3.6-27B。https://huggingface.co/Qwen/Qwen3.5-27B |
| **MiMo-V2.6-Distill-Qwen-9B** | 2026-09-21（二手） | 9B，Qwen3.5-9B SFT | MIT（卡）；底座 Apache-2.0 | 官方卡：Terminal Bench 2.1 37.1、Toolathlon-Verified 35.2，SWE Pro 44.6；称为“智能体 RL 研究起点”的 SFT 检查点。https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B |
| **DeepSeek-V4-Flash-0731** | 2026-07-31（二手） | 284B-A13B（二手） | MIT | 太大，8×A800 微调不现实（推断）；官方卡称 Toolathlon-Verified 70.3。https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 |
| Qwen3.8 其他尺寸 | 二手称仅 2.4T-A95B、27B、Flash-Next（~125B-A6B）三个开源；**没有 9B 或 35B**（未核实） | — | — | 另有“Qwen4-35B-A3B”单一博客说法，未核实，不采信 |

**推断**：10B–40B 区间里，Qwen3.8-27B 是目前能核实的最强宽松许可选择；9B 档用 MiMo-V2.6-Distill-Qwen-9B 或 Qwen3.5-9B；我们现有 MiMo-V2.6-Distill-9B 的路径可以平移。

### 2.3 把半双工底座改成全双工：花了多少

| 工作 | 底座 | 数据 | 算力 | 结果 | 来源 |
|---|---|---|---|---|---|
| **D2**（MIT） | Qwen3-Omni-30B-A3B（也做了 LLaMA-Omni 2） | Stage I 编码器蒸馏：LibriSpeech 约 338 h + AVQA 约 66 h，3 万步 batch 4；Stage II：InstructS2S-200K 约 380 h + SODA 约 200 h + AVQA 约 100 h，1 万步 batch 4，LoRA | Stage I 约 1.2–2.0 小时（2–4 卡）；Stage II 约 11–13 小时（2–4 卡）；卡为 RTX PRO 6000 96GB / L40S / H200（Appendix C，墙钟时间，非 GPU-小时） | 80 ms chunk 下 VoiceBench 70.1，高于 MiniCPM-o 4.5 约 9.1 分；TOR 99.2% / 99.5%；转场延迟 521 ms；去掉 Stage I 蒸馏，LLaMA-Omni 2-D2 的 VoiceBench 34.7→30.9 | https://arxiv.org/html/2610.17124 |
| **Gander**（腾讯混元） | MiniCPM-o 4.5 | 约 270 万条全双工/多模态/智能体样本（AmphionLive 论文表）；约 40% 为音视频 | 未披露 | VoiceBench AlpacaEval 72（MiniCPM-o 4.5 为 63）；论文称多模态理解比初始化仅低 1.67 分 | https://arxiv.org/html/2609.08977 ；AmphionLive 对比表（txt/amphionlive.txt） |
| **Realtime-Venus**（蚂蚁） | MiniCPM-o 4.5 | 后训练语料 280 万+ 样本，9 类 | 未披露 | 两个 9B 模型 Omni / Audio | https://arxiv.org/html/2609.13814v2 |
| **Fun-Audio-Chat-Duplex** | Fun-Audio-Chat 8B | 未披露细节 | 未披露 | 论文称在 SQA 基准有竞争力；权重未见（未核实） | https://arxiv.org/html/2512.20156v1 |
| **Sophon-Realtime v2** | Qwen3.8-27B + 冻结语音编码器 | 对齐阶段 >10 种语言的转写/续说，再 LoRA 阶段：多语听、轮次判断、副语言理解 | 未披露 | 自报 Big Bench Audio 97.1、全双工 bench v1 98.2 | https://arxiv.org/html/2612.12517 |
| **NemotronLabs VoiceChat** | Nemotron Nano v2 9B + 流式 FastConformer（**从文本 LLM 自己做**） | 约 55 万小时音频 + 文本 | CPT 与 SFT 均 64 GPU（8 节点 × 8） | FDB 1.0 中断接管 100%；VoiceBench 归一化均值 55.1 | https://arxiv.org/html/2609.21967 |

---

## Part 3  归纳

### 3.1 Q1 对比表（输入侧，精简版）

| 方案 | 流式 / 右看 | 副语言 | 声音事件 | 中文 | 许可证 | 要付出的 |
|---|---|---|---|---|---|---|
| 保留冻结 Nemotron ASR 编码器（现状） | 80 ms 帧，右看 80 ms | 探针未做；同类 Qwen3-ASR 编码器末层可达性别 97.5%/情绪 92.5% | 弱（仅英文 ASR 训练，未披露） | 弱（英文模型） | nvidia-open-model-license | 0 |
| + 连接器侧“答案监督”副语言训练 | 不变 | **约 90%**（DuplexJev，用的是 Qwen3-ASR 编码器） | 不变 | 不变 | — | 20M 级参数，几张卡 |
| + 并联轻量事件/副语言分支 | 需自己做因果蒸馏 | 有望 | 有望（BEATs/Dasheng/AF-Whisper 路线） | 与编码器无关 | 视分支而定 | 自研、无公开流式现成件 |
| 换 Qwen3-ASR / AuT 编码器 + 流式蒸馏 | 原生 1–8 s 窗口；D2 已蒸成 80 ms 流式学生 | 编码器末层探针 OK；Qwen3-Omni 系在 Spark 对照中事件/年龄不如 Spark | 比 Whisper 强约 21 pp（Spark 对照） | **强**（中英为主，30 语种 + 22 方言） | Apache-2.0 | 蒸馏 + 重新对齐 |
| 换 Spark 式“多任务监督”编码器 | 流式/非流式共参，右看未披露 | 事件/年龄最好；情绪不比 AuT 强 | 最强 | 99 语种 | **权重未见公开** | 无法直接用 |
| 换 codec token（Mimi / MiMo tokenizer / XCodec2） | Mimi 因果 80 ms；MiMo 双向 | 文献不支持更好；浅层码本丢信息 | 同左 | 视模型 | 视模型 | 需要改输入范式 |

**排序（推断）**：1) 保留编码器 + 改连接器训练目标并先自测探针；2) 并联小型事件分支；3) 换 AuT/Qwen3-ASR 并蒸馏成流式（解决中文弱）；4) codec token 不建议。理由见 1.3。

### 3.2 Q2 对比表（候选底座，精简版；“推断”标注为我的判断）

| 候选 | 路线 | 许可证 | 全双工 | 副语言 / 事件 | 8×A800 上能否改 / 训 |
|---|---|---|---|---|---|
| Qwen3.8-27B + 自选编码器 | a | Apache-2.0 | 需自建 | 取决于编码器与连接器 | LoRA 可行：Sophon README 称 32B 脑 1×80 GB LoRA（自报） |
| Qwen3.5-27B / MiMo-V2.6-Distill-9B / Qwen3-1.7B~8B | a | Apache / MIT | 需自建 | 同上 | 轻松 |
| Qwen3-Omni-30B-A3B（改 D2 式） | b | Apache-2.0 | D2 已证明可行 | AuT 事件强；原生副语言证据只有 32 基准总括 | D2 用 2–4 卡、约 12 小时（LoRA，约 680 h 数据）；**推断**：8×A800 绰绰有余，主要成本在数据合成 |
| MiniCPM-o 4.5 | c | Apache-2.0 | 已原生（1 s chunk） | Whisper-medium；无副语言专项 | 9B，LLaMA-Factory/SWIFT；Gander/Venus 用 270–280 万样本，算力未披露 |
| Sophon-Realtime v2 | c | Apache-2.0 | 已原生 | 自报副语言 51.5 | 可 LoRA 微调脑；语音栈另算；自报数据未独立复现 |
| NemotronLabs VoiceChat-11B | c | OpenMDW-1.1 | 已原生 | 无 | 论文训练 64 GPU；**仅英文**，不适合中文需求 |
| Fun-Audio-Chat-8B | b | Apache-2.0 | 半双工（Duplex 权重未见） | Whisper-large-v3，共情 DPO | 训练 4×80 GB；有开源训练代码 |
| MiMo-Audio-7B / Kimi-Audio / Step-Audio 2 mini | b | MIT / MIT / Apache | 否 | Step-Audio 2 mini 副语言基准 80.0 | 7–8B，可改，但无现成改造先例 |
| AF-Next / Nano Omni / Gemma 4 | — | 非商用 / NVIDIA 协议 / Apache | 否 | AF-Next 强但非商用；Nano Omni 仅英文且无语音输出；Gemma 4 仅 ASR/翻译 | 不推荐 |

### 3.3 三条路线利弊（均含推断）

**(a) 文本 LLM + 更好的编码器自己对齐**
- 利：许可证最干净（Apache/MIT）；底座可换成 Qwen3.8-27B 之类的强模型；Sophon-Realtime v2（Qwen3.8-27B + 冻结编码器 + MLP 连接器 + LoRA）和 NemotronLabs VoiceChat、我们的 AmphionLive 都是这一路线，证明可行；连接器副语言监督便宜（DuplexJev 21M 参数）。
- 弊：全双工策略、轮次控制、TTS 都要自己做；Sophon 论文自己说“只对齐、不训协作，模型不合作”（stage-ii 模型 75.7% vs 88.0%），协作要专门训练。
- 8×A800 现实性：**现实**。27B 以内 LoRA 单卡 80 GB 可行（Sophon 自报）；VoiceChat 的 64 GPU 是从零 CPT/SFT 的规模，我们不需要。

**(b) 拿现成 omni 半双工模型改全双工**
- 利：D2 给出了最具体的预算：Qwen3-Omni-30B-A3B，约 680 h 对话数据 + 约 400 h 蒸馏音频，LoRA，2–4 张 96 GB 卡、每个 chunk 配置约 12 小时，VoiceBench 70.1，高于 MiniCPM-o 4.5；AuT 的事件与中文底子已在底座里。Apache-2.0。
- 弊：D2 未见权重发布，需自己复现（推断：1–2 周量级）；Qwen3-Omni 是 30B MoE，BF16 推理就要约 80 GB，训练要多卡；输出沿用其 Talker，音色/可控性受限；AuT 原生窗口 1–8 s，必须先做流式蒸馏。
- 8×A800 现实性：**现实**（D2 的卡更小）。风险在数据合成与评测，不在算力。

**(c) 拿现成全双工模型继续训**
- 利：MiniCPM-o 4.5（9B、Apache-2.0、已有微调脚本、Gander/Venus 已示范）和 Sophon-Realtime v2（29B、Apache-2.0、自报副语言与推理最强）可直接起步；工作量最小。
- 弊：MiniCPM-o 4.5 用 1 s chunk，AmphionLive 论文把这点列为延迟劣势；两家改造的算力都未披露；Sophon 数据均为厂商自报；NemotronLabs VoiceChat 仅英文；Gemma 4、Nano Omni 不适合。
- 8×A800 现实性：**现实**（≤30B LoRA）。但这相当于换赛道（放弃我们的 80 ms 并行时钟与冻结 TTS 设计），属于策略选择而非训练可行性问题。

### 3.4 综合建议（推断）

1. 先做两件便宜的事：在现有 Nemotron 编码器上跑副语言/事件线性探针（性别、情绪、ESC-50）；并用 DuplexJev 式“答案 token 监督”训连接器，看情绪/性别能否到 90%。这决定是否要换编码器。
2. 若要补中文 + 事件：把 Qwen3-ASR / AuT 编码器按 D2 方式蒸成 80 ms 流式学生，再接 Qwen3.8-27B（或 9B 档 MiMo-V2.6-Distill）；路线 (a) 与 (b) 的结合。
3. 路线 (c) 作为对照基线（MiniCPM-o 4.5 / Sophon v2），用来验证我们自己的方案是否有必要。

---

## 未能核实 / 仅二手 / 未读全文的条目

- Spark-Audio 权重是否公开（仅见在线体验页）；其流式右看未披露。
- Qwen3.5-Omni 权重是否公开（论文只给 API/demo）。
- Step-Audio 3 Realtime：仅见搜索摘要（API-only、196B-A11B）。
- Ming-flash-omni 2.0 发布日、100B-A6B 规格：来自搜索摘要，README 本身只核实了 MIT 与 100B/6B。
- Nemotron 3 Nano Omni 发布日 2026-04-28 与 Nemotron 3.5 ASR 流式型号：搜索摘要；HF 卡核实了 31B-A3B、英文、Parakeet 编码器、nvidia-open-model-agreement。
- Gemma 4 的 E2B/E4B/12B 音频范围与发布日：技术报告片段 + 搜索摘要；报告对音频任务描述为 ASR 与翻译，未见副语言评测。
- Phi-4-multimodal 参数、MIT 许可、发布日；Higgs Audio v3 非商用：搜索摘要。
- Qwen3.5/3.6/3.8 的发布日与尺寸、MiMo-V2.6-Distill 发布日、DeepSeek-V4 参数与发布日：搜索摘要（许可证与规格以 HF 卡为准）；“Qwen4-35B-A3B”未采信。
- AF3 / AF-Next 具体评测数字、AF-Whisper 帧率；Kimi-Audio 具体情绪数字；Step-Audio 2 编码器参数量。
- BEATs、EAT、SALMONN、PE-AV、UniAE-MoE、JASPER、TaDiCodec、WavTokenizer、DualCodec 自身：只读到摘要页或在他文中被引用，本次未读全文。
- XY-Tokenizer 两分支设计：搜索摘要（未核实）。
- “Steering Follows Geometry, Not Labels”(2610.08887)：只拿到参考文献，未读正文。
- Fun-Audio-Chat-30B / Duplex 权重是否公开：搜索摘要称未见（未核实）。
- D2 权重是否公开：论文只列 demo 页，未找到权重链接。
- Gander / Realtime-Venus / Sophon v2 的训练算力：未披露。
- Nemotron 3.5 ASR streaming（AmphionLive 实际所用）与本文引用的 nemotron-speech-streaming-en-0.6b 是否为同一模型：未核实，本文探针类结论只能类比。
