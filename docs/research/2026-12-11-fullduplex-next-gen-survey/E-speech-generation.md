# E. 语音对话模型的语音生成侧（talker / 语音输出）方案调研

调研日期：2026-12-11。原文缓存：`/workspace/workspace/mingdong/scratch/fd-survey/txt/e-*.txt`。
约定：每条事实后跟来源；只在二手来源看到的标“（未核实）”；找不到的写“未披露”。“推断”与事实分开。
注：下列带 2026 年份的 arXiv 编号均是本次检索实际返回的页面，按页面内容引用。

---

## 0. 先读结论（详细归纳见第 7 节）

- 关键反证：Qwen3-Omni 官方技术报告明确写了 Talker“不再消费 Thinker 的高层文本表征，只以音频/视觉多模态特征 + 文本 token 为条件”（理由：文本内容上离散 token 与 embedding 信息等价）——即最大的开源 Thinker–Talker 系统自己也撤掉了“隐状态直连”。https://arxiv.org/html/2509.17765
- NVIDIA NemotronLabs VoiceChat-11B 的设计与 AmphionLive 几乎相同：全双工 STT 主干只出文本，音频由单独训练的 977M 流式 TTS 读文本流合成，两者“不传梯度”。https://arxiv.org/html/2609.21967
- 补充：SASLM（arXiv 2604.11424）消融显示，把 LLM 语义隐状态直接加到文本 embedding 上，综合分仅 4.17→4.20 且 WER 3.61%→8.29%，与我们的观察一致；用“信息瓶颈 + AdaLN + 声学上下文”才有效（综合 4.31）。https://arxiv.org/html/2604.11424
- 真正“把用户上一句音频/对话历史音频当条件”的开源流式 TTS 已存在：MOSS-TTS-Realtime（1.7B，Apache-2.0，TTFB 180 ms）。https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_realtime_model_card.md

---

## 1. 路线 (a)：吃 LLM 隐状态的 talker

### 1.1 Qwen2.5-Omni（Thinker–Talker 原型）
- 结构：Thinker 为 LLM；Talker 为“双轨自回归 Transformer 解码器”，训练和推理都直接接收 Thinker 的高维表征并共享 Thinker 全部历史上下文。https://arxiv.org/html/2503.20215
- Talker 输入 = Thinker 高层表征 + Thinker 采样出的文本 token embedding。论文理由：流式生成必须在文本说完前预判语气/态度，隐状态隐含这类信息；但隐状态偏语义相似而非音素相似，故必须补离散 token 消歧。https://arxiv.org/html/2503.20215
- 训练三阶段：①上下文续写（ICL，在含多模态上下文的对话数据上做语音续写，声称可学到上下文合适的韵律/情感/口音，并做 timbre 解耦）；②DPO 提稳定性；③多说话人指令微调。https://arxiv.org/html/2503.20215
- 编解码：qwen-tts-tokenizer 单码本（具体帧率正文片段未核实）；因果音频解码器滑窗流式。
- 效果证据：论文给的是鲁棒性/自然度（WER、说话人相似度），没有“隐状态带来韵律/情感增益”的专门消融（本次所读段落中未找到）。
- 许可：Qwen2.5-Omni-7B 权重许可未在本次读取的页面核实。

### 1.2 Qwen3-Omni（30B-A3B）
- Thinker、Talker 都是 MoE；Talker 为 3B-A0.3B；输出码率 12.5 Hz，多码本：Talker 每步出 1 帧第 0 码本，MTP 模块补残差码本，Code2Wav 换成轻量因果 ConvNet，首帧即可出声。端到端理论首包延迟（冷启动）音频 234 ms / 视频 547 ms。https://arxiv.org/html/2509.17765
- **关键设计变化**：“Talker 不再消费 Thinker 的高层文本表征，只以音频和视觉多模态特征为条件”；动机 (i) 文本内容上离散 token 与 embedding 信息等价；(ii) 保韵律/音色等需要多模态条件；并且解耦后外部模块（RAG、函数调用、安全过滤）可介入文本再喂 Talker；Thinker 与 Talker 可有不同 system prompt，分别控制回答风格与音频风格。https://arxiv.org/html/2509.17765
- 多轮对话中 Talker 条件为“历史文本 token + 多模态表征 + 当前轮流式文本”，论文声称据此调整韵律、响度、情感。https://arxiv.org/html/2509.17765
- Talker 四阶段训练：①数亿条带多模态上下文的语音数据，建立“多模态表征→语音”的单调映射；②高质量数据 CPT + 长上下文；③多语种 DPO；④说话人微调。https://arxiv.org/html/2509.17765
- 许可：Qwen3-Omni-30B-A3B（Instruct/Thinking/Captioner）Apache 2.0。https://arxiv.org/html/2509.17765
- 已知问题/注意：“带上下文调节韵律”的说法在论文中没有单独的消融或人评数字（本次所读未找到）。

### 1.3 Qwen3.5-Omni（2026-04）
- 仍为 Thinker–Talker，两者都是 Hybrid-Attention MoE；预训练含 1 亿小时以上音视频数据。Talker 对 RVQ token 做 MTP + 因果 ConvNet。https://arxiv.org/html/2604.15804
- 新增：①Talker 专用 system prompt（可含文字描述与 codec 序列）用于零样本音色克隆和可控生成，称比 speaker embedding 更细粒度；②ARIA（Adaptive Rate Interleave Alignment）把双通道生成统一为单通道，按“累计语音/文本 token 比不超过条目级全局比”自适应交错，减少漏词、读错。https://arxiv.org/html/2604.15804
- 多轮条件仍为“历史文本 token、多模态表征、当前轮流式文本”。https://arxiv.org/html/2604.15804

### 1.4 MiniCPM-o（2.6 → 4.5）
- 4.5（2026-04，9B，Qwen3-8B + Whisper-medium + SigLIP2 + CosyVoice2 组件）：LLM 只出文本和隐状态；一个约 0.3B 的 Llama 语音 token 解码器，对每个文本 token，把“LLM 隐状态（MLP 重塑后）”与文本 embedding **相加**后输入，生成 S3 token；论文称“韵律决策由 LLM 主干预先编码，小解码器专注语音建模”。https://arxiv.org/html/2604.27393v1
- 流式：Omni-Flow 全双工，TAIL（时间对齐交错）按累计播放进度动态决定每个 1.0 s 块里生成多少文本；固定文本交错在 CER/WER 上最好，TAIL 为全双工权衡。https://arxiv.org/html/2604.27393v1
- 训练：只训新加模块（audio projector、LLM→speech projector、speech decoder），冻结预训练主干以保视觉/语言能力；数据含数百万小时无标注语音处理成的 TTS/ASR/多说话人对话训练集，另有配音演员以“对话式、即兴”风格录制的指令 TTS/QA/多轮对话语料。https://arxiv.org/html/2604.27393v1
- 表现力证据：自家报告 Expresso/ESD 情感控制得分（参考音频为中性时）MiniCPM-o 4.5 为 29.8 / 82.1，CosyVoice2 为 17.9 / 53.4（指标含义以 README 为准，论文表 5）。https://huggingface.co/openbmb/MiniCPM-o-4_5/raw/main/README.md
- 已知问题（论文局限节）：流式模式下语音生成偶尔不稳（读错、中英混杂）；长动态流式鲁棒性待提升。https://arxiv.org/html/2604.27393v1
- 许可：Apache-2.0。https://huggingface.co/openbmb/MiniCPM-o-4_5/raw/main/README.md
- MiniCPM-o 2.6 的 TTS 细节本次仅读到摘要页，未核实。

### 1.5 Fun-Audio-Chat（Tongyi Fun，2025-12，8B 与 30B-A3B）
- 结构：Dual-Resolution Speech Representations——共享 LLM 以 5 Hz 处理语音（25 Hz token 按 k=5 分组），共享层的最终隐状态并行送 Text Head 和 Speech Refined Head（SRH），SRH 先线性投影再拆成 k 段，用 25 Hz 自回归生成语音 token。意味着语音 token 完全由 LLM 隐状态驱动（不是外挂文本 TTS）。https://arxiv.org/html/2512.20156v1
- 训练：Pre-alignment → Core-Cocktail（用 CosyVoice 3 把数十亿文本 token 合成语音、按合成 WER 过滤，两阶段 + 参数合并抗遗忘）→ Multi-Task DPO（含鲁棒性、指令遵循、语音共情偏好）。数据“数百万小时”。https://arxiv.org/html/2512.20156v1
- 表现力证据：自家内部测试集上 Paralinguistic-Cue-based Empathy：GPT-Audio 3.20、Fun-Audio-Chat-30B-A3B 3.55、8B 3.85；Semantics-based Empathy 4.73/4.80/4.80；VStyle 指令遵循 4.53/4.31/3.98。https://arxiv.org/html/2512.20156v1
- 已知问题（作者自述）：表现力指令遵循“不稳定”，共情在不同场景下“可变”。https://arxiv.org/html/2512.20156v1
- 全双工变体 Fun-Audio-Chat-Duplex 也有。开源 8B：https://huggingface.co/FunAudioLLM/Fun-Audio-Chat-8B（许可未核实）。

### 1.6 Step-Audio 2（StepFun，2025-07）
- LLM 解码器直接输出文本与音频离散 token，按固定比例交错；音频 token 用 CosyVoice 2 tokenizer；音频 detokenizer = Flow Matching + HiFi-GAN，Flow Matching 加 CNN encoder 层，在 20 万小时高质量语音上训练。https://arxiv.org/html/2507.16632
- 总训练 6800 亿文本 token + 800 万小时真实与合成音频。https://arxiv.org/html/2507.16632
- 副语言：引入详细“语音描述”任务（11 项副语言/环境维度）；用 LLM 生成的对话脚本，随机插入情感与语速指令来学基本的情感和说话风格控制；对话脚本含合适的情感描述。StepEval-Audio-Paralinguistic 上平均 83.09（理解侧）。https://arxiv.org/html/2507.16632
- 说明：这条是“LLM 直出 token”，而不是 hidden-state talker，归入 (b) 更贴切；此处并列是因为 StepFun 的做法是“文本-音频交错 + 副语言字幕数据”。

### 1.7 VITA-Audio（2025-05）
- 轻量 MCTP（Multiple Cross-modal Token Prediction）模块，从 LLM 隐状态与历史输入一次预测 10 个音频 token，“零音频 token 延迟”（首次 LLM 前向后即可出首个音频块）。https://arxiv.org/html/2505.03739
- 其动机分析：可视化显示隐状态已含足够上下文来决定对应音频 token；mask 掉其余文本隐状态，只保留对应位置的隐状态，发音仍正确——说明“映射是局部、简单的”。https://arxiv.org/html/2505.03739
- 含义（推断）：这类 hidden-state 接口适合“发音/内容对齐”，不能由此推出“承载了韵律/情感”。论文本身未对韵律做分析（本次所读未找到）。

### 1.8 LLaMA-Omni 2（2025-05）
- 语音解码器为自回归 TTS LM（CosyVoice 2 范式）：输入 = LLM 连续隐状态 + 采样文本 token，**逐元素 gate 融合**；Read-R-Write-W 流式；chunk-aware causal flow matching 出 mel。仅用 20 万条多轮语音对话（无 ASR/TTS 数据）训练。许可 CC BY-NC-ND 4.0（页面标注）。https://arxiv.org/html/2505.02625
- 论文原话：隐状态“含上下文信息”，文本 token “提供精确文字内容”。是否真被利用没有消融（本次所读未找到）。

### 1.9 Freeze-Omni（2024-11）
- LLM 完全冻结；LLM 隐状态与文本 token 送 NAR prefix 语音解码器（prefill）+ AR 解码器 + 单码本 codec；用文本-语音配对数据训练 AR 解码器，并设计 prefix kv-cache 微调。https://arxiv.org/html/2411.00774
- 目的是保智能与低延迟；没有表现力 / 情感方面的证据。

### 1.10 FlexiSLM（Amphion 团队，EMNLP 2026，arXiv 2606.31247）
- Thinker–Talker 语音入语音出模型；输出端用 FlexiCodec 作为 talker 预测目标，帧率动态可控（12.5 / 6.25 Hz，可压到 4 Hz）；声称 12.5 与 6.25 Hz 下优于固定帧率 7B 模型（含 Qwen2.5-Omni、Kimi-Audio）；6.25 Hz 推理时间约减半；代码、复现数据与权重开源。https://arxiv.org/abs/2606.31247 、https://github.com/AmphionTeam/FlexiSLM （以上为搜索结果摘要，原文细节未逐段核实）
- 读全文后的补充：Talker 每个位置的输入 embedding = 对〔骨干 LLM 最后一层隐状态 + 目标帧率的正弦嵌入 + 已生成的语音/帧长 token embedding〕拼接后的投影；Talker 输入里**没有**显式再喂一份文本 token embedding（隐状态里已含文本语义）。https://arxiv.org/html/2606.31247v2
- 数据：Stage 1 用 Emilia 英文 + MLS 约 10 万小时；对话数据为合成：用 fish s1-mini 合成 400 万条共约 3 万小时，过滤后 140 万条语音对话共 9.9K 小时（用户 2.7K h + 助手 7.2K h）。https://arxiv.org/html/2606.31247v2
- 没有表现力/情感评测（本次所读段落中未找到）；它解决的是帧率与速度，不是人味。

### 1.11 (a) 路线补充：把“用户音频 / 情感”接到 talker 的 2026 年工作
- **Hello-Chat（2026-02）**：Thinker=Qwen2.5-7B-Instruct；Talker 基于 CosyVoice 2 架构。给助手回复合成时，Talker 输入包含：(1) 用户音频表征（融合的 audio hidden states + speech tokens）；(2) Thinker 给出的助手文本表征（text token + 稠密 embedding，称 Semantic Anchors）；(3) Acoustic Context（对话历史的 speech token + audio hidden states，称承载“潜在韵律线索和情绪轨迹”）；参考音频 token 直接拼在序列最前（弃用 speaker encoder）。https://arxiv.org/html/2602.23387
  - 数据：Talker 用约 271 万小时多语种（中英日）语音；理解侧另有约 25.6 万小时 ASR + 6.4 万小时音频 caption（含语速、语气、情绪、环境等多维标注）；强调大量“真实日常对话”而非朗读语料。https://arxiv.org/html/2602.23387
  - 证据：自家 CMOS（对话式自然度）Hello-Chat 4.19，称在开源基线中最高。没有“去掉用户音频/历史上下文”的消融数字（本次所读未找到）。https://arxiv.org/html/2602.23387
- **FreezeEmpath（2604.18159，ACL Findings 2026）**：LLM 全冻结；理解侧把“语义特征”与“情感特征”分开编码，情感特征由 speech encoder 各层隐状态做层级+帧级池化得到，直接喂冻结 LLM；输出侧沿用 LLaMA-Omni 2 式 gate-fusion 流式语音解码器（吃 LLM 隐状态 + 文本 token）。训练语音解码器时，先用 IndexTTS2 的 Text-to-Semantic 模块、按预设情绪类别从 ESD 里取情感参考音频，把共情文本回复合成成带情感韵律的语音 token，只训语音解码器（其余冻结）。https://arxiv.org/html/2604.18159
  - 证据：VStyle-Empathy 等测试上，Gemini-2.5-Pro 打分，acoustic 分里“情感表现力”高于基线，音质无显著差；作者归因于生成阶段引入的情感监督。https://arxiv.org/html/2604.18159
- **Sympatheia（2606.00851）**：把用户语音推断的情感 + 可选的连续 valence–arousal（VA）值写进 system prompt；训练时对 1/3 的非中性样本随机丢弃 VA 条件（条件 dropout），让模型既能无条件工作又能利用条件。https://arxiv.org/html/2606.00851
- **JoyAI-Talker（2608.01119）**：见路线 (d)。

---

## 2. 路线 (b)：LLM 直接生成 codec token

### 2.1 Moshi（Kyutai，2024-10）
- RQ-Transformer：Temporal Transformer（由 Helium 7B 初始化）+ Depth Transformer；Mimi 码器 12.5 Hz、8 个码本×2048、1.1 kbps，首码本用 WavLM 蒸馏语义；“inner monologue”：在音频 token 前预测对应文本 token（Whisper 词级时间戳对齐）作脚手架，提升语言质量。https://arxiv.org/html/2410.00037
- 数据：约 700 万小时无标注音频预训练 → 说话人分离的多流后训练 → Fisher（电话对话）微调获得全双工能力 → 自定义指令数据微调。https://arxiv.org/html/2410.00037
- 取舍：语音与文本共享同一个主干，语音 token 自回归直出，所以韵律由模型端到端决定，但智能（知识/推理）弱于文本 LLM（Moshi 在 Fun-Audio-Chat 报告的全双工知识测试里平均 33.17%/29.86%，Fun-Audio-Chat-Duplex-30B-A3B 为 54.89%/49.28%——自家对比，S2M-T/S2M-S 口径见原文）。https://arxiv.org/html/2512.20156v1

### 2.2 PersonaPlex（NVIDIA，arXiv 2602.06053）
- Moshi 架构（三流：用户音频、助手文本、助手音频）+ 混合 system prompt（文本角色 + 语音样本克隆音色）；从 Moshi 权重初始化后在合成对话上微调：1840 小时客服对话（105,410 条）+ 410 小时通用问答（39,322 条），对话文本由 Qwen-3-32B / GPT-OSS-120B 生成，语音为合成；在 8×A100 上训 6 小时；对话自然度 DMOS（Full-Duplex-Bench）3.90 vs Gemini 3.72 vs Qwen-2.5-Omni 3.70。https://arxiv.org/html/2602.06053v1
- 启示：在 7B 级 Moshi 底座上，用少量（约 2250 小时）合成对话即可注入音色与角色控制，算力很小；但数据是合成的，“人味”上限受合成 TTS 限制（推断）。

### 2.3 NemotronLabs VoiceChat-11B（NVIDIA，arXiv 2609.21967，2026-07）
- 全双工 STT 主干（Fast Conformer 流式编码器 + Nemotron Nano v2 LLM，80 ms 一帧）并行输出 agent 文本与函数调用流；**语音不由主干直出**：agent 文本流由单独训练的 VoiceChat-TTS（778M Gemma 3 解码器 + 199M 因果 codec，共 977M；12.5 Hz、31 层 RVQ，Mixture-of-Gaussians 头，4–8 次精化迭代）持续读取；主干训练时 audio loss 权重为 0，两者之间不传梯度。https://arxiv.org/html/2609.21967
- TTS 输入含 BOS、padding、interruption 三个控制符号：打断符号让 TTS 学会停声转静音；3 秒参考音频做音色提示；字符感知 subword 编码器解决 LLM token 在 TTS 数据中罕见的问题。https://arxiv.org/html/2609.21967
- 许可：权重 OpenMDW-1.1（HF 页）；论文 CC BY 4.0。https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B/raw/main/README.md
- 评注（推断）：这与 AmphionLive 同属“解耦、只吃文本流”设计，NVIDIA 在 2026 年选择它，说明该设计是主流可行路线；该论文所读段落中没有给出对表现力的评估或“TTS 看不到用户语气”这一缺陷的讨论（未找到）。

### 2.4 Haru-4B（Higurashi AI，2026）
- 基于 Qwen3.5-4B 的原生全双工模型，7.5 Hz（133 ms/步），三条同步流（用户音频、模型音频、模型文本），使用 64 维**连续**声学 latent（非 RVQ），Apache 2.0；预训练 4000 万小时真实语音（160+ 语种，9 种主语言），其中 1300 万小时为“分离的”全双工对话数据，样本最长 60 分钟；不使用 LLM/TTS 合成的轮流对话；声称 M1 Max 上端到端约 65 ms（作者自测，未独立验证）。https://blog.higurashi.ai/melte/haru4b/
- 作者自述：模型小，回答质量受限；backchannel、打断、轮次转换从真实语音中学到。https://blog.higurashi.ai/melte/haru4b/
- 数据规模参考：要让“人味”（backchannel、重叠）自己长出来，用到的是 10^7 小时量级的真实语音，远超我们量级（推断）。

### 2.5 Sesame CSM（既属 (b) 也属 (c)，见 3.1）

### 2.6 Kimi-Audio（Moonshot，2025-04）
- 音频 LLM：共享底层 Transformer 层，之后分叉为 text head 和 audio head（并行输出文本 + 音频语义 token）；共享层与文本头由预训练 LLM 初始化；预训练数据超过 1300 万小时音频；detokenizer 采用 MoonCast 同款：flow matching（12.5 Hz 语义 token → 50 Hz mel）+ vocoder，分块（如 1 s）自回归流式 + look-ahead。https://arxiv.org/html/2504.18425
- 许可：本次未核实。

### 2.7 MiMo-Audio（Xiaomi，2025-12）
- patch encoder + LLM + patch decoder：4 个连续 token 聚合成一个 patch 以缓解 200 token/s 序列过长；MiMo-Audio-Tokenizer 1.2B；预训练语音数据超过 1 亿小时，称出现“少样本泛化”涌现；训练中引入语音理解/生成的“thinking”。https://arxiv.org/html/2512.23808
- 与本问题关系：说明 1 亿小时语音预训练级别才能获得通用的语音续写能力，不适合我们的算力（推断）。许可：论文 CC BY 4.0，权重许可未核实。

### 2.8 GLM-4-Voice（智谱，2024-12）
- 12.5 Hz 单码本监督式语音 tokenizer（175 bps），LLM 直出语音 token，流式“思考模板”交替文本与语音 token；flow-matching 解码器流式合成；可按用户指令改变情绪、语调、语速、方言。https://arxiv.org/html/2412.02612
- 取舍：语音 token 直出，表现力受限于 tokenizer 与后续解码器（推断）。

### 2.9 豆包实时语音 / Seeduplex（字节）
- 官方博客称：端到端 Speech2Speech，对用户情绪和副语言信息理解更好；模型生成语音情绪的上限更高；约 700 ms 延迟（裸模型）；外部真实用户测试中更满意于 GPT-4o（“声音语气更自然、情绪表达更丰富”）；页面注明“模型升级为 Seeduplex”。无结构、参数量、数据规模披露。https://seed.bytedance.com/en/blog/doubao-realtime-voice-model-is-available-upon-release-high-eq-and-iq 、https://seed.bytedance.com/en/special/realtime_voice
- Seeduplex 技术报告：本次**未找到**（仅见 Seed 页面上的升级提示）。

---

## 3. 路线 (c)：带上下文的对话式 TTS

### 3.1 Sesame CSM
- 两个 Llama 变体自回归 Transformer：多模态主干处理交错的文本与音频，建模第 0 层码本；小音频解码器（每个码本一个线性头）建模其余码本；Mimi（12.5 Hz，1 语义 + N-1 声学码本）；说话人身份直接编码在文本表示里；训练样本是交替交错的文本/音频；“计算摊销”：音频解码器只训练随机 1/16 帧，第 0 码本训练每一帧。https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice
- 规模：Tiny 1B 主干+100M 解码器，Medium 8B+300M；数据约 100 万小时、以英文为主的公开音频（转写、说话人分离、切分后）。开源的是 1B（csm-1b），README 称 Apache 2.0 许可承诺，“微调版驱动其语音 demo”。https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice 、https://raw.githubusercontent.com/SesameAILabs/csm/main/README.md
- **最强的“上下文有用”证据**（Expresso，CMOS，80 人付费评测）：无上下文时，听众对真人录音 vs CSM 生成“哪个更像人声”无明显偏好（自然度饱和）；给出前 90 秒的音频+文本上下文并问“哪个更适合作为对话续接”时，听众稳定偏好真人录音——说明有上下文的韵律适配仍有明显差距。https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice
- 流式/延迟：CSM 是“块式生成整句”思路，博客称它只建模对话的文本与语音内容，不建模对话结构（轮次、停顿）；本次未读到首包延迟数字。已知问题：对话结构（turn-taking、pause、pacing）需靠全双工模型。https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice

### 3.2 MOSS-TTS-Realtime（OpenMOSS，MOSS-TTS 家族，2026）
- 1.7B；**“对话历史的文本与先前用户声学两者都作条件”**；最大上下文 32K（约 40 分钟）；训练数据：超过 250 万小时单说话人语音 + 超过 100 万小时双人/多人对话语音；20 种语言；单张 L20 上 TTFB 180 ms（预热后）、RTF 0.51；配合 Qwen3.5-9B（vLLM）首句 12 token 197 ms，合计约 377 ms；支持流式文本输入与多轮 KV cache 复用。Apache-2.0。https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_realtime_model_card.md 、https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Realtime/raw/main/README.md
- 评注：模型卡没有给出“用户上一句音频→韵律改变”的对照实验数字（本次所读未找到），“context-aware”主要是厂商声明（未核实有效性）。是目前最贴近我们需求的开源件。

### 3.3 FireRedTTS-2（小红书，2025-09）
- 12.5 Hz 流式 tokenizer（Whisper 语义注入 + 声学编码器）；双 Transformer（backbone 预测第一层 token，小解码器预测其余层，都是 Qwen2.5 结构）；输入为文本-语音交错序列，逐句生成，降低首包延迟；训练：1.1M 小时单人语音预训练 → 30 万小时、2–5 人对话后训练 → 少量 SFT。https://arxiv.org/html/2509.02020
- **聊天场景实验**：用 15 小时、同一女声、6 种情绪（惊讶、悲伤、开心、关切、道歉、愤怒）的语料微调，上下文由文本 LLM 生成后合成成语音；微调后“根据前面聊天历史动态切换情绪语气”。这是“少量情绪数据 + 对话历史条件”的现成范例，但只有 demo 层面的描述，没有人评数字（本次所读未找到）。https://arxiv.org/html/2509.02020
- 作者对现有“聊天框架 + 独白 TTS”的评价：TTS 看不到先前用户询问和系统回复，导致情绪和韵律不一致；用显式情感标签可缓解，但需额外微调文本 LLM、增加复杂度。https://arxiv.org/html/2509.02020
- 许可：论文页未给；权重许可未核实。

### 3.4 VibeVoice（微软）
- 1.5B/7B 长对话 TTS（最长 90 分钟，多说话人）：LLM 主干 + token 级 Diffusion Head 预测连续 VAE latent；7.5 Hz 因果声学 tokenizer（3200× 压缩）；扩大 LLM 1.5B→7B 带来更好感知质量、更丰富音色和语调。https://arxiv.org/html/2508.19205
- VibeVoice-Realtime-0.5B（Qwen2.5-0.5B）：流式文本输入，约 300 ms 首次可听延迟，仅单说话人、英语为主，MIT 许可；该流式变体去掉了语义 tokenizer。https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B/raw/main/README.md
- 结论：长对话模型不流式；流式版本不带对话上下文、不支持多说话人（事实）。

### 3.5 MoonCast（月之暗面，2025-03）
- 约 100 万小时中英音频（播客、有声书、节目片段）；播客文本脚本由 LLM 生成，并在 prompt 里加入口语化细节（填充词等）——作者的经验发现：生成音频的“自发性”不仅取决于 TTS 建模，也强烈取决于脚本文本本身，用脚本弥合训练/推理文本差异来激活模型的自发语音能力。https://arxiv.org/html/2503.14345
- 评注：直接支持“文本通道携带不流利与填充词”这一路线（路线 d/f）。

### 3.6 CosyVoice 3（阿里，2025-05）
- 语音 tokenizer 基于 MinMo 大型语音理解模型加 FSQ，用约 53 万小时做 ASR/LID/SER 等多任务监督，使 token 更好捕获情感、发音风格；训练数据由 1 万小时扩到 100 万小时（9 种语言、18 种中文口音）；指令数据 1,500→5,000 小时，覆盖情感、语速、音调、方言、口音、角色扮演，100+ 类；支持自然语言指令（前缀 + `<|endofprompt|>`）与细粒度标签（`[laughter]`、`[breath]`、`<strong>…</strong>`）。https://arxiv.org/html/2505.17589
- 是 Fun-Audio-Chat 用来合成训练数据的 TTS（见 1.5）。许可：论文未写；权重许可未核实。

### 3.7 IndexTTS2（bilibili，2025-06）
- 自回归 Text-to-Semantic + Semantic-to-Mel + BigVGANv2；音色与情感特征从提示里**解耦**，可分别用不同音频提示；情感嵌入由基于 Conformer 的 emotion perceiver 从风格提示提取；三阶段训练，第二阶段专门精调情感控制；另有基于自然语言描述的情感控制工具；是首个同时支持精确时长控制与自然时长的自回归零样本 TTS。https://arxiv.org/html/2506.21619
- 被 FreezeEmpath 用作“带情感韵律的训练数据生成器”。许可：论文页未给，未核实。

### 3.8 Qwen3-TTS（阿里，arXiv 2601.15621，2026-01）
- 0.6B / 1.7B；两种 tokenizer：12Hz（12.5 Hz、16 层多码本、轻量因果 ConvNet，首包 97 ms/101 ms）、25Hz；支持 3 秒音色克隆与“描述式”控制（VoiceDesign / CustomVoice / VoiceEditing）；训练 500 万小时以上多语种语音；Apache 2.0。https://arxiv.org/html/2601.15621
- 论文 Table 2（并发 1）：12Hz-0.6B 首包 97 ms（LM 93 + 解码 4）、RTF 0.288；25Hz-1.7B 首包 150 ms。（搜索结果摘要给出，原表我只读到摘要处 97/101 ms。）
- 流式文本输入/流式音频输出；未见“用户上一句音频”作条件的功能（README 级，未核实全文）。

### 3.9 Higgs Audio（Boson AI）
- v2：10M 小时 AudioVerse（自建标注管线：多个 ASR + 声音事件分类 + 自家音频理解模型），3B，DualFFN；EmergentTTS-Eval 对 gpt-4o-mini-tts 的胜率 Emotions 75.7%、Questions 55.7%；支持多说话人对话与参考片段。v2.5 压缩到 1B（GRPO 对齐）。https://raw.githubusercontent.com/boson-ai/higgs-audio/main/README_V2.md
- v3 TTS（2026，4B；24 kHz，8 码本 25 fps，delay pattern；上下文 8192 token）：为 voice chat 设计，100+ 语言，**行内标签** `<|category:value|>` 控制情感（21 种）、风格、韵律、停顿、音效；许可为 Research and Non-Commercial（商用需另购，有 Creator Use Grant）。流式支持（SSE）。https://huggingface.co/bosonai/higgs-audio-v3-tts-4b/raw/main/README.md 、https://raw.githubusercontent.com/boson-ai/higgs-audio/main/README.md
- v3 的首包延迟、是否以对话音频为条件：模型卡所读段落未披露。

### 3.10 Dia（Nari Labs） / MOSS-TTSD
- Dia：Apache-2.0，对话式 TTS（[S1]/[S2] 说话人标签，可用音频提示），README 未写流式或首包延迟。https://raw.githubusercontent.com/nari-labs/dia/main/README.md
- MOSS-TTSD：长对话、多说话人，v0.5 起支持流式推理，Apache-2.0；MOSS-TTSD-V1.0 为 8B。https://raw.githubusercontent.com/OpenMOSS/MOSS-TTSD/main/README.md

### 3.11 Dots TTS（rednote-hilab，2026-06；我们当前使用的件）
- 2B 全连续自回归 TTS（语义编码器 + LLM + 自回归 flow-matching 声学头，48 kHz AudioVAE，无离散 token），Apache-2.0；Seed-TTS-Eval WER 0.94 / 1.30 / 6.60，SIM 81.0 / 77.1 / 79.5；24 语言；优化路径下 dots.tts-soar 首块延迟 225 ms（克隆）/ 69 ms（纯文本）。https://raw.githubusercontent.com/rednote-hilab/dots.tts/main/README.md
- **Double Streaming** 运行时：一次推一个文本 token，返回音频块或 None（需要更多文本上下文），推荐 `dots.tts-mf-2steps-stts`，参数里只有文本与可选提示音频/文本。同仓库还有 `dots.tts.edit`（支持 `emo`、pause、rate、pitch 等结构化编辑标签，V1.1 称有自由文本风格编辑，arXiv 2608.02673）。https://raw.githubusercontent.com/rednote-hilab/dots.tts/main/README.md
- README 里没有“以对话历史音频为条件”的接口（仅 prompt 音频+文本）。

### 3.12 其他 2026 年新工作
- **VoiceChat-TTS（arXiv 2608.13831，NVIDIA）**：连续流式 TTS，是 2.3 里用的解码器，设计要点见 2.3。https://arxiv.org/html/2608.13831
- **DialInstruct-TTS（2611.13875）**：不是“智能体回复时感知用户”的 TTS，而是让**用户**通过多轮自然语言对话反复修改生成语音的风格（Qwen 规划器 + 时间轴声学控制模块：情绪、语速、音量、发声方式；reference-latent 修订保留未改部分）。对我们只有“时间轴声学控制”可借鉴。https://arxiv.org/html/2611.13875
- **ISCSLP 2026 CoT-TTS Challenge（2606.21933）**：Track 2 为“音频上下文感知 TTS”，输入前文多说话人对话音频，先转写+情感标签再推理，最后预测目标音频 token。是基准/挑战，不是流式系统。https://arxiv.org/html/2606.21933
- **EchoChat（2610.04826）**：共情对话数据集，用先前用户音频作 TTS 提示以保持音色一致。（搜索摘要，未核实）
- **VoiceChat-TTS 补充**（读全文后）：训练数据——单轮约 70,159 小时英文（LibriTTS、HiFiTTS 等）+ 3.2 万小时 CC 许可 YouTube；多轮含约 2.5K 小时合成对话（LLM 写脚本，**脚本里带 LLM 生成的副语言标注**；用 Chatterbox/Koel-TTS 合成，其中 50% 模拟重叠与打断），另掺入 Fisher 与少量内部真实对话以学“自然的声学过渡、自发 backchannel、轮次转换”；对 PersonaPlex 输出的文本重合成：CER 4.06%→2.05%、WER 5.00%→2.42%、Squim-MOS 4.094→4.292；打断评测用 IOR@320ms/停声延迟等指标，并可“强制静音帧”确定性停声（具体数字所读未取）。https://arxiv.org/html/2608.13831
- 评注（推断）：NVIDIA 的这套解耦 TTS 在训练数据里已把“副语言标注”放进脚本，但推理时 TTS 仍只收文本 + 控制符，没有用户音频条件——和我们同类。

---

## 4. 路线 (d)：用文本通道带风格 / 副语言控制

| 工作 | 控制接口 | 谁产生标签 | 数据来源 | 证据 |
|---|---|---|---|---|
| JoyAI-Talker（2608.01119） | Thinker 在文本里预测 TTS **instruction tokens**（自然语言指令）+ `[Laughter] [Sigh] [Cough] [Uhm] [Confirmation-en] [Question-en]` 等行内标签，Talker=因果 AR Transformer（吃说话人 embedding、指令 token、目标文本 token）+ Dynamic Chunk Diffusion Transformer 出 mel | Thinker 的 CoT：先从用户音频抽取性别/年龄/情感，再规划回复与表达指令（PAER 框架） | 电影/电视/对话媒体里的表现力语音，经**语音转换（VC）**搬到固定助手音色，配多模态上下文生成的自然语言描述；与通用语音混合训练 | 全双工打断响应率 0.88；Thinker 在 T2T/S2T 基准保持竞争力（论文表）；作者承认“符号接口”无法传递用户精确的音高变化/微停顿，只能靠标签与情感指令缓解，且多一跳带来略高延迟。https://arxiv.org/html/2608.01119 |
| Higgs TTS 3（Boson） | `<|emotion:…|>`、风格、韵律、停顿、音效行内标签 | 由调用方（上游 LLM）写进文本 | Higgs 自建标注管线（v2 为 10M 小时 AudioVerse） | 厂商声称；标签清单见模型卡，许可非商用。https://huggingface.co/bosonai/higgs-audio-v3-tts-4b/raw/main/README.md |
| CosyVoice 3 | 自然语言指令（`<|endofprompt|>` 前缀）+ `[laughter] [breath]` + `<strong>` 标签 | 调用方 | 5,000 小时指令数据，100+ 类型 | 论文。https://arxiv.org/html/2505.17589 |
| Qwen3-TTS | 描述式控制（VoiceDesign/CustomVoice/VoiceEditing） | 调用方 | 500 万小时预训练 + 指令数据 | InstructTTSEval 报告 SOTA（论文）。https://arxiv.org/html/2601.15621 |
| Dots TTS / dots.tts.edit | 结构化标签（emo、pause、rate、pitch…）仅在 edit 模型；主模型 README 未见情感标签 | 调用方 | doteBench 等 | https://raw.githubusercontent.com/rednote-hilab/dots.tts/main/README.md |
| IndexTTS2 | 情感音频提示或自然语言描述的情感工具；时长控制 | 调用方 | 专门的情感训练策略 | https://arxiv.org/html/2506.21619 |
| Step-Audio 2 | 对话脚本里随机插入情感/语速指令 | LLM 生成脚本 | 合成 | https://arxiv.org/html/2507.16632 |
| MoonCast | 脚本里的口语细节（填充词等）即文本形式的“风格” | LLM 写脚本时按示例加 | 约 100 万小时中英播客等 | https://arxiv.org/html/2503.14345 |

**行内非语言发声标签的数据与难度**（谁提供标签）：
- NVSpeech（2508.04195）：人工标注 48,430 条、18 类词级副语言（含笑声、呼吸，以及“uhm/oh”等词汇化感叹词），训练一个把副语言当行内可解码 token 的 ASR，用它给大语料自动标注，再用于合成。https://arxiv.org/html/2508.04195
- Emilia2（2611.13614）：22.9 万小时、41 种语言；4.77M 条带自然语言指令，933K 条带非语言发声（NV）标签（NV 标签来自基于 SenseVoice-Small 的多语 NVASR）。https://arxiv.org/html/2611.13614v1
- NonverbalTTS：17 小时开源，10 类 NV + 8 类情感，源自 VoxCeleb 与 Expresso，自动检测+人工校验；NonVerbalSpeech-38K：约 131 小时、10 类（均为搜索摘要，未逐段核实）。https://arxiv.org/abs/2507.13155 、https://arxiv.org/pdf/2508.05385
- **标签能不能被真正执行是难点**：NVVSpeech Challenge 2026 总结——呼吸和喘气识别持续困难；事件识别与词准确率、生成可懂度与音质之间存在权衡。https://arxiv.org/html/2610.16076 。在 VoxCPM2 上，加标签后 NV 位置接近真实录音，但被请求的类别出现率比应有的低约 20 个百分点；用 tag-contrastive guidance 蒸馏后类别实现率从 40.6% 升到 50.5%（NV 识别器）、36.5% 升到 52.1%（音频 LLM 评判），十位听者盲评偏好 48% vs 15%（小样本）。https://arxiv.org/html/2611.35660
- 结论（事实归纳）：文本标签路线已有现成数据与开源 TTS，但“笑/叹气”这类事件的实现率仍只有约一半，且需要对 TTS 做针对性训练。

---

## 5. 路线 (e)：让 talker 真正利用上游信息——公开分析与训练技巧

### 5.1 “隐状态没用 / 被忽略”的公开证据
- **SASLM（Tencent Ethereal Audio Lab + CUHK-SZ，arXiv 2604.11424，2026-06 v2）**：指出“语义理解—声学实现差距”。其 Table 3 消融（先训练前两阶段）：把 LLM 语义隐状态**直接加到**文本 embedding 上，相对仅用内容 embedding 的对话式 TTS 基线，综合分只有边际提升（4.20 vs 4.17），但 WER 从 3.61% 恶化到 8.29%；AdaLN 调制缓解（WER 6.50%）；“VIB + AdaLN”最好：综合 4.31、WER 4.74%。线性探针情感可分性：token embedding 18.1%（接近随机）、LLM 隐状态 41.4%、VIB 蒸馏出的 latent 64.5%。上下文接地：无上下文 WER 4.19%、综合 4.21；用生成侧声学特征做上下文 4.31；用感知通路的语义特征做上下文反而严重伤可懂度（WER 11.97%）且无增益（4.20）。https://arxiv.org/html/2604.11424
  - 这是目前我找到的、与“talker 基本忽略隐状态”最吻合的公开定量证据：隐状态只带了很少的表达线索，直接相加既不增益又伤发音。
- **Qwen3-Omni 自己放弃了隐状态直连**（见 1.2）。https://arxiv.org/html/2509.17765
- **VITA-Audio**：隐状态→音频 token 的映射是“局部、简单的”，只需对应位置的隐状态即可（见 1.7），即隐状态主要被用来对齐内容。https://arxiv.org/html/2505.03739
- **输入侧损失同样存在**：CMU 的分析（2609.00727）在 Whisper-large-v2、Qwen2-Audio-7B、Qwen2.5-Omni-7B、Chroma-4B 上发现，说话风格在音频编码器后段的线性探针可达约 82–85%，但到输出端的语气感知准确率只有 19.7%–53.7%（Qwen2.5-Omni 最高 53.7%，Qwen2-Audio 19.7%，Chroma 22.6%，随机 14.3%）；模型分“内容驱动”和“声学驱动”两类；Chroma 的风格信息在 thinker 音频编码器到 LM 的边界处几乎塌缩（CKA 降到约 0.03–0.06）。https://arxiv.org/html/2609.00727 ——含义（推断）：即使把隐状态给 talker，隐状态里可能本来就没有多少用户语气信息。
- **TextPro-SLM（2605.05927）**：指出 thinker–talker 的输出侧已经“像文本 LLM”，转而从输入侧缩小模态差距（WhisperPro 编码器同步输出文本 token 与韵律 embedding）。（仅读到搜索摘要/摘要级，全文 PDF 抓取乱码，未核实细节。）https://arxiv.org/pdf/2605.05927

### 5.2 已有的“让上游信息起作用”的做法
| 技巧 | 出处与证据 |
|---|---|
| 信息瓶颈 / 蒸馏出“表达意图”latent，再用 AdaLN 调制文本 embedding | SASLM：VIB 编码器把隐状态蒸馏为表达意图 Z，目标 = 最大化给定上下文下语音重建的互信息、惩罚 Z 与词嵌入的互信息（压缩掉词汇信息）；先冻骨干训前两阶段，再解冻最后一层联合优化文本预测与语音重建；最后做闭环“自奖励”对齐。3B 参数 + 800 小时表现力语音在 EchoMind 上超过 10 倍大的 Qwen3-Omni-30B（F0-Var 63.44 vs 49.76；总分 4.33 vs 4.25，论文数字）。https://arxiv.org/html/2604.11424 |
| 专门的情感轨迹预测头 + AdaLN | Empathy Omni（2508.18655）：LLM 加情感预测头，把末层隐状态映射为逐 token 的情感向量，解码器通过 AdaLN 吃它（外加 GateFusion）；去掉融合模块，Emotion GPT Score 3.97→3.15，语音情感 MOS 4.23→3.85，WER 5.61→6.42（注意消融是整个融合模块，不单独隔离隐状态）；使用自建 20 万条情感对话数据。https://arxiv.org/html/2508.18655v3 |
| 条件随机丢弃（condition dropout） | Sympatheia 对 1/3 的非中性样本丢弃 VA 条件，使模型无条件也能工作、有条件时学会使用（2606.00851）。https://arxiv.org/html/2606.00851 。另外 DMP-TTS 用分层条件 dropout + chained CFG（风格 0.3、音色 0.5、文本 0.5），Koel-TTS 同时训练有/无条件并用偏好对齐让输出遵循条件（两条为搜索摘要，未核实全文）。https://arxiv.org/html/2512.09504 、https://aclanthology.org/2025.emnlp-main.1076.pdf |
| 情感监督用“带情感的合成数据”注入解码器 | FreezeEmpath：IndexTTS2 + ESD 情感参考音频把共情文本合成为带情感韵律的语音 token，只训语音解码器（其余冻结）；对比“同文本用 IndexTTS2 中性情感合成”的级联：Acoustic（含情感表现）7.24 vs 5.91，WER 5.13 vs 3.39。https://arxiv.org/html/2604.18159 |
| 分阶段解冻与保智能 | MiniCPM-o 4.5（只训新模块）、Freeze-Omni（LLM 全冻）、Fun-Audio-Chat（Core-Cocktail：两阶段 + 参数合并）、SASLM（先冻再解冻最后一层）。 |
| 门控融合文本 token 与隐状态 | LLaMA-Omni 2-7B 消融（Table 2，S2S 得分 / ASR-WER）：完整 4.15 / 3.26；去掉 gate、直接相加 4.02 / 4.89；再去掉文本 embedding、只用隐状态 3.88 / 6.83——即“只用隐状态”最差，文本 token 不可缺（指标是内容质量与可懂度，不是情感）。https://arxiv.org/html/2505.02625 。Qwen2.5-Omni 同样“隐状态 + 采样 token”。 |
| 引入用户音频/历史音频作条件，而非只给语义隐状态 | Hello-Chat、MOSS-TTS-Realtime、CSM、SASLM 的“声学上下文”优于“语义上下文”（见 5.1）。 |
| Tag/条件对比引导并蒸馏 | TCG：对只差一个标签的两条文本做预测对比，蒸馏进 flow-matching 目标，推理时无需 CFG 双次前向（2611.35660）。 |
| 对比式/互信息目标、专门针对 talker 条件塌缩的方法 | 除 SASLM 的 VIB 外，没有找到专门针对“talker 条件塌缩”的对比学习论文（未找到）。 |

---

## 6. (f)：什么让语音有“人味”——有来源的结论与数据需求

| 要素 | 有来源的结论 | 数据需求 |
|---|---|---|
| 上下文相关韵律 | CSM：自然度（无上下文）已饱和——听众分不出 CSM 与真人；加入前 90 秒音频+文本上下文后，听众稳定偏好真人。https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice 。FireRedTTS-2 称独白 TTS 看不到前文，情绪韵律不一致。https://arxiv.org/html/2509.02020 | CSM 约 100 万小时转写+说话人分离的公开音频；FireRedTTS-2 30 万小时对话后训练；MOSS-TTS-Realtime 超 100 万小时多人对话；FireRedTTS-2 的情绪聊天微调仅 15 小时单一声音 6 种情绪（合成上下文） |
| 对用户情绪回应（empathetic response） | FreezeEmpath：把情感特征显式给冻结 LLM，LLM 自身有共情能力（共情主要来自“文本回复内容”）；Fun-Audio-Chat 在内部集上 paralinguistic-cue 共情 3.85（8B）> GPT-Audio 3.20，但作者自认“不稳定”。https://arxiv.org/html/2604.18159 、https://arxiv.org/html/2512.20156v1 | 情感对话数据：Empathy Omni 自建 20 万条；FreezeEmpath 用 InstructS2S-200K + 中文 20 万轮 |
| 不流利与填充词 | MoonCast：自发性很大程度由**脚本文本**决定，脚本里需要口语细节示例；NVSpeech 把“uhm/oh”等词汇化感叹词作为行内标注。https://arxiv.org/html/2503.14345 、https://arxiv.org/html/2508.04195 | 文本侧：LLM 写口语脚本；语音侧：真实录音 + 词级标注 |
| 笑声与呼吸 | 行内标签（`[laughter]`、`[breath]`、`[Sigh]`）已被 CosyVoice 3、JoyAI-Talker、Higgs v3 采用；实现率只有约一半（见 §4）。 | Emilia2 的 93.3 万条 NV 标签；NVSpeech 4.8 万条人标；NonverbalTTS 17 小时 |
| backchannel | Haru-4B：在 4000 万小时真实语音（其中 1300 万小时分离的全双工对话）上，无合成轮流对话，模型自己学会 backchannel、重叠；https://blog.higurashi.ai/melte/haru4b/ 。开源双轨对话数据集共 15 小时（中英），含重叠、backchannel、笑声，微调 TTS 后主客观指标提升。https://arxiv.org/html/2509.04093 。VoiceChat-TTS 的对话数据中混入 Fisher 与内部真实对话，原因是“合成难以完全再现的自发 backchannel、自然轮次转换”。https://arxiv.org/html/2608.13831 | 真实对话录音（双轨）；合成数据可控但有域差（Full-Duplex-Bench v1.5 作者自述合成重叠与自发人声在情绪、不流利方面有域差，搜索摘要，未核实） |

补充观点（事实）：
- PersonaPlex 只用 2,250 小时合成对话（客服 1,840 h + 问答 410 h）就在 DMOS 上胜 Gemini 与 Qwen-2.5-Omni，说明“合成 + Moshi 底座”足以在角色与音色可控性上取胜；但此数据是人工合成，不含情绪起伏的真实分布（推断）。https://arxiv.org/html/2602.06053v1
- Doubao 把“人味”放在预训练多模态交错数据和 scaling 上，无细节披露。https://seed.bytedance.com/en/blog/doubao-realtime-voice-model-is-available-upon-release-high-eq-and-iq

---

## 7. 归纳

### 7.1 四条路线对比（表中结论为基于上文来源的归纳；带“推断”的为我的判断）

| 维度 | (a) 吃 LLM 隐状态的 talker | (b) LLM 直出 codec token | (c) 带上下文的对话式 TTS（外挂） | (d) 文本通道带风格/副语言标签 |
|---|---|---|---|---|
| 人味上限 | 理论高，但公开证据弱：SASLM 消融里直接加隐状态仅 4.17→4.20 且 WER 3.61→8.29%；Qwen3-Omni 已撤掉隐状态直连；Fun-Audio-Chat 自认表现力/共情“不稳定”。要有效需瓶颈/调制/声学上下文（SASLM、Hello-Chat、Empathy Omni） | 最高（端到端，笑、气口、重叠、backchannel 可自发出现），但需要真实对话规模：Haru-4B 4000 万小时、Moshi 700 万小时；PersonaPlex 用 2,250 小时合成只得到角色/音色可控 | 中到高：CSM 无上下文已饱和，有 90 秒上下文时仍输真人，说明有差距但方向对；MOSS-TTS-Realtime 声称用 250 万+100 万小时（有效性无公开消融，未核实） | 中：能执行“指令式”风格与行内笑/叹，但 NV 类别实现率约 40–52%，且无法传递用户精确的语气细节（JoyAI 自述） |
| 对 LLM 智能的影响 | 取决于是否解冻：冻结（Freeze-Omni、MiniCPM-o 4.5、FreezeEmpath）可保智能；联合训练（Fun-Audio-Chat 用 Core-Cocktail 缓解）有遗忘风险 | 最大：Moshi 类知识测试明显落后（Fun-Audio-Chat 报告：33.17% vs 54.89%，S2M-T）；小骨干（Haru-4B 作者自述）受限 | 无（TTS 外挂，LLM 不动） | 小：JoyAI 称在 T2T/S2T 基准保持竞争力；但 Thinker 需学会输出标签 |
| 数据与算力 | 中：Hello-Chat 271 万小时 Talker 数据；SASLM 仅 3B+800 小时表现力数据；FreezeEmpath 只训语音解码器，数据 ~40 万轮 | 极高（见左）；PersonaPlex 路线（Moshi 底座上微调）很低：8×A100 训 6 小时 | 中：从现有 TTS 加上下文微调，FireRedTTS-2 的情绪聊天微调仅 15 小时；自训需百万小时级（CSM、MOSS） | 低到中：标签数据有现成开源（Emilia2 933K NV、NVSpeech 4.8 万人标）；需要 VC 扩充目标音色表现力语料（JoyAI 做法） |
| 流式与可打断 | 好：Qwen3-Omni 首包 234 ms；MiniCPM-o 4.5 全双工；VITA-Audio 零音频 token 延迟。可打断取决于主干是否全双工 | 好：天然全双工，Moshi/PersonaPlex 原生打断；Haru-4B 端侧 65 ms（自测） | 取决于模型：MOSS-TTS-Realtime TTFB 180 ms、可流式文本输入；VibeVoice-Realtime 约 300 ms 但无上下文；CSM 偏块式 | 好：与现有“文本流 + 控制符”完全兼容（VoiceChat-TTS 的 interruption token 可在不重置 KV cache 下打断） |
| 工程风险 | 条件塌缩（talker 忽略隐状态）、WER 恶化、与 Thinker 绑定无法独立换 TTS（Qwen3-Omni 的解耦动机） | 数据量、智能下降、难以迭代（改语音要重训主干） | 对话音频条件在推理时增加前缀长度与 KV；上下文被忽略的风险；许可（Higgs v3 非商用；CSM 1B 开源） | 标签词表与标注噪声、实现率低、文本里的标签占 80 ms 帧预算、TTS 必须学会标签 |

### 7.2 针对“冻结文本 TTS → 有人味”的升级路径（**以下全部为我的推断**，非来源结论）

前提：Thinker 已有，每 80 ms 输出文本 token 或 PAD；TTS 为 Dots TTS 2.2B（Apache-2.0，double-streaming 接口一次推一个 token）；算力为单节点 8×A800-80GB。

**路径 A（改动最小）：文本通道 + 轻量 TTS 微调，不动 Thinker 的语音接口**
- 做法：让 Thinker 在文本流里偶尔插入少量（≤约 10 个）风格/副语言标签与简短指令，如 `[laughter]`、`[sigh]`、`[uhm]`、情感/语速短语；用口语化脚本（MoonCast 经验：脚本里写入填充词等口语细节）；TTS 侧用带标签数据微调 Dots TTS（LoRA 或全量，2.2B 在 8×A800 可行）。标签数据：Emilia2 NV 子集、NVSpeech、NonverbalTTS，加上 JoyAI 式“把表现力录音经语音转换搬到目标配音演员音色”扩充目标音色的表现力语料。Thinker 侧的标签与“用户音频情绪”的对应关系，可参考 JoyAI 的 PAER（先抽用户属性/情绪再写回复）或 Step-Audio 2 / FreezeEmpath 的 LLM 脚本 + 情感标签合成。
- 前提：目标音色（配音演员）上要有表现力数据，否则微调会拉回朗读风格；需要一个可靠的用户情绪标签来源（可由现有 ASR 编码器侧加一个情绪头）。
- 主要风险：标签实际实现率只有约一半（TCG 论文：40.6%→50.5%）；标签占用文本流、与 80 ms 帧预算相互影响；标签数据噪声；标签是离散低带宽接口，传不了用户的精确音高等细节（JoyAI 自述）。优点：不改流式与打断机制。

**路径 B（中等改动）：给 TTS 加“对话上下文”条件——用户上一轮音频 + 对话历史，并加低维风格旁路**
- 做法：在 Dots TTS 前缀里放入“用户上一句的声学特征（codec/语义 token 或编码器输出）+ 近几轮文本”，参考 MOSS-TTS-Realtime、Hello-Chat 的 Acoustic Context 与 CSM 的交错输入；用户说话时即可预填充前缀，不占响应延迟（推断）。同时从 Thinker 抽取一个小维度的“表达意图”向量（SASLM 式 VIB 瓶颈 + AdaLN，Empathy Omni 的情感轨迹头），而非整层隐状态直连。训练时对上下文与旁路做随机丢弃（Sympatheia 的 1/3 条件 dropout）。
- 数据：真实双人对话录音（双轨更好）+ 目标音色转换；SASLM 在 800 小时表现力数据上有效，FireRedTTS-2 的情绪聊天微调仅 15 小时，所以量级应可控（推断）。需要“上下文互换”测试（把用户上一句换成别的情绪，看输出韵律是否变化）来检验有没有塌缩。
- 前提：Dots TTS 的代码允许前缀扩展与微调；需要把双人对话切成（用户上文 → 助手回复）对并转换助手端为配音演员音色。
- 主要风险：条件被忽略（需 dropout + 对比评测）；SASLM 的数据显示“语义上下文”会伤发音，所以条件应以**声学**上下文为主；上下文变长会增加 KV 与延迟；打断时的上下文一致性要用控制符（interruption token）保持。

**路径 C（改动最大）：联合训练“Thinker→意图瓶颈→talker”，必要时解冻 Thinker 最后一层或换成 hidden-state talker**
- 做法：SASLM 配方——先冻骨干训瓶颈与语音头，再解冻最后一层联合优化文本预测与语音重建，最后闭环自奖励对齐；或直接复用 FlexiSLM / Fun-Audio-Chat 之类的 hidden-state talker 作为起点。
- 前提：能接受 Thinker 不再完全冻结；需要对智能做回归测试（Fun-Audio-Chat 的 Core-Cocktail 参数合并、MiniCPM-o 的“只训新模块”是可参考的保智能策略）。
- 主要风险：团队自己已试过、talker 忽略隐状态；SASLM 之外的公开证据很少；会破坏“可独立更换 TTS”这一当前优势；评测需要新基准（EchoMind、VStyle、Expresso CMOS）。

**建议的评估与排序（推断）**：A 与 B 可并行，B 的上下文条件+A 的标签接口互不冲突；C 只在 A/B 在“上下文互换测试”和人评上没有显著收益时再做。无论哪条，先建立一个对照评测：同一回复文本、在不同用户情绪/上文下合成，比较人评“适当性”（CSM 的 CMOS-with-context 范式）。

---

## 8. 未能核实 / 仅二手来源的条目

- Qwen2.5-Omni：qwen-tts-tokenizer 的具体帧率、权重许可；是否有“隐状态带来韵律增益”的消融——所读段落未找到。
- Fun-Audio-Chat-8B 许可；Kimi-Audio 权重许可；MiMo-Audio 权重许可；GLM-4-Voice 权重许可；MiniCPM-o 2.6 的 TTS 细节（仅读到摘要页）。
- Sesame CSM：首包延迟、流式能力未读到数字；README 的 Apache-2.0 为博客承诺，仓库 LICENSE 未单独核对。
- FireRedTTS-2、IndexTTS2、CosyVoice 3：权重许可未核实；FireRedTTS-2 首包延迟数字未取。
- MOSS-TTS-Realtime：“用户先前声学”条件的有效性无公开消融；其 TTFB 为厂商自测（单张 L20）。
- Qwen3-TTS：Table 2 的 97/150 ms 来自搜索摘要与摘要段落，原表未逐行核对；是否支持用户音频作条件，全文未核实。
- Higgs v2/v3：v3 首包延迟、对话音频条件未披露；v3 许可为非商用（已读）。
- Dia：无流式/延迟说明。
- Seeduplex：未找到技术报告；豆包页面仅有产品级描述，结构/数据/参数量均未披露。
- Haru-4B：65 ms 延迟、是否能打断为作者自测；NemotronLabs VoiceChat 与 Haru-4B 的“人味”评测数字未找到。
- TextPro-SLM（2605.05927）、DialInstruct-TTS 之外的 ISCSLP CoT-TTS 竞赛系统、EchoChat（2610.04826）、NonverbalTTS / NonVerbalSpeech-38K、DMP-TTS、Koel-TTS、Full-Duplex-Bench v1.5 的域差论断：仅见搜索摘要，未读全文。
- “talker 因条件塌缩忽略隐状态”的专门公开论文（含对比/互信息目标）：除 SASLM 外未找到；AmphionLive 自己的观察（论文内）与 SASLM 的消融相互印证。
- 本文所有 2026 年 arXiv 编号来自检索返回结果与抓取页面，未另行与 arXiv 官方列表比对。
