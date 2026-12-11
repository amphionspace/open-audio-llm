# 开源（开放权重）全双工 / interaction 语音对话模型：架构与训练配方调研

调研日期：2026-12-11。方法：WebSearch 定位 + 抓取原文（arXiv HTML、HF model card、GitHub README、官方博客）。文本缓存在 `scratch/fd-survey/txt/a-*.txt`。
约定：每条事实后跟来源；“（未核实）”= 只见二手来源；“未披露/未找到”= 原文没写或没找到；“【推断】”= 我的判断，与事实分开。
说明：Sophon-Realtime v2、DuplexJev 的数字全部是厂商自报（README / 自家技术报告），尚无独立复现。

---
## 第一部分：逐系统档案（A 组：Moshi 系 / NVIDIA / 半双工转全双工）

### 1. Moshi（Kyutai，2024-09）
1. 发布/机构/许可：Kyutai；论文 arXiv 2410.00037；权重 CC-BY 4.0，代码 MIT/Apache（Rust 后端），训练全流程未开源，仅有 moshi-finetune 微调库（二手汇总，未核实）。https://arxiv.org/abs/2410.00037 ；https://github.com/kyutai-labs/moshi 。参数：7B Temporal Transformer（Helium 7B 文本 LLM 初始化）+ 小 Depth Transformer（随机初始化）。https://arxiv.org/html/2410.00037
2. 输入：Mimi 流式 codec，12.5 Hz，8 码本×2048，1.1 kbps；用户音频作为独立 token 流输入，模型始终听。论文称“可利用用户的语言与非语言信息”（原文陈述，非评测）；未找到情绪/笑声/环境声的专门评测。https://arxiv.org/html/2410.00037
3. 双工：并行双流（user 8 层 + moshi 8 层 + 文本 inner monologue，共 2Q+1=17 流），决策粒度 80 ms（每帧）；理论延迟 160 ms，L4 上实测 160–200 ms（二手，未核实：x.com/_philschmid）。https://arxiv.org/html/2410.00037
4. 输出：LLM（Temporal）每帧出文本 token，Depth Transformer 逐码本生成 Mimi 8 个码本；Inner Monologue = 先文本后音频；固定音色（Moshiko/Moshika），不支持克隆；论文称可生成任意情绪/风格（原文陈述）。
5. 训练：4 阶段——7M 小时无监督音频预训练（Temporal 用 Helium 初始化，混 50% 纯文本 batch）→ 多流后训练（diarization 模拟）→ Fisher 2000 h 真实双通道电话对话 + 170 h 自然对话 → 指令微调（>20k 小时合成语音，TTS 合成）。算力：H100 + FSDP，卡数/时长未找到（文中只给 Helium 500k steps、batch 4.2M tokens）。https://arxiv.org/html/2410.00037
6. 评测：论文评 Spoken QA（Llama Questions / Web Questions / TriviaQA）与语言建模；论文发表时 Full-Duplex-Bench 尚不存在，FDB 数字只能来自第三方：Sophon README 自跑称 Moshi 的 FDB v1.0 turn-taking 为 49.4（厂商自报，未核实）。https://github.com/adventists-ai/sophon-realtime
7. 开放：权重 + 推理代码 + 微调库；数据（7M 小时）不开放。
8. 局限：论文未单设 Limitations 节；文中承认音频安全评估不成熟（仅评了文本毒性）。

### 2. PersonaPlex-7B-v1（NVIDIA，2026-01-15 发布；论文 arXiv 2602.06053）
1. NVIDIA ADLR；Moshi 微调（Helium 7B + Mimi）；代码 MIT，权重 NVIDIA Open Model License。https://github.com/NVIDIA/personaplex ；https://arxiv.org/html/2602.06053
2. 输入：同 Moshi（Mimi 12.5 Hz 离散）。情绪/非文本：论文只说“发布版加了 Fisher 1217 h，改善自然 backchannel、表情和情绪化回应”，属输出侧；未找到听觉感知评测。https://arxiv.org/html/2602.06053 （附录 A）
3. 双工：Moshi 同构（三路输入：用户音频、agent 文本、agent 音频），80 ms。新增 Hybrid System Prompt：文本角色段 + 语音示例段（语音段放 agent 音频通道做零样本克隆）。
4. 输出：Moshi 的 Depth Transformer 出 Mimi 码；零样本音色克隆（WavLM-TDNN 相似度评测）。
5. 训练：Moshi 权重初始化后微调；合成对话 1840 h 客服（105,410 段）+ 410 h 通用 QA（39,322 段）；发布版再加 Fisher 7,303 段（1,217 h）。**算力：8×A100，约 6 小时**（24,576 步，batch 32，序列 2048 帧=163.84 s）。https://arxiv.org/html/2602.06053
6. 评测：Full-Duplex-Bench + 自建 Service-Duplex-Bench（50 场景×7 题）。论文称“服务角色遵循仅次于 Gemini Live”；DMOS 3.90±0.15（FDB）。（具体 FDB 表格见原文 Table 2，此处未抄。）NemotronLabs 与 Sophon 的对比表给出 PersonaPlex FDB v1.0 turn-taking 平均 68.7（Sophon 自跑，见 §Sophon）。
7. 开放：权重、推理/离线评测代码；训练数据（合成 prompt+对话）未见开放（未找到）。README：系统 prompt 现钉在 2048 帧上下文内，“对话记忆仍有限”。https://github.com/NVIDIA/personaplex
8. 局限（论文结论）：未来工作为后训练对齐与外部工具接入；README 称会话记忆有限。

### 3. NemotronLabs VoiceChat-11B（NVIDIA，2026-08-03；arXiv 2609.21967）
1. NVIDIA；HF 卡 Release Date 2026-08-03（网搜见 NGC 写 07-16，来源不一致，以 HF 卡为准）；license OpenMDW-1.1；11B；LLM 为 Nemotron-Nano-9B-v2-Base（hybrid Mamba/Transformer），编码器 Nemotron-Speech-Streaming-En-0.6b（530k h 训练，2026-03-13 发布）。https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B ；https://arxiv.org/html/2609.21967
2. 输入：128-bin log-Mel→600M cache-aware FastConformer，8× 下采样，80 ms/帧，**左看 70 帧、无右看**，全因果。另挂辅助 RNN-T 分支出用户转写。**这与我们 AmphionLive 的编码器同源（都是 Nemotron streaming ASR）**。情绪/声音事件：论文与模型卡未见相关评测，也未声称；局限段提到强噪声/混响/竞争语者下鲁棒性有限。https://arxiv.org/html/2609.21967 §7
3. 双工：80 ms 帧锁定（12.5 Hz）；并行输出流：agent 文本 + function-call 通道；无外部 VAD。
4. 输出：**文本通道 → 独立训练的 TTS 解码器**（Gemma-3 骨干 778M + 199M 因果 codec，22 kHz，12.5 Hz×31 层 RVQ，Mixture-of-Gaussians 头；3 秒参考音频做零样本克隆）；主干训练时 audio loss 权重 0，两部分梯度不互通。克隆在长上下文有说话人漂移（SECS 下降）。TTS 只吃文本（不吃主干隐状态）【按论文描述：解码器消费响应文本 token + 音频 prompt】。https://arxiv.org/html/2609.21967 §2.3、§Appendix
5. 训练：只有 CPT + SFT 两阶段；CPT 把纯文本语料切成句子交替的伪对话，TTS 合成成双通道（loss 只算 agent 文本）；SFT 混合数据；~550k 小时音频（真实 + TTS 合成混合，HF 卡）；**64 GPU（8 节点×8）、bf16、lr 5e-5**，GPU 型号与时长未披露。https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B ；https://arxiv.org/html/2609.21967 §3
6. 自报评测：FDB v1.0——Pause TOR(synthetic) 0.153 / (Candor) 0.255；smooth turn-taking TOR 0.82，延迟 448 ms；interruption TOR 1.0，延迟 480 ms，GPT-4o 4.33；FDB v1.5：backchannel 后 93% 继续说话；VoiceBench 归一化均分 55.1（卡称开放全双工第 2）；FDB v3：工具选择 82.5%，参数准确率 42.2%，Pass@1 33%（HF 卡；网搜二手写 44.2% 与 HF 卡不符，取 HF 卡）；AU-Harness BFCL-v3 平均 56.1%。
7. 开放：权重（fp32 44 GB 单文件）、推理（vLLM / SGLang-Omni）、NeMo 代码分支；训练数据含内部集（Riva Speakers、Blackwell studio 等）未开放。https://github.com/NVIDIA-NeMo/Speech/tree/nemotron-labs-voicechat
8. 局限（原文）：音频上下文最长约 2 分钟；知识/推理/指令遵循弱于 Nemotron-Nano-9B-v2 原模型；工具 ≤5 个为宜；工具执行期间不能 barge-in；强噪声/混响下鲁棒性有限。
【注】CharDuplex 参考文献里还有一条 “NVIDIA has released nemotron-3 voicechat”（LinkedIn，Artificial Analysis 转发，2026-03 左右）——可能是更早的 Nemotron 3 VoiceChat 版本，与上述 11B 的关系未核实。https://arxiv.org/html/2609.34461

### 4. D2：Dialogue-to-Duplex（MIT CSAIL / MIT-IBM，arXiv 2610.17124，2026-10-12）
1. 方法而非单一模型：把半双工 SLM 转成全双工。应用于 Qwen3-Omni-30B-A3B（MoE）与 LLaMA-Omni 2-7B（Qwen2.5 + Whisper-large-v3）。许可/权重：未找到（有 demo 页 https://d2-duplex-demo.github.io/ ，未见权重发布声明）。https://arxiv.org/html/2610.17124
2. 输入：保留原编码器（Qwen3 的 AuT 12.5 Hz / Whisper-v3 10 Hz），经“解码器无关表征蒸馏”改成流式（chunk 内双向、跨 chunk 因果）。Stage I 仅约 338 h LibriSpeech + 66.4 h AVQA、3 万步。非文本感知：沿用 Qwen3-Omni 编码器，论文未单独评测情绪/声音事件。
3. 双工：按 chunk（k×Δ，可选 80 ms 至 1040 ms；主结果 12.5 Hz=80 ms）；每 chunk 决定输出 PAD / RESPONSE / INTERRUPT 控制 token；上采样控制 token 权重 20、PAD 0.05。
4. 输出：沿用原模型的 Talker（Qwen3-Omni：Thinker 隐状态+文本喂 Talker 出 16 码本，Code2Wav）——即“吃 LLM 隐状态的 talker”。语音合成占端到端延迟的大头（原文局限）。
5. 训练：Stage I 蒸馏（~400 h，Qwen3-Omni 各配置 4×RTX PRO 6000 / 2×L40S，约 1.6–2 h）；Stage II LoRA（r=32/128）SFT 约 380 h InstructS2S-200K + 200 h SODA + 100 h AVQA，1 万步；4×RTX PRO 6000 / 2×H200 约 12–13 h。**极小算力**。https://arxiv.org/html/2610.17124 附录 C
6. 自报：Qwen3-Omni-D2 @80 ms：turn-taking TOR 99.2%，延迟 521 ms，interruption TOR 99.5%，VoiceBench 70.1（比最强对比全双工基线 MiniCPM-o 4.5 高约 9.1）；1040 ms chunk 为 73.0。
7. 开放：论文原文未写发布；第三方清单 Awesome-Full-Duplex-SDM 列为“Code + weights”（GitHub penguinfish1688/D2-dialogue-to-duplex，未核实）。https://github.com/Ruiqi-Yan/Awesome-Full-Duplex-SDM
8. 局限（原文）：语音合成模块占延迟大头，限制了可选骨干；训练数据由轮次制对话构造而非真实全双工；pause 处理仍弱（Qwen3-Omni-D2 在小 chunk 时）。
【对我们】配方最便宜；但 Qwen3-Omni-30B 推理是 MoE 30B，且未开放。

### 5. DuplexSLA（StepFun 等，arXiv 2605.20755）
1. StepFun + 北大/NTU 等；7B，由 Step-Audio 2 mini 初始化；许可/权重未找到（论文未见发布声明；第三方清单标 “To be released”，GitHub hyzhang24/DuplexSLA，未核实）。https://arxiv.org/html/2605.20755
2. 输入：每 160 ms chunk 含 2 个 80 ms 因果连续用户音频特征（编码器细节未逐项核实）。非文本感知：未找到评测。
3. 双工：160 ms chunk，**三通道**：连续用户音频 / 离散助手音频（TA4：1 个文本锚 + 4 个 40 ms 音频 token）/ 文本 action 通道（每 chunk ≤10 token，含 planning 与 tool-call JSON）。
4. 输出：LLM 直接生成离散音频 token（Step-Audio 系 codec 细节未逐项核实）。
5. 训练：CPT ~500k 小时音频 + 1.92M 文本样本；后训练 ~50k 小时；GPU 未找到。
6. 自报：自建 DuplexSLA-Bench，4 场景均亚秒延迟；无上下文预填设置下延迟约 0.3 s 量级、工具调用精度与 ASR+LLM 级联相当、延迟低 3–4×（原文表 7，具体数字未抄）。
7. 开放：未找到。 8. 局限：未单设局限节（未找到）。
【对我们】“动作通道”思路可借；训练量（550k 小时）远超我们。

### 6. CharDuplex（NTU 等，arXiv 2609.34461，2026-09-28）
1. NTU/AI Singapore；由 GLM-4-Voice 初始化；许可/权重未找到。https://arxiv.org/html/2609.34461
2. 输入：冻结的 WhisperVQ 离散 token，12.5 Hz（GLM-4-Voice 的 tokenizer）。非文本感知：无评测。
3. 双工：用户语音流 + 响应文本/控制流，同一帧时钟逐帧相加后喂因果主干（12.5 Hz=80 ms）。
4. 输出：**LLM 主干冻结后另训**一个自回归 Transformer 把响应文本转成 codec token，用 CosyVoice2 流式 flow-matching 解码器出波形（文本→TTS 式）。
5. 训练：通用全双工 SFT（语料 530k h 语音续写 + 70k h 指令 QA + 20k h ASR-QA，沿用 Wu et al. 2026）→ 角色 SFT（70 角色、40,608 段、756 h，Qwen3.5-397B 生成 + Qwen3-TTS 合成）→ FDGym（LLM 模拟用户 + GRPO，每次 32 条轨迹）。GPU 未找到。
6. 自报：SpeechRole-Eval 平均 0.785，较 PersonaPlex +0.134；FDB 数值见论文 Table 3（未抄）。
7. 开放：未找到。 8. 局限：未找到专节。
【对我们】对“语音随上下文变化/人设”有参考价值：RL + 模拟用户。


---
## 第二部分：逐系统档案（B 组：多模态/omni 系、2026 下半年新开源、早期工作）

### 7. MiniCPM-o 4.5（OpenBMB/THUNLP + ModelBest，arXiv 2604.27393，2026-04-30）
1. 9B；Apache-2.0（代码与权重）；由 Qwen3-8B 语言骨干 + SigLIP ViT(417.8M) + Whisper-Medium 编码器(307M) 组成，用 MiniCPM-V 4.5 预训练 ckpt 初始化，新增音频投影、LLM→语音投影与语音解码器随机初始化。https://arxiv.org/html/2604.27393v1 ；https://github.com/OpenBMB/MiniCPM-o
2. 输入：Whisper-Medium 以 chunk 流式编码，50 token/s，两层 MLP 5× 压缩到 10 token/s；**这是通用（非 ASR 专用头）编码器**。证据：论文表 4 报告 MELD（情绪识别）、MMAU 上领先；speech generation 的 Expresso/ESD 情绪风格控制也报。MELD 的具体分值此处未抄（原文表 4）。https://arxiv.org/html/2604.27393v1
3. 双工：**按 1.0 s 时间片（chunk）**交替：每片先吃新感知 token，再生成输出，输出可为 [listen]；消融（表 1）显示 0.2 s、0.1 s 片明显劣化，1.0 s 最优；显式边界 token 更好。决策粒度 1 s（D2 论文称 k=10、Δ=100 ms，一致）。
4. 输出：LLM 只出文本（每秒 3–4 步），Llama 小型语音解码器（~0.3B）吃“文本 token + LLM 隐状态”出 S3（CosyVoice 系）语音 token，TAIL 策略按播放进度自适应时间对齐交织；支持参考音频克隆（多模态系统 prompt）；Expresso/ESD 情绪风格控制评测称最佳；SeedTTS ZH CER 0.86 / EN WER 2.38。即 “LLM 隐状态驱动的 talker”。
5. 训练：分阶段——先冻结预训练部分只训新模块（对齐 Whisper 与语音解码器），再全参联合预训练（视觉/语音/omni 混合）；数据：数百万小时无标注语音 + 配音演员录制表现力语料 + 大规模网络音视频。**GPU 数与时长：未找到**；总小时数未找到。
6. 评测：论文主打视觉/omni；单卡 4090 BF16 154 tok/s、19 GB；D2 论文复评 VoiceBench 约 61（D2 称其为最强全双工基线，70.1−9.1）（二手引用，未核实）。
7. 开放：权重 + 代码（Apache-2.0）；API；数据不开放。
8. 局限（原文）：长时动态真实流式场景的基础能力与稳健性不足；全模态流式下语音偶发不稳（读错、中英混杂）；网络差时延迟/丢段；主动行为较简单。

### 8. Gander（Omni-Interaction-Gander，arXiv 2609.08977，2026-09-09，作者列表 Orantqing 等）
1. 9B，Apache-2.0（README：代码 Apache-2.0；权重在 HF Gander-Omni/Gander，权重许可未单独核实）；由 MiniCPM-o 4.5 继续训练。https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent ；https://arxiv.org/html/2609.08977v1
2. 输入：继承 MiniCPM-o 4.5（Whisper-Medium 系 + SigLIP）；README 的部署配置另需 faster-whisper-large-v3 做“托管 ASR”，把 ASR 文本作为小脑→大脑的通信信号（论文局限节：“目前主要依赖 ASR 派生信号通信”）。情绪/声音事件：论文称“表达自然的口语对话”做过人工评测；训练含噪声/babble/回声等增强。未找到情绪/声音事件专项数。
3. 双工：1 秒因果单元；每单元动作如 speak / listen / 任务调度（task_send 等）；Cerebellum（实时 Thinker+Talker）+ 异步 Brain（可换，如 Codex）。
4. 输出：Thinker 隐状态 + 对齐文本（8 文本 token ↔ 50 个 S3 token）→ detached Talker → 因果 flow-matching 解码器；Talker 可单独训练、Thinker 冻结。
5. 训练：两阶段（Thinker：LLM+音频投影；Talker：TTS 投影+解码器，Thinker 冻结）；2.7M 样本：语音交互 1.01M、视听交互 1.10M、Agent 359.6K、鲁棒/负样本 229.7K；上下文 ≤128 单元 / 16,384 token。GPU/时长未找到。数据集“正在走开源流程”（README 2026-09-10）。
6. 自报：Llama Q 75.60 / Web Q 59.30；VoiceBench AlpacaEval 3.96/5，SD-QA 46.84%；FDB v3：appropriate turn-taking 100%、premature interruption 8.0%、tool-selection F1 0.759、参数准确率 0.503、strict Pass@1 0.400；WorldSense 49.62%、Daily-Omni 78.53%。
7. 开放：权重 + 推理 + 训练脚本（scripts/train.sh、YAML）；数据待放。
8. 局限（原文）：数据与模型规模敏感；未做 OPD/RL；Brain–Cerebellum 通信依赖 ASR 信号；长上下文记忆。

### 9. Realtime-Venus（Ant Group inclusionAI + 清华，arXiv 2609.13814）
1. 两个 9B：Venus-Omni（视听）、Venus-Audio（纯音频）；由 MiniCPM-o 4.5 适配；HF 卡 license apache-2.0（论文页 CC BY-NC-SA 4.0 是论文版权）。https://huggingface.co/inclusionAI/Realtime-Venus ；https://arxiv.org/html/2609.13814v2
2. 输入：同 MiniCPM-o 4.5（Whisper-Medium，~10 音频特征/s；Audio 版去掉视觉分支）。**证据**：论文表“Audio understanding”中 Venus-Audio 在 MMAU、MMAU-Pro 上对比模型中最高，MMAR 第二（仅次于 Qwen3-Omni），MMSU 低于 Qwen3-Omni 与 Fun-Audio-Chat——说明通用编码器 + 后训练仍保留声音/音乐/语音理解能力。https://arxiv.org/html/2609.13814v2
3. 双工：1 秒单元；三条同步流（用户/助手/后台结果）；单元内输出：控制 + 前台文本 + 对齐 S3 token + 可选“委派指令”交给 Harness。
4. 输出：文本 + 对齐 S3 语音 token（~25 token/s）→ 流式 flow-matching；LLM 隐状态保留上下文韵律。训练数据管线里显式加入笑声、呼吸、填充停顿等（§6 “paralinguistic and acoustic realization”）。
5. 训练：统一后训练配方（离线理解 + 主动双工轨迹 + 委派流程）；GPU/小时未找到。
6. 自报：FDB v1.5：打断后响应 75%，backchannel/他人语音/背景语音的“继续说话”率 97%/88%/86%（称优于 Gemini 3.1 Live 与 GPT-4o）；FDB v3：Audio 参数准确率 52.2%、Pass@1 42.0%。VoiceBench AlpacaEval 并列最高、Llama Q 与 Speech CMMLU 最高。
7. 开放：权重（Omni+Audio）+ 自定义 Transformers 代码；训练代码/数据：未找到。
8. 局限：论文结论承认“非打断场景下连续性强”，打断场景相对弱（75%）。
【衍生】Duopra（arXiv 2611.25773）在 Venus-Audio 上做协议 SFT + 全双工 RL + 仅投影层修复 talker 条件：Pass@1 4.7%→44.7%（Qwen3-8B 后端），直调工具 47.7%。https://arxiv.org/html/2611.25773

### 10. Sophon-Realtime v1 / v2（Adventists AI，v1 2026-11-08，v2 2026-12-08，arXiv 2612.12517）【厂商自报】
1. Apache-2.0；v1：32B 脑（Qwen3-VL-32B-Instruct 改造）+ 4B（DuplexJev-4B-Para，Qwen3-4B）；v2：27B 音频语言模型（报告写底座 “Qwen3.8-27B”，原文如此）+ 2B 语音模型 = 29B。https://github.com/adventists-ai/sophon-realtime ；https://arxiv.org/html/2612.12517
2. **输入：音频直接进模型，无 ASR**——冻结语音编码器 + MLP connector（DuplexJev 同源：Qwen3-ASR-0.6B 编码器末层，2 帧堆叠→6.25 token/s，MLP→LLM，Turn 模型加 rank-16 LoRA）。**听副语言的证据（自报）**：paralinguistic 理解 51.5（LISTEN/StressTest/MSPB 11 个公开集合并，对 GPT-audio-1.5 40.9、GPT-realtime-2.1 35.6）；DuplexJev README：情绪 ESD+CREMA-D 92.0（但这两个语料在其训练集内，†标注为 held-out 说话人/句子）；LISTEN 中性文本情绪（未见语料）43.9 对 Qwen3-Omni 28.0；韵律 MSPB 90.6；非语言声音（NonverbalTTS 未见真实语音）AUC 笑/呼吸/咳/叹 0.88/0.81/0.85/0.80（32B-Para）；README 原话“转写蒸馏会让语音 LLM 对性别和情绪失聪，用单 token 答案监督可提升到 ~90%”。https://github.com/adventists-ai/duplexjev
   **这对我们最关键**：他们的“耳朵”正是 ASR 编码器（Qwen3-ASR）+ MLP + LLM，说明 ASR 编码器本身带有副语言信息，缺的是监督信号（情绪/重音/非语言声音的标签数据），而不是必须换通用编码器。【推断，需自测；注意其 ASR 编码器是否冻结、层位、LoRA 范围，以及我们的 Nemotron streaming 编码器是否保留同等信息，均未验证】
3. 双工机制：**不是逐帧并行时钟**。同一份权重扮演三个角色（turn judge / EP 推理流 / anchor 说话流），以请求形式调用；帧能量检测器只负责调度何时发问（0.2/0.35/0.5/0.8/1.3/2.0 s 静音点），模型回答 finished / still talking / back-channel / hesitating 四选一，P(finished) 过阈值即接话，2 s 无条件接话；说话时同一问题区分 barge-in 与 backchannel。决策粒度：事件触发，约 0.2 s 级。
4. 输出：LLM 写带声音标签（[laughter]、[sigh]、…）的文本 → 外部语音模型表演：Tag（表现力最强）、Flash（1.7B Sophon-TTS-Flash，40 用户/卡）、E2E（~350M 小 talker，自有引擎）；零样本音色克隆（3–10 s 参考）；16 或 40 并发/80GB 卡。v2 额外“边说边想”（thinking stream，commit 策略）。NVV-SuperBench 0.86(中)/0.80(英)（Tag）。即**“LLM 写表现力标签 + 外挂 TTS”**，非 hidden-state 驱动。
5. 训练：v2 报告：（i）对齐（仅 connector，转写/续写，>10 语种）→（ii）LoRA 阶段（多语听、turn 判断、副语言）+ 回放→ 协作训练（教师 rollout、GRPO 式 EP 训练）；总小时/GPU/时长：**未披露**。
6. 自报（README/报告，自跑）：v2：Big Bench Audio 97.1（报告称高于 OpenAI 实时模型；v1 81.8）；FDB v1.0 均值 98.2（v1 84.3）；“mm-hm”误接话 0%（v1 34.5%）；中断停止 100%；FDB v3 Pass@1 49%（v1 43%）；VoiceBench BBH/MMSU/OpenBookQA 88.5/82.3/93.6；首音最快 0.25 s（H100）。v1 32B：VoiceBench 82.8；4B：VoiceBench 62.4、BBA 44.3%。README 对比：PersonaPlex FDB 68.7、Haru-4B 64.7、Moshi 49.4（自跑，官方 scorer 口径，非原作者数字）。
7. 开放：权重（v1 32B/4B；v2 29B、4bit、GGUF）+ gateway + 启动脚本 + Big Bench Audio 评测脚本，Apache-2.0；训练代码/数据：只有 4B 微调指南，主训练代码未见。
8. 局限（报告§12）：只在英文公开基准验证；IFEval −16.8（结构损失书写格式指令遵循）；对简短事实回忆帮助小；v2 文中提到“有时先说填充语”“长问题带停顿时可能提前开口”；4B 知识弱、会自信地说错事实。

### 11. Haru-4B / Haru-122B-A10B-Preview（higurashi，2026-11-12 / 2026-12-03）
1. Apache-2.0；Haru-4B 以 Qwen3.5-4B 为底；122B-A10B-Preview 由 Qwen3.5-122B-A10B 继续预训练并微调稳定性（README 称）。https://huggingface.co/higurashi-ai/Haru-4B ；https://github.com/higurashi-ai/Haru ；https://blog.higurashi.ai/melte/haru4b/
2. 输入：用户音频 + 模型音频 + 模型文本三路嵌入逐元素相加成一个位置（而不是交错）；音频为 64 维连续潜变量，7.5 Hz（133 ms/帧），VibeVoice 声学 tokenizer（搜索结果与博客脚注一致，具体编码器结构未逐项核实）。情绪/副语言：未评测，也未声称。
3. 双工：7.5 Hz 并行三流相加；文本按 chunk 对齐 + padding + end-of-padding token 预测何时开口；决策粒度 133 ms。
4. 输出：LLM 隐状态 → 小 MLP 头（next-latent diffusion，MeanFlow 单步采样）直接出连续音频潜变量；无深度 Transformer、无离散码；字符 prompt + 参考音频控制人设和音色（训练时每条样本用同说话人参考）。
5. 训练：阶段 1 单通道语音预训练（ASR + 语音/文本续写 + 纯文本回放，数据用 Sidon 修复）；阶段 2 全双工预训练：**>4000 万小时真实语音（160+ 语种）**、其中 >1300 万小时由 FastDialogueSidon 分离出的双流对话（单条最长 60 min），**不用 LLM/TTS 合成对话**；**256×B200，约 8 天**，Megatron-LM。
6. 自报：M1 Max int8 端到端 p50 65 ms（不含 133 ms 帧化）；B300 一步 ~15 ms。无 FDB/VoiceBench 数字（第三方 Sophon 自跑 FDB turn-taking 64.7，见上）。
7. 开放：权重 + 推理代码（PyTorch/MLX/vLLM-Omni/llama.cpp）；训练代码“计划发布”，数据不开放。
8. 局限（博客）：小骨干限制回答质量，是预训练 base（不会像助手一样听指令、事实不可靠）；分离语音有分离误差，尤其重叠段。122B 需 ~250 GB 显存（bf16）或 NVFP4 单 Blackwell。

### 12. BayLing-Duplex（中科院计算所，arXiv 2606.14528，2026-06-12）
1. 基于 GLM-4-Voice（9B，Whisper-large-v3 改造的 WhisperVQ tokenizer + LLM + 解码器）；论文页 license CC BY-NC-ND 4.0（论文版权）；权重 HF BayLing-Models/BayLing-Duplex、代码 GitHub BayLing-Models/BayLing-Duplex；模型许可证未核实。https://arxiv.org/html/2606.14528v1 ；https://huggingface.co/BayLing-Models/BayLing-Duplex
2. 输入：GLM-4-Voice 的 12.5 Hz 离散 token（tokenizer 本身是**块式**编码，D2 称其需最长 4 s 输入块）。情绪等：无评测。
3. 双工：用户语音/助手文本/助手语音三通道**块交错**，N:M:N = 10:5:10（块长 0.8 s）；文本通道里放 4 个对话状态 token（含 [SILENCE]/[ASSISTANT] 等），无新增模块；决策粒度 0.8 s。
4. 输出：LLM 直接出 GLM-4-Voice 语音 token，冻结的 GLM-4-Voice 解码器（CosyVoice 系 flow-matching）出波形；固定音色。
5. 训练：公开 GLM-4-Voice ckpt → SFT 40 万段全双工（由 20 万条多轮语音对话改造，**全合成、单说话人、近场无噪声**）1 epoch，bs 32，lr 1e-5，LLM 全参 → DPO 200 步（时序扰动负例，turn-taking 间隔换成 2–5 s 均匀分布）。GPU：未披露。
6. 自报：InstructS2S-Eval：turn-taking SR@3s 92%（SFT 88.9%），interruption 100%，S2S 分 3.39（Moshi 2.17）；Llama Q 44.3%/Web Q 18.0%（SFT）。D2 论文称其延迟达数秒（D2 复评，二手）。
7. 开放：权重 + 代码。
8. 局限（原文）：训练/评测音频完全合成，抗噪/混响/多说话人未验证。

### 13. Fun-Audio-Chat（阿里 Tongyi Fun Team，arXiv 2512.20156，2025-12-23；Duplex 变体）
1. 8B（Qwen3-VL-8B 初始化）与 30B-A3B（Qwen3-30B-A3B）；Whisper-Large-v3 编码器 + CosyVoice 3 tokenizer/detokenizer（冻结）；开源 Fun-Audio-Chat-8B，Apache-2.0；**公开的是非双工 8B（README：推理 ~24 GB，训练 4×80GB）；Duplex 变体权重是否发布：未找到**。https://huggingface.co/FunAudioLLM/Fun-Audio-Chat-8B ；https://arxiv.org/html/2512.20156v1
2. 输入：Whisper-v3 连续特征（通用编码器），接 25 Hz 语音 token 分组为 5 Hz 供共享 LLM。副语言证据：论文称在自建 voice empathy 测试集上，“基于副语言线索的共情”优于 GPT-Audio；MMAU 77.9/76.6、MMAU-Pro 59.9（30B-A3B）、VStyle 指令遵循（情绪/风格）。局限节承认共情表现“不稳定”。
3. 双工（Duplex 变体）：并行语音-文本输入流，利用助手说话时的空闲时槽接收用户语音；数据按 OmniFlatten 的方法把半双工对话加模拟双工行为；决策粒度：论文未明确给出毫秒值（5 Hz 骨干即 200 ms 量级【推断】）。
4. 输出：共享 LLM 隐状态并行进 Text Head 与 Speech Refined Head（SRH，25 Hz 生成语音 token）；即 “双分辨率 + 隐状态驱动语音头”。
5. 训练：只做后训练、无大规模音频-文本预训练：预对齐 → Core-Cocktail（先高 lr 全参微调 1e-4→1e-5，再与原 LLM 权重插值合并，再低 lr）→ Multi-task DPO → 双工训练；数据“数百万小时”；GPU 数未找到。5 Hz 骨干比 12.5/25 Hz 节省约 50% 训练 GPU 小时（原文）。
6. 自报：Duplex turn-taking SR 100%（30B）/99.94%（8B），对比 Moshi 99.77%、Freeze-Omni 93.87%；S2M-T 54.89 / S2M-S 49.28（30B）；8B：OpenAudioBench 76.61、VoiceBench 83.21。
7. 开放：8B 权重 + 训练/推理代码；30B 权重未找到。
8. 局限（原文）：多轮上下文遗忘；语音指令遵循的情绪/风格表达不稳；共情不稳。

### 14. Freeze-Omni（VITA-MLLM，arXiv 2411.00774，2024-11）
1. 冻结 Qwen2-7B-Instruct（LLM 全程不训）；权重与推理/服务代码已放（README 2024-11-26）；许可：未核实。https://github.com/VITA-MLLM/Freeze-Omni ；https://arxiv.org/html/2411.00774
2. 输入：自训流式编码器（4× 卷积下采样 + 24 层 Transformer，350M，12.5 Hz 输出），分块（chunk）送入；论文承认目前没有情绪理解，计划“升级为通用音频编码器以做情绪理解与音频描述”。
3. 双工：外部 Silero VAD 触发 + LLM 末帧隐状态上的 chunk 级状态分类头（继续/打断/结束）；非逐帧并行。
4. 输出：NAR+AR 语音解码器吃 LLM 文本 token 与隐状态，TiCodec 单码本 40 Hz；固定音色。
5. 训练：三阶段输入对齐（ASR → 冻 LLM 训 adapter → 多轮 QA）+ 三阶段输出 + 状态预测；数据规模与 GPU：本次未逐项核实。核心点：“冻结 LLM → 保住文本能力”。
6. 评测：Llama Q / Web Q / TriviaQA 与骨干对比；延迟分解表。无 FDB（早于 FDB）。
8. 局限：见上（情绪）；外部 VAD。

### 15. SALMONN-omni（ByteDance + 清华，arXiv 2505.17060，2025-05；早期版 2411.18138）
1. 单体“无 codec”全双工 speech LLM；骨干 LLM 型号本次未核实；论文页 CC BY-SA 4.0；权重：未找到（README 称“将发布”，bytedance/SALMONN 仅 demo，搜索确认）。https://arxiv.org/html/2505.17060
2. 输入：自训 Mamba 流式编码器（32 层，25 Hz，由 Whisper-large-v3 多教师蒸馏，LibriHeavy+GigaSpeech，32×A100）。
3. 双工：80 ms 时间块；每块先吃环境流嵌入，再生成一个文本 token，“dynamic thinking”（隐式/显式）学状态切换；后加 RL。
4. 输出：LLM 文本 token + 流式语音合成器（每 4 个 LLM token 出 12 个语音 token），LLM 词表里无 codec。
5. 训练：ASR 480k 样本 + QA 730k + 多轮对话 80k（Llama-3-8B-Instruct 生成 + CosyVoice2 合成）；32×A100（编码器与阶段 1/2 的 steps 为 50k/30k）。
6. 自报：相对现有开源全双工平均相对提升 ≥30%（35.9%，predicted turn-taking 设置）。
8. 局限：论文未单设；训练数据仍以合成为主。

### 16. OmniFlatten（阿里，arXiv 2410.17799，2024-10）
1. Qwen2-0.5B 起步；权重/代码：未找到可核实的发布（ResearchGate 页措辞矛盾，GitHub org 仅项目页）。https://arxiv.org/html/2410.17799
2/3. 离散语音 token + **chunk 展平**：用户 5 个语音 token 与助手 5 个语音 token（+文本）按块交替展平；三阶段：模态对齐（ASR/TTS）→ 半双工对话 → 全双工（四流→三流→两流，逐步去掉用户文本、助手文本）。
5. 训练数据：2,000 小时合成多通道对话；GPU：未找到。 8. 局限：0.5B 与小数据，聊天能力弱，打断场景响应速度需优化（原文）。

### 17. SyncLLM（Meta/UW，arXiv 2409.15594，2024-09）
1. Llama3-8B；论文页 CC BY-NC-SA 4.0；权重/代码：未找到。https://arxiv.org/html/2409.15594
2/3. HuBERT 去重 token（带 [S0]/[S1] 时间同步 token），以 160/200/240 ms chunk 交错用户与助手语音单元；LLM 需预测用户下一 chunk（对延迟容忍）。
5. 三阶段：合成语音对话 **212k 小时**（文本对话 TTS 合成）→ 双工（无重叠假设）→ **Fisher 2k 小时真实**；Stage 1 用 **128×A100**，batch 1M token。
6. 自报：Meaningfulness MOS 较此前 SOTA 全双工模型 +2.2。
说明：SyncLLM 无独立文本流，非文本信息靠 HuBERT 单元（语义为主）——不适合作“听副语言”参考。

### 18. FlexiSLM（Li et al.，arXiv 2606.31247）——**不是全双工**
动态/可控帧率 SLM（12.5→4.0 Hz），thinker-talker，非流式；24×A100-80G；论文把全双工列为未来工作，并警告动态压缩在流式双工下可能困难；计划开源 github.com/AmphionTeam/FlexiSLM（二手搜索摘要 + 原文标题，未逐段核实）。https://arxiv.org/html/2606.31247v3 【请核对种子清单里该条是否按“全双工”记录】

### 19. 其他 2026 新增（只读摘要/README，未深挖）
- Raon-SpeechChat-9B（KRAFTON，arXiv 2605.23912）：Qwen3-VL-8B 骨干 + 因果化的 Voxtral-Mini-4B-Realtime 编码器（原用 AuT 12.5 Hz，被替换）+ Mimi 码（保留前 16 本）+ 小 talker/code predictor + ECAPA 说话人克隆；先有 Raon-Speech（1.38M 小时英韩语音文本、知识蒸馏+偏好优化），再 **119K 小时双工数据（13.21K 真实 + 106.33K 合成）** 三阶段（因果适配 → 双工预训练 → 声音/角色微调）；独立 backchannel token；CC-BY-NC-4.0；开放权重 + 训练推理管线。GPU 未找到。https://arxiv.org/html/2605.23912 ；https://huggingface.co/KRAFTON/Raon-SpeechChat-9B
- MoshiRAG（Kyutai，arXiv 2604.12928）：Moshi 家族加异步检索，称事实性接近最好非双工 SLM；CC-BY 4.0 权重。（二手清单 + 摘要）https://arxiv.org/html/2604.12928
- JoyAI-Talker（京东，arXiv 2608.01119）：Duplex-Thinker-Talker，Joy-Duplex 门控；**第三方清单标为未发布权重/代码**，仅论文。https://arxiv.org/abs/2608.01119
- Seeduplex（字节）、GPT-Live、MAI Realtime 1、Gemini 4 Live、Nuplex：闭源 API（第三方清单），不纳入。https://github.com/Ruiqi-Yan/Awesome-Full-Duplex-SDM
- Duo（inclusionAI，arXiv 2611.15131）：视听“世界模型”（Intent + 音视频扩散 Realization，8 卡推理），不是语音对话模型，排除。
- 清单里还列了但本次未读：Awaken、Lychee-FD（HITsz）、RightNow duplex-v0、caramel-1、F-Actor、Human-1（印地语）、Kyutai “Multi-Faceted Interactivity Alignment”、DuplexCascade、Voice-Light 等（Awesome 清单标 Code+weights，**全部未核实**）。


---
## 第三部分：归纳

### 3.1 总对比表
（“证据”列 = 是否见到听非文本信息的评测；均为各系统自报，见上面各节来源。算力“—”= 未披露/未找到。AmphionLive 一行为任务背景给的信息。）

| 系统 | 发布/许可 | 参数 / 初始化 | 输入 | 双工粒度 | 语音输出 | 数据 / 算力 | 听非文本证据 | 开放 |
|---|---|---|---|---|---|---|---|---|
| AmphionLive-1.0（我们） | 2026-12 | 1.7B/4B/9B；Qwen3 / MiMo；LoRA r64 | 冻结 Nemotron streaming FastConformer 0.6B（ASR）→MLP | 80 ms 并行 + yield 头 | 外挂 Dots TTS 2.2B（只吃文本） | 46.5k h 合成；8×A100 | 无 | 权重+代码 |
| Moshi | 2024-09，CC-BY 4.0 | 7B Helium + Depth TF | Mimi 12.5 Hz 离散 | 80 ms 并行多流 | LLM 出 Mimi 8 码本（RQ） | 7M h 预训练 + Fisher 2k h + 20k h 合成；H100 卡数— | 仅陈述 | 权重+推理 |
| PersonaPlex-7B | 2026-01，MIT 码/NVIDIA OML 权重 | Moshi 微调 | Mimi | 80 ms | Mimi，零样本克隆 | 1.84k+0.41k h 合成 +1.2k h Fisher；**8×A100 约 6 h** | 无 | 权重+推理 |
| NemotronLabs VoiceChat-11B | 2026-08，OpenMDW-1.1 | Nemotron-Nano-9B-v2 + 0.6B 编码器 | 流式 FastConformer，80 ms，无右看 | 80 ms 帧锁定 | **只吃文本的独立 TTS**（977M，12.5 Hz×31 RVQ，3 s 克隆） | ~550k h；64 GPU，型号/时长— | 无 | 权重+推理+NeMo |
| D2（Qwen3-Omni/LLaMA-Omni2） | 2026-10 | 30B-A3B / 7B，LoRA | 蒸馏成流式的 AuT/Whisper | 80–1040 ms chunk | 原 Talker（隐状态驱动） | ~0.4k h 蒸馏 + ~0.7k h SFT；2–4 卡约 13 h | 无专项 | 论文；码/权重第三方称有（未核实） |
| DuplexSLA | 2026-05 | 7B，Step-Audio 2 mini | 连续 80 ms 特征×2 | 160 ms chunk，三通道 | LLM 出离散 token（TA4） | 500k h + 50k h；— | 无 | “待发布”（未核实） |
| CharDuplex | 2026-09 | GLM-4-Voice | WhisperVQ 12.5 Hz | 80 ms | 冻结 LLM 后另训文本→codec（CosyVoice2 解码） | 620k h 通用 + 756 h 角色 + RL；— | 无 | 未找到 |
| MiniCPM-o 4.5 | 2026-04，Apache-2.0 | 9B，Qwen3-8B | Whisper-Medium 流式（10 tok/s）+SigLIP | **1 s chunk** | 文本 + 隐状态→0.3B 解码器出 S3，克隆 | 百万小时级；— | MELD、Expresso/ESD（自报） | 权重+代码 |
| Gander | 2026-09，Apache-2.0 码 | 9B，MiniCPM-o 4.5 | 同上 | 1 s 单元 | Thinker 隐状态→Talker→S3 | 2.7M 样本；— | 无专项 | 权重+训练脚本 |
| Realtime-Venus-Audio | 2026-09，Apache-2.0 | 9B，MiniCPM-o 4.5 | 同上 | 1 s 单元 | 同上 | —；— | MMAU/MMAU-Pro 最高（自报） | 权重 |
| Sophon-Realtime v2 | 2026-12，Apache-2.0 | 27B + 2B TTS | 冻结 Qwen3-ASR 编码器 + MLP，直入 LLM | 事件触发（~0.2 s） | LLM 写声音标签文本 → 外挂 TTS，克隆 | —；— | **paralinguistic 51.5 SOTA（自报）** | 权重+网关+评测脚本 |
| Haru-4B / 122B-A10B | 2026-11/12，Apache-2.0 | Qwen3.5-4B / 122B-A10B | 64 维连续潜变量 7.5 Hz | 133 ms 三流相加 | MLP 头 MeanFlow 单步出连续潜变量，克隆 | 40M h 真实 + 13M h 分离双流；**256×B200×8 天** | 无 | 权重+推理，训练码待发 |
| BayLing-Duplex | 2026-06 | GLM-4-Voice 9B | 12.5 Hz 离散（块式 tokenizer） | 0.8 s 块交错 | LLM 直出语音 token | 400k 合成；— | 无 | 权重+码 |
| Fun-Audio-Chat(-Duplex) | 2025-12，Apache-2.0（8B） | 8B / 30B-A3B | Whisper-v3 + 5 Hz 分组 | 5 Hz 并行输入流 | 隐状态→SRH 25 Hz token | 数百万小时；— | 共情/MMAU（自报，承认不稳） | 8B 非双工权重+码；Duplex 权重未找到 |
| Raon-SpeechChat-9B | 2026-05，CC-BY-NC | Qwen3-VL-8B + Voxtral Realtime 编码器 | 因果编码器 12.5 Hz | 12.5 Hz | Mimi 16 码本 + code predictor，克隆 | 119k h 双工（13.2k 真实）；— | 无专项 | 权重+管线 |
| Freeze-Omni | 2024-11 | 冻结 Qwen2-7B | 自训 350M，12.5 Hz | chunk + 外部 VAD | NAR+AR 解码器 + TiCodec | 小规模；— | 无（计划） | 权重 |
| SALMONN-omni | 2025-05 | — | Mamba 流式编码器 25 Hz | 80 ms 块 | 文本→流式合成器 | ~1.3M 样本；32×A100 | 无 | 权重：未找到 |
| OmniFlatten | 2024-10 | Qwen2-0.5B | 离散 token | chunk 展平 | 离散 token | 2k h 合成；— | 无 | 未核实 |
| SyncLLM | 2024-09 | Llama3-8B | HuBERT 去重 | 160–240 ms | HuBERT→合成 | 212k h 合成 + 2k h Fisher；128×A100 | 无 | 未核实 |

### 3.2 架构流派（5 类）

**流派 1：Moshi 式端到端并行多流（LLM 直接出音频 token / 连续潜变量）——Moshi、PersonaPlex、Haru**
- 对三缺陷：(1) 听事件——音频 codec/潜变量直入，原则上信息不丢，但论文都没有评测过情绪/事件感知，只有 Moshi “陈述”；(2) LLM——被 Helium 7B / 4B 绑定，且“边出音频边保持文本能力”是难点，Haru 自己承认 4B 限制回答质量，正在做 122B；(3) 人味——最强：音色、韵律、backchannel 直接由模型生成，PersonaPlex 加了克隆与 Fisher 微调，Haru 用 4000 万小时真实语音学自然交互。
- 优点：延迟最低、交互最自然；缺点：需要海量音频预训练才能不丢知识（Moshi 7M h、Haru 40M h/256 B200）；换底座等于重来；工具/知识能力弱（VoiceChat 对比、Sophon 对比里 PersonaPlex/Moshi 的 FDB 低）。PersonaPlex 说明在 Moshi 上做“角色 + 克隆”微调很便宜（8×A100 约 6 h），但上限被 Moshi 锁死。

**流派 2：文本主干 + 外挂 TTS（我们的路线）——AmphionLive、VoiceChat-11B、Sophon-Realtime(Tag/Flash/E2E)、CharDuplex、Freeze-Omni**
- 对三缺陷：(1) 听事件——取决于编码器。VoiceChat/我们是纯 ASR 流式编码器，二者都没证据；**Sophon/DuplexJev 用同类 ASR 编码器（Qwen3-ASR-0.6B 冻结）+ MLP + LLM(LoRA)，通过带标签的副语言监督（情绪、重音、笑/呼吸/叹等）声称做到 paralinguistic SOTA**，这说明 ASR 编码器的表征里有可用信息，缺口主要是监督数据而非必须换编码器【推断，需用我们的 Nemotron 编码器做一次探针实验验证；并且他们的数字均自报且部分测试集与训练语料同源】；(2) LLM——最容易放大：VoiceChat 用 9B Mamba-Transformer、Sophon 用 27–32B，LLM 能力随文本主干线性换代；(3) 人味——取决于 TTS：VoiceChat 的 TTS 只吃文本（无上下文韵律，与我们同病），Sophon 的做法是让 LLM 在文本里写 [laughter]/[sigh] 标签、TTS 去“表演”（NVV-SuperBench 0.86/0.80），或用 hidden-state 小 talker（E2E ~350M）。
- 优点：训练最便宜（VoiceChat 主干完全不算音频 loss）、LLM 可随时换、工具调用易做（VoiceChat、Sophon）；缺点：副语言信息要么通过文本标签（标签词表有限）、要么需额外通道；TTS 与主干解耦则韵律不随对话上下文变（VoiceChat 论文 §2.3 的克隆长上下文漂移）。

**流派 3：半双工 omni 骨干 + 时间片 + 隐状态驱动的 talker——MiniCPM-o 4.5、Gander、Realtime-Venus、D2（Qwen3-Omni）、Fun-Audio-Chat-Duplex、Raon-SpeechChat**
- 对三缺陷：(1) 听事件——通用编码器（Whisper-Medium/Whisper-v3/AuT）+ 大规模音频理解后训练，有 MELD、MMAU、MMAU-Pro 等证据（MiniCPM-o 4.5、Venus-Audio、Fun-Audio-Chat），**是目前听非文本信息证据最厚的一类**；(2) LLM——8–30B 的 omni 骨干，D2 把 Qwen3-Omni 的 VoiceBench 做到 70.1，说明“保留半双工大脑”能让全双工不降智；(3) 人味——隐状态进 talker，韵律由 LLM 上下文决定（MiniCPM-o：Expresso/ESD 情绪风格控制评测、克隆；Fun-Audio-Chat 称共情仍不稳）。
- 优点：智力与感知最强、转换成本低（D2 仅数百小时数据、2–4 卡半天）；缺点：大多按 1 s（MiniCPM 家族）或 0.8 s 以上切片，交互粒度粗（Venus-Audio 打断响应仅 75%，MiniCPM-o 消融显示片越短越差）；D2 做到 80 ms 但依赖蒸馏后的流式编码器，且 talker 延迟占大头；骨干多为固定的大模型，换底座要重走对齐。

**流派 4：块/交错 token 的单 LLM 双工——SyncLLM、OmniFlatten、BayLing-Duplex、DuplexSLA、SALMONN-omni**
- 对三缺陷：(1) 听事件——离散语义 token（HuBERT/WhisperVQ）对非语义信息损失大，未见证据；(2) LLM——保留文本 LLM，但因每秒输出大量语音 token 使上下文变长，容易降智（MiniCPM-o 论文对此有明确论述）；(3) 人味——LLM 直接出语音 token，上限受 token 化限制。
- 优点：结构最简单，BayLing-Duplex 说明“只加 4 个状态 token + SFT + DPO”即可（40 万段合成）；DuplexSLA 的“动作通道”提供了工具调用的新思路；缺点：粒度 0.16–0.8 s，数据多为合成，真实场景未验。

**流派 5：快慢分工 / 异步委派层（可叠加在 1–4 之上）——Gander（Cerebellum–Brain）、Realtime-Venus（Harness）、Duopra、Sophon v2（EP + anchor）、MoshiRAG、DuplexJev（只做“耳朵/判断”）**
- 对三缺陷：(1) 听事件——DuplexJev 把“听情绪/重音/回声说话人”做成独立的快判断模型，不进主生成路径；(2) LLM——**这是绕开“前台模型小”的主流办法**：前台小模型保持 80 ms–1 s 节奏，后台大模型/工具思考（Sophon v2 的 BBA 97.1、Duopra Pass@1 4.7%→44.7%、MoshiRAG 事实性）；(3) 人味——与前台 talker 的设计无关，仍由前台决定。
- 优点：对“LLM 不够聪明”直接对症，且前台小模型可以不动；缺点：系统复杂；Gander 自己承认前后台目前只靠 ASR 文本通信；Sophon 的“边说边想”要靠 commit 策略防止说错后收回（收回率 11.6%→2.2%），且指令遵循下降（IFEval −16.8）。

### 3.3 训练成本：单节点 8×A800-80GB、几周内能否复现
基准【推断】：8 卡 × 约 3 周 ≈ 4,000 A800 小时，与 AmphionLive（8×A100、4.65 万小时合成数据）同量级。

| 判断 | 系统 | 依据 |
|---|---|---|
| **可复现（远在预算内）** | PersonaPlex（Moshi 微调，8×A100 6 h）；D2（蒸馏 ~2 h + SFT ~13 h，2–4 卡）；BayLing-Duplex（40 万合成样本 SFT 1 epoch + DPO 200 步，GPU 未披露但规模小）；OmniFlatten（0.5B、2k h）；Freeze-Omni（冻结 LLM，小规模）；Duopra/Gander 式的 RL 或 SFT 微调（以已发布权重为起点，算力未披露） | 数据在 ≤数千小时量级，且多数以已发布权重为起点 |
| **可复现但需大幅取舍（接近上限）** | Fun-Audio-Chat 的“双工阶段”（8B，README 训练 4×80GB，但全流程是数百万小时数据）；Raon-SpeechChat 的双工三阶段（119k h，须以其已发布 Raon-Speech 为起点；GPU 未披露）；DuplexJev 式“副语言监督 + connector + LoRA”（报告未披露总数据量，但结构是冻结编码器 + 冻结 LLM，仅训 connector 与 LoRA，**是我们最可能直接借用的配方**）；SALMONN-omni（32×A100 的编码器预训练要缩小） | 要么起点必须是别人已训好的权重，要么需缩小数据 |
| **明显超出** | Haru（256×B200×8 天 ≈ 4.9 万 B200 小时，比 4,000 A800 小时大一个数量级以上；4000 万小时数据）；Moshi 全流程（7M 小时 + H100 集群）；VoiceChat 全流程（~550k 小时、64 GPU，时长未披露）；DuplexSLA（550k 小时）；CharDuplex 通用阶段（620k 小时 + 用 Qwen3-235B 做 RL 用户模拟）；SyncLLM（212k 小时合成，128×A100）；MiniCPM-o 4.5 / Venus 的预训练（百万小时、视觉联合） | 数据与算力均 ≥10× |

补充：VoiceChat 与我们架构最像（同款 Nemotron streaming 编码器 + 大 LLM），其 CPT 只用“文本语料 → TTS 合成 → 双通道”的伪对话（loss 只算 agent 文本），数据量 530k h 的主要部分是文本语料合成；这条路线的数据工厂我们已有（EmiliaDuplex），差别在规模与 LLM 大小【推断】。

### 3.4 对下一代的启示（推断，非事实）
1. 缺陷(1) 听不到事件：Sophon/DuplexJev 与 MiniCPM-o 家族给出两种路径——(a) 保留 ASR 编码器，但加副语言监督（情绪/重音/非语言声音标签）训练 connector+LoRA；(b) 换通用编码器（Whisper 系）并接受 1 s 级粒度或自行蒸馏流式化（D2 的做法，数百小时即可）。优先做一次“探针实验”：在 Nemotron 编码器输出上训线性/小 MLP 探针看情绪、笑声、声音事件，再决定是否换。
2. 缺陷(2) LLM：最低风险是换更大的文本/omni LLM（VoiceChat 9B、Sophon 27–32B 同路线）；或叠加流派 5 的“后台大脑 + 前台小模型”，对小前台不动。
3. 缺陷(3) 人味：只吃文本的 TTS 是 VoiceChat 与我们共有的瓶颈。可选：(a) 让 LLM 写声音/风格标签（Sophon，成本最低）；(b) 让 TTS 吃 LLM 隐状态（MiniCPM-o 系的 talker，Gander 的 detached Talker 可单独训练、Thinker 冻结——对我们“换底座再对齐”最友好）；(c) 端到端音频头（Moshi/Haru，成本最高）。

---
## 附：来源清单（共 ~45 条，均已抓取原文或搜索摘要）
arXiv：2410.00037（Moshi）、2602.06053（PersonaPlex）、2609.21967（VoiceChat）、2610.17124（D2）、2605.20755（DuplexSLA）、2609.34461（CharDuplex）、2604.27393（MiniCPM-o 4.5）、2609.08977（Gander）、2609.13814（Realtime-Venus）、2612.12517（Sophon v2）、2606.14528（BayLing-Duplex）、2512.20156（Fun-Audio-Chat）、2411.00774（Freeze-Omni）、2505.17060（SALMONN-omni）、2410.17799（OmniFlatten）、2409.15594（SyncLLM）、2606.31247（FlexiSLM）、2605.23912（Raon）、2611.25773（Duopra）、2611.15131（Duo）、2604.12928（MoshiRAG）、2606.19453（综述，仅用于导航）。
GitHub/HF：NVIDIA/personaplex、nvidia/NVIDIA-NemotronLabs-VoiceChat-11B、OpenBMB/MiniCPM-o、Omni-Interaction-Gander、inclusionAI/Realtime-Venus（HF）、adventists-ai/sophon-realtime、adventists-ai/duplexjev、higurashi-ai/Haru-4B（HF）与 Haru（GitHub）、higurashi 技术博客、BayLing-Models/BayLing-Duplex（HF）、FunAudioLLM/Fun-Audio-Chat-8B（HF）、KRAFTON/Raon-SpeechChat-9B（HF）、VITA-MLLM/Freeze-Omni、Ruiqi-Yan/Awesome-Full-Duplex-SDM（第三方清单，仅用于发现与发布状态，均标未核实）。
