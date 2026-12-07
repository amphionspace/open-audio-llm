# 非语音幻觉、新语种语种先验、TS 过度拒识与旧语种保持：文献调研

日期：2026-12-05。范围：ASR 在非语音上的幻觉、新增语种后的语种先验偏移、LLM 解码器 TS-ASR 的拒识/误报、加语种时的遗忘与合并。
只引一手来源（arXiv / ISCA / 官方报告）。数字来自对原文的抓取抽取；标"仅摘要"的条目未读到正文表格，使用前请复核。

## 结论（先看这里）

1. 没有找到一篇直接覆盖"Qwen3-ASR 类模型加新语种后，在非语音上偏向新语种"的工作。下面的方案是由相邻证据推出来的，需要先用我们自己已有的数据和输出核对。
2. 非语音幻觉：最有数字支撑的训练侧做法是"非语音音频 + 空标签"（Calm-Whisper：UrbanSound8K 幻觉率 99.97% → 15.51%，LibriSpeech WER +0.06~0.07）。但有两条反证要注意：(a) 在 Whisper 上整 decoder 用空标签微调会把 LibriSpeech WER 推到 100%，所以必须同时回放语音；(b) 2026 年一篇工作指出，只加非语音负样本会"学会闭嘴但不会分辨"，误删真实语音。
3. 解码侧：Whisper 官方做法是 no-speech 概率与平均 logprob 联合门控（nospeech 概率 0.6 + logprob 阈值，单用 nospeech 概率不够）。我们已有的"前 16 token 平均 logprob"中间件是同类思路。最直接的补充是把 `language None` 在语种标签位置的概率当作 no-speech 分数。
4. TS 过度拒识：近期 TS-ASR LLM 工作（Xiaomi-CocktailASR-1、WakeCue-ASR）都靠"训练时混入目标缺席负样本 + 端到端学拒识"，没有部署阈值；都没有专门讨论"微调 LLM 后拒识变差"。WakeCue 加了说话人辅助分类损失，误拒从 45.8% 降到 9.46%（与课程训练混在一起，不能单独归因）。
5. 我们的 TS 现象是"同一次训练后，一个集合误拒升、另一个集合误报也升"。这更像判别能力下降，不是单纯阈值偏移；这是我的推断，不是文献结论。若成立，运行时调阈值救不回来，应回到阶段 2 的数据配比与 KL 覆盖上查。
6. 旧语种保持：有数字的是 Whisper 加新语种的遗忘研究（西语 2.8 → 4.1，EWC 后 2.8~3.0）和序列编辑/合并（CTC Conformer，AWER 11.2 → 10.2 / 9.5）。Interspeech 2025 的口语模型工作称 experience replay 比合并和缩小 LoRA 系数更有效（仅摘要，未拿到数字）。我们的西语 5.26 → 5.36 只是相对 +1.9%，量级很小。

## 1. 非语音幻觉

### 1.1 成因与规模

**Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio**（Barański 等，ICASSP 2025，arXiv 2025-01-20）
https://arxiv.org/abs/2501.11378
- 做了什么：Whisper large-v3（英文、greedy、温度 0）在 301,317 条非语音（AudioSet、MUSAN、UrbanSound8K、FSD50K、合成噪声/静音）上的幻觉统计；构造 Bag of Hallucinations (BoH) 做后处理；对比 VAD。
- 关键数字：40.3% 的非语音输入产生含字母/数字的转写；1 s 片段 52.1%，10 s 11.6%，30 s 62.3%（同一文件裁成不同长度，幻觉也不同，说明不是声音本身决定文本）。幻觉集中：重复出现的 1,270 种输出占 67.08%，前 10 种占一半以上。
- 带语音+非语音混合的 WER（Table VII，NO / OL 两种设置）：不处理 104.8 / 112.0；delooping+BoH 17.1 / 21.1；Silero VAD 8.0 / 10.8；Silero VAD+delooping+BoH 6.5 / 9.4；WebRTC VAD 68.3 / 75.4；beam 1 无收益；DCCRN 降噪无帮助。
- 对我们：Silero 类 VAD 前端是此处最有效的手段，但它是输入侧运行时改动，会影响 TS 重叠与注册音拼接，需单独评估。BoH 对我们价值低：我们的 176 段有 167 种不同文本，没有 Whisper 那种高度集中的少数短语；BoH 也只在 WER 上"防灾难"，不是大幅提升。论文未评测 no_speech 阈值。
- 代价/局限：只测 Whisper large-v3 英文；语音增广只有 80 条、固定 9 dB。

**Beyond Transcription: Mechanistic Interpretability in ASR**（arXiv 2025-08-21，仅摘要）
https://arxiv.org/abs/2508.15882
- 用 logit lens、线性探针、activation patching 研究 ASR 内部；搜索摘要称语音/非语音在 decoder 残差流里线性可分，并给出 Qwen2-Audio 的探针（LibriSpeech 上 layer 22 为 70.2%，此数字来自搜索摘要，未在原文核对）。
- 对我们：说明"模型内部其实知道没有语音"，支持用内部信号做门控；具体做法未验证。

### 1.2 训练侧

**Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down**（Interspeech 2025，arXiv 2025-05-19）
https://arxiv.org/abs/2505.12969
- 做了什么：对 Whisper-large-v3 decoder 自注意力逐头屏蔽，发现 20 个头里 3 个（每层第 1、6、11 头）贡献 UrbanSound 上 75% 以上的幻觉；只训这 3 个头，其余冻结。
- 数据：约 105 小时纯非语音（AudioSet 11,753 条 10 s 并去掉 human speech；DEMAND；MUSAN 的 music/noise），标签为空串，不混语音。
- 关键数字（UrbanSound8K 幻觉率 / LibriSpeech clean WER / other WER）：原始 99.97% / 2.12 / 4.07；只屏蔽三头 24.10% / 3.57 / 5.98；整 decoder 微调 0.01% / 100 / 100；三头微调 3 epoch 69.79% / 2.16 / 4.08；三头微调 5 epoch（Calm-Whisper）15.51% / 2.19 / 4.13。
- 对我们：能用的是思想而不是头号：空标签训练要限制可训参数，并要有语音约束，否则整体崩。Qwen3 解码器的"问题头"是否存在、是否同样集中，没有证据。我们也只有 LLM 解码器，不是 Whisper 的 decoder 结构。
- 代价/局限：只有英文、只有 LibriSpeech、单一非语音测试集；幻觉率仍有 15.51%；无独立复现。

**How to Reduce Whisper Hallucination**（Zolkepli，arXiv 2026-09-26，v2 2026-10-19，单作者预印本）
https://arxiv.org/abs/2609.32560
- 做了什么：用 40,891 条跨 100 种语言的幻觉短语做 TTS 合成，作为"正样本"训练（让模型既不对静音乱写，又能把这些短语当真话转写）。基准 11,852 条。
- 关键数字：whisper-large-v3 在 42 条 room-tone 上 61.9% 出词；最佳 checkpoint 静音幻觉 61.9% → 2.4%，真实无人声音频出词 99.9% → 47.8%，短语召回 69.8% → 82.7%。33 对微调对照里 31 对出词下降。
- 关键论点：只加非语音音频是已有常规做法，它"教会抑制但不教会区分"，最佳抑制 checkpoint 召回最少，且删掉了 58% 的重复语音。用带幻觉的伪标签蒸馏学生会继承老师的幻觉。
- 对我们：支持两点。一是"空目标比例"要与语音回放配对，并单独监测被误删的真语音；二是我们自己的 teacher 若带幻觉，KL 到 teacher 会把问题传下去（要核对阶段 1 老师在这 176 段上的输出，见第 5 节）。
- 局限：单人预印本；基准多为作者自建。

**Qwen3-ASR Technical Report**（arXiv 2026-01-29）
https://arxiv.org/abs/2601.21337
- 官方格式：无语音时输出 `language None` + 空正文；SFT 阶段用了 non-speech data、streaming-enhancement、context biasing 数据。报告未给非语音数据比例，也未讨论幻觉。LID 平均准确率 1.7B 为 97.9%，Whisper-large-v3 为 94.1%。
- 对我们：官方也是靠 SFT 里加非语音数据来教 `None`，没有额外机制。比例没公开，没有可抄的数字。

没找到：Seed-ASR、FireRedASR、SALMONN、Qwen2-Audio 在非语音幻觉上的专门修法与数字。最近的相关工作是 LISTEN（arXiv 2505.14518，音频 QA 的缺席声音幻觉，用合成负样本，非转写任务）和 LCAR（arXiv 2608.30776，LLM-ASR 的无训练重排序，仅见摘要）。

### 1.3 解码侧 / 模型侧

**Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)**（Radford 等，arXiv 2022-12-06）
https://arxiv.org/abs/2212.04356 ，§4.5 与 Table 7
- 做法：long-form 解码用启发式：平均 logprob 阈值、gzip 压缩率 > 2.4（防循环）、温度回退（每次 +0.2 至 1.0）、no-speech 概率阈值 0.6 与 logprob 联合；论文原话是 `<|nospeech|>` 概率单用不够。
- 数字（7 个 long-form 数据集平均 WER）：greedy 11.0；+beam 10.6；+温度回退 10.6；+VAD 类门控 10.2；+前文条件 10.0。即这些启发式合计约 1 点 WER，而不是消灭幻觉。
- 对我们：我们已有的 logprob 中间件对应这里的 avg-logprob 门；缺的是 no-speech 概率这一路。在我们的格式里，对应量是语种标签位置上 `None` 的概率（本人对应关系的推断，需在输出上验证）。

**The Null Token Knows: Reducing Message-Free Hallucination in ASR and NMT**（arXiv 2026-08-16，投 AAAI-27，仅摘要）
https://arxiv.org/abs/2608.15940
- 论点：模型常有可用的弃权信号，但标准解码不使用；抬高 null token 分数能大幅抑制编造，但激进时会删掉真语音；建议同时报抑制率与误删率。页面无数字。
- 对我们：提供"对 `None` 位置加标量 logit 偏置"的理论依据，同时提醒必须报误删率。

**Whisper Hallucination Detection and Mitigation via Hidden Representation Steering and SAE**（arXiv 2026-06-05）
https://arxiv.org/abs/2606.07473
- encoder 激活转向 / SAE 隐变量转向；非语音测试集幻觉率：small 72.63% → 14.11%，large-v3 86.88% → 27.33%；语音 WER 仅称"小幅退化"，无具体数字。
- **Reducing Hallucinated Transcripts in Whisper via Hallucination Space Projection**（arXiv 2026-09-03）https://arxiv.org/abs/2609.04561：无训练，把 decoder 激活投影出幻觉子空间；平均幻觉率 31.31% → 2.44%（常开）/ 3.74%（仅在预测非语音时开）；门控版 LibriSpeech WER +0.33~4.39 绝对，误拒真语音 0.41%~9.97%。
- 对我们：都是推理时改动、都只在 Whisper 上验证，且 WER 代价不小。只作备选，不作首选。

## 2. 新增语种后的语种先验偏移

整体：没找到直接测"加新语种后在噪声/非语音上偏向新语种"的论文。下面是相邻证据。

**Are you speaking my languages? On spoken language adherence in multimodal LLMs**（Kim 等，arXiv 2026-06-15）
https://www.alphaxiv.org/abs/2606.17281
- 在 LLM-ASR（Gemini Flash Lite 变体）上量化"输出错语种/错文字"（LAVR）；用语种提示缓解。正确提示下英文 LAVR 0.8%；只给错误语种提示常比不给更糟；SFT 和 CoT 会造成一定遗忘、降低无提示时的表现。
- 对我们：说明强制/暗示语种把音频硬塞进指定文字系统；我们的 `language None` 判定就是"无语种"出口，要让非语音走到这个出口，而不是让模型在语种之间选。局限：专有模型，与我们场景不同。

**Beyond WER: Probing Whisper's Sub-token Decoder Across Diverse Language Resource Levels**（arXiv 2025-09，仅摘要）
https://arxiv.org/abs/2509.25516
- 高资源语种 decoder 置信度更高、熵更低，低资源语种更易幻觉。对我们的含义是反方向的提示：新加的语种若数据量小而训练充分，置信度未必低，所以"低置信度即拒绝"对新语种可能漏。无直接数字可用。

**Multilingual ASR with a single Transformer on low-resource languages**（arXiv 1806.05059，2018，较旧）：短语音上语种混淆最严重；解码时给语种符号可减少。**Improving multilingual ASR robustness to errors in language input**（Amazon Science，Houston 等）：训练时加少量语种标签噪声可提升对错误语种标签的鲁棒性（无我们可用的数字）。

没找到：语种平衡采样温度、logit adjustment/先验校正、非语音样本上对旧模型 KL 正则这三项在 ASR 上的实证。这三项下面只作为"由原理推出的候选"，不引用文献。

## 3. TS-ASR / 说话人条件 ASR 的拒识

**Xiaomi-CocktailASR-1 Technical Report**（arXiv 2026-09-10）
https://arxiv.org/abs/2609.11274
- 基座 Qwen3-8B；参考语音作声纹提示；目标缺席输出空文本。训练四阶段：普通 ASR → TS-ASR（含"少量"负样本，噪声混入概率 50%）→ CoT 混合 → 微调+RL。负样本集约 10,000 小时，用"不匹配的参考语音"构造，各阶段采样比例动态调整（无具体比例）。LLM 是否冻结/LoRA 原文未说。
- 数字：拒识率 RR（目标缺席时输出空）：LibriSpeech Neg 79.59、Aishell Neg 75.35、中文内部 68.54；Qwen3-ASR-1.7B 与 StepAudio2 均为 0（它们不具备此能力）。目标在场时误拒 FRR：LibriSpeech 0.36、AliMeeting-near 0.38、AMI-IHM 0.01、WenetSpeech 0、CommonVoice-zh 0.73。非空样本 WER：LibriSpeech 1.73（Qwen3 1.87）。Gemini-2.5-pro 的 FRR 在 LibriSpeech 为 21.31，被作者引为过度拒识的例子。
- 对我们：给出量级参照：训练里"少量到约 10,000 小时负样本"可得 RR 70~80%，同时 FRR 近 0。无遗忘/回放/KL 讨论。无需部署阈值（端到端）。

**WakeCue-ASR: A Speech-LLM Framework for Enrollment-Free Wake-Word-Guided Target-Speaker Recognition**（arXiv 2611.19844，v2 2026-12-01）
https://arxiv.org/abs/2611.19844
- Qwen2.5-0.5B 解码器冻结，仅训 LoRA（rank 64，α 128）；输出含 `<reject/>`；四阶段课程（阶段 1 只学"缺唤醒词"拒识，阶段 2 才加说话人切换负样本）；阶段 4 加说话人辅助分类头（对 encoder 各层加权池化 + 线性分类，L = L_CE + λ·L_spk，缺唤醒词的样本跳过该损失，推理时丢弃）。
- 数字（midea-test，pos-CER / FR 误拒 / RR 拒识）：阶段 1 43.47 / 45.82 / 98.10；阶段 4 16.15 / 9.46 / 91.56；最佳级联基线（阈值在测试集上调）46.26 / 27.05 / 89.66。
- 对我们：同类现象（拒得多、拒得准但误拒高）和同类缓解（辅助说话人损失 + 分阶段加负样本）。注意效果是课程+辅助损失的合并结果，不能单独归因；任务是唤醒词而非注册音，且没有遗忘评估。

**Extending Whisper with prompt tuning to target-speaker ASR**（arXiv 2312.08079，仅见标题）与 **Thinking in Cocktail Party**（arXiv 2509.15612，CoT+RL 做 TS-ASR）：本次未读到拒识相关数字，不引用结论。

没找到：专门报告"微调 LLM 解码器使 TS 目标缺席/在场判定变差"的论文，也没有对说话人判定做温度/等渗校准的 TS-ASR 工作。

### 遗忘缓解的通用证据（用于问题 3 与 4）

**Analyzing Mitigation Strategies for Catastrophic Forgetting in End-to-End Training of Spoken Language Models**（Hsiao 等，Interspeech 2025）
https://www.isca-archive.org/interspeech_2025/hsiao25_interspeech.html
- 比较模型合并、折扣 LoRA 缩放系数、experience replay，结论：experience replay 最有效，三者组合再有提升。只拿到摘要：无回放比例、无数字。

## 4. 新增语种时保持旧语种

**Learn and Don't Forget: Adding a New Language to ASR Foundation Models**（Qian 等，Cambridge，arXiv 2407.06800v3，2024-09-24）
https://arxiv.org/abs/2407.06800
- Whisper large-v3，新增爱尔兰语（约 12 小时）。WER：Irish 110.4 → 全量微调 43.7；西语 2.8 → 4.1；英语 4.1 → 6.1；威尔士语 27.5 → 96.8（与爱尔兰语最近，遗忘最重）；Artie 5.6 → 13.0。EWC（英语 Fisher）：Irish 46.7，en 4.6，es 2.8，Artie 9.0；EWC（威尔士 Fisher）：cy 66.1。EWC 以新语种 WER 约 +3 换旧语种保持。LoRA、软提示等参数高效法也被测。回放与 A-GEM 没有测。
- 对我们：西语从 2.8 到 4.1 属全量微调的典型退化，我们的 +0.10（5.26 → 5.36）小得多，已经说明现有 KL 回放有效，剩下的是边际问题。也提示"与新语种最近的旧语种最受伤"：阿语对西语不算近，但对其他有阿语借词的语种需关注。

**Sequential Editing for Lifelong Training of Speech Recognition Models**（Interspeech 2024，arXiv 2406.17935）
https://arxiv.org/abs/2406.17935
- 每步微调后取任务向量并以系数 λ 并回模型（Task Arithmetic 或 TIES）。12 层 CTC Conformer，CommonVoice 英语口音序列（US → ENG → AUS → IND → SCO → IRE）。六步后 AWER：顺序微调 11.2；Task Arithmetic（λ=0.4）10.2；TIES（λ=0.6，k=0.5）9.5；多任务 oracle 9.4。λ 在第 1 步开发集上定，第 2 步消融里 0.2 对 TA 更好。无回放/正则的 WER 对照。
- 对我们：证据是"口音"不是"语种"，模型是 CTC 不是 LLM，规模也不同；但量化显示合并系数不是越大越好，需要在多目标上扫。

**LoRS-Merging: Low-Rank and Sparse Model Merging for Multi-Lingual ASR and ST**（arXiv 2502.17380，仅摘要）：10 种语言上比多语多任务基线相对降低约 10% WER（摘要级数字）。
**Speech-FT**（arXiv 2502.12672）：预训练与微调模型权重插值；HuBERT ASR WER 6.38 → 5.75（表示模型，非 LLM-ASR，仅作"插值有效"的旁证）。WiSE-FT 原文（Wortsman 等，arXiv 2109.01903）在视觉上给出插值 λ 的稳健性，**没有找到 WiSE-FT 直接用于 ASR WER 的数字**。
**Task Arithmetic with Support Languages for Low-Resource ASR**（arXiv 2601.07038）与 **European Portuguese 多域合并**（arXiv 2603.05354）：均为摘要级，称合并优于全量微调，无可核数字。

没找到：LLM-ASR 加新语种时的回放比例实测；MiLorE-SSL 等（arXiv 2601.20300）是 SSL 编码器，不是 LLM 解码器。

## 5. 对我们可行的方案

先说两条约束的落实：下面每个方案先给"用已有证据能判断什么"，不靠堆实验；凡属部署运行时改动的单独标"运行时"。

### 零成本的静态核查（所有方案之前，不需要新训练）

- C1 阶段 2 的训练数据配比里，有没有 target = `language None` 的非语音样本？其中英文播客/音乐/笑声类占多少？KL 回放集（中英/TS）有没有非语音样本？（我的假设：若非语音样本没被任何一项损失约束，阿语 CE 会让该区域偏向阿语；这是假设，核查它是不用实验的。）
- C2 阶段 1 的老师在这 176 段上输出什么？若老师输出 `None`，则非语音只要进入 KL 集合就有明确监督；若老师也有幻觉，KL 会传递幻觉（参见 Zolkepli）。
- C3 阶段 2 里 TS 的目标缺席/目标在场比例与阶段 1 相比是否变了；KL 回放的 TS 样本中缺席样本是否被覆盖；这部分的实际生效损失权重。
- C4 已有输出上的离线分析（不启动训练）：对 176 段与对照段，用已保存日志看 `language None` 在语种位置的概率、首 token 概率分布；对 TS 两个测试集，看 P(空) 在"在场/缺席"两类上的分布与 AUC，对比阶段 1。若 AUC 下降，说明是判别能力变差而非阈值偏移。

### 问题 1：非语音幻觉

| 方案 | 预期收益 | 成本 | 风险 | 要验证什么 |
|---|---|---|---|---|
| 1A 训练侧：阶段 2 加多语种非语音负样本（target=`language None`），并对这些样本同样做 KL 到阶段 1 老师（前提：C2 显示老师不幻觉）；与语音回放配比，监控真语音被误删 | 高。Calm-Whisper 在英文上 99.97% → 15.51%；官方 Qwen3-ASR 也靠 SFT 非语音数据 | 一轮训练；需要非语音素材（含英文播客类、笑声、音乐） | Calm-Whisper 整 decoder 空标签训练会崩，Zolkepli 指出只加负样本会误删真语音 | 176 段幻觉率；空目标比例变化下的中英阿语 WER 与"语音被判空"比例 |
| 1B 运行时：把语种标签位置的 `None` 概率作 no-speech 分数，与现有前 16 token logprob 联合门控（Whisper 方式） | 中。Whisper 联合门控的整体收益约 1 点 WER，不是消灭 | 低；只改解码后处理，可离线用保存的概率先画曲线 | 运行时改动；会误删真语音（Null Token 论文提醒）；对新语种低置信度可能漏 | 在已有输出上画"误删真语音 vs 抑制率"曲线；阿语/感叹词是否高置信度 |
| 1C 运行时：Silero 类 VAD 前端 | 中高（Whisper 上 WER 112 → 10.8） | 增加依赖与延迟 | 影响 TS 重叠与注册音拼接，音乐/笑声不一定判为非语音 | 在 TS 与重叠集上看误切 |
| 1D 模型侧：Calm-Whisper 式只训少数头 | 未知（Qwen3 没证据） | 需做逐头屏蔽分析 | 迁移性无证据 | 不优先 |

BoH（过滤已知幻觉短语）：不推荐，我们的 167 种文本分散。

### 问题 2：新语种先验偏移

| 方案 | 预期收益 | 成本 | 风险 | 要验证什么 |
|---|---|---|---|---|
| 2A 同 1A：让非语音走 `None`，并在非语音上约束老师分布（即"非语音样本上的 KL"） | 中高（由原理推出，文献无直接数字） | 与 1A 合并，无额外成本 | 如果幻觉的根因在编码器表征，LLM 侧约束可能不够 | C4：语种位置阿语概率 vs `None` 概率 |
| 2B 运行时：语种标签位置做先验校正（对阿语 logit 减去与旧模型的偏差，或要求阿语置信度更高才接受） | 中；Null Token 论文支持标量偏置，但有误删代价 | 低 | 会伤真实阿语的短句/低置信度；文献没给 ASR 数字 | 在阿语真实测试集上看召回的代价 |
| 2C 语种平衡采样/训练温度 | 无文献数字 | 需新训练 | 主要影响语音而不是非语音 | 不优先 |

### 问题 3：TS 过度拒识

| 方案 | 预期收益 | 成本 | 风险 | 要验证什么 |
|---|---|---|---|---|
| 3A 数据配比修复：按 C3 找出缺席/在场配比、KL 覆盖缺口，在阶段 2 对 TS 缺席样本同样做 KL 或 CE 监督 | 高，直接对应"阶段 2 让 TS 判断变差"的根因层 | 取决于 C3；可能只是调配比 | 若 C3 没发现问题，则收益降低 | C3、C4 |
| 3B 辅助说话人/在场判别损失（WakeCue 式）：对 LLM 输入特征加线性头，不增加推理成本 | 中；WakeCue 误拒 45.8 → 9.46（与课程混合） | 改训练代码，一轮训练 | 效果不能单独归因；需编码器冻结下仍可训的位置 | 先在 C4 离线看 AUC 是否可由线性探针恢复 |
| 3C 运行时：对首 token 空概率设阈值/校准 | 低到中；如果 AUC 没降才有效 | 低 | 同时误拒升、误报升，说明单靠阈值很可能不够 | 用 C4 的 ROC，若阈值能同时回到阶段 1 水平才选 |

LoRA/冻结部分的证据：WakeCue 冻结解码器、只训 LoRA；Hsiao 称折扣 LoRA 缩放系数是缓解遗忘手段之一，但不如回放。我们阶段 2 是否全量训 LLM、是否用 LoRA，我没有核实，请按实际配置判断。

### 问题 4：旧语种保持

| 方案 | 预期收益 | 成本 | 风险 | 要验证什么 |
|---|---|---|---|---|
| 4A 增加旧语种（西语等）的 CE 回放，或扩大西语 KL 覆盖 | 中；Hsiao 称回放最有效 | 一轮训练，随 1A/3A 合并做 | 西语只退 0.10，可能在噪声内 | 西语测试集置信区间 |
| 4B 权重插值/缩放：阶段 1 的 LLM 就是原始 Qwen3（阶段 1 只训编码器），阶段 2 的 LLM 偏移量即任务向量，按 λ 缩放等同于 WiSE-FT / Task Arithmetic（若用 LoRA，等同折扣 LoRA 系数）。只需评测，无需新训练 | 中，且有可能同时改善问题 1、3、4（因为三者都来自阶段 2 的偏移） | 低：一组 λ（如 0.5~1.0）的评测 | ASR 上没有 WiSE-FT 的直接数字；Sequential Editing 里最优 λ 随步数变；λ 小会损失阿语 | 阿语 WER、176 段幻觉、TS 两集合、西语，五项一起画 λ 曲线；"前提 LLM 初始化相同"需先核实 |
| 4C EWC | Whisper 加语种上有数字（西语 2.8 → 2.8~3.0），但以新语种 WER +3 为代价 | 需 Fisher 计算 | 与我们的 KL 设计重叠 | 不优先 |

### 推荐顺序

1. C1–C4 静态核查与已有输出分析（无训练）。它们决定后面哪些方案成立：尤其是 C2（老师是否幻觉）、C3（TS 配比）、C4（TS 的 AUC 是否下降）。
2. 4B 插值/缩放评测（只需评测）：成本最低，且一次覆盖问题 1/3/4；只有在 LLM 初始化与老师一致时才成立。
3. 下一轮训练里合并 1A + 2A + 3A + 4A：非语音 `None` 负样本（含 KL）、TS 缺席样本监督、旧语种回放，一轮解决，不拆成多轮消融。
4. 运行时（单独标注，需用户确认再上线）：1B 的联合门控，先用已有输出离线画误删曲线；1C 的 VAD 只在 TS 集不受影响时考虑。
5. 3B 辅助说话人损失、1D 头干预：证据最弱，留作 C4 结果不支持前面方案时的后备。

## 未找到 / 未核实

- 未找到：LLM-ASR 加新语种后在非语音上偏向新语种的直接报道；语种平衡采样、logit adjustment、非语音 KL 在 ASR 上的数字；TS-ASR LLM 微调后拒识退化的专门报告；LLM-ASR 加语种的回放比例；WiSE-FT 在 ASR 上的数字；Seed-ASR/FireRedASR/SALMONN/Qwen2-Audio 的非语音幻觉专门修法。
- 仅摘要、未读正文：Hsiao 2025、LoRS-Merging、Speech-FT、2601.07038、2603.05354、2508.15882、2608.15940、2609.04561、2606.07473、LCAR。
- 2026 年下半年的预印本（2606.x–2611.x）多数未经同行评审，数字请复核。
