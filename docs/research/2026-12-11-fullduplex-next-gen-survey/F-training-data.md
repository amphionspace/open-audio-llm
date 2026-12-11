# F：全双工语音对话模型训练数据调研（调研日 2026-12-11）

> 状态：完成。覆盖 A–E、总表、三个目标的归纳、中文单列、未核实清单。
> 约定：每条事实后附来源；只在二手来源见到的标“（未核实）”；找不到写“未披露/未找到”。推断一律放在“【推断】”标注的段落。

## A. 真实双声道 / 分轨对话

### A1. DuplexChat（Nakata, Saito, Saruwatari；东京大学 / AIST；arXiv 2607.04941，2026-07-06）
- 规模：英语 282,634 h + 日语 132,723 h，合计约 415k h；英语只处理了约 2% 的 RSS feed，日语是 2026-04 PodcastIndex 全量。https://arxiv.org/html/2607.04941v1
- 来源与性质：公开播客；**真实内容，但“分轨”是模型分离出来的**（非录音时分轨）。无中文。
- 构造 pipeline（DuplexChat-Pipe）：PodcastIndex RSS（按 feed 语言标签过滤，剔除音乐类 feed）→ 下载并重采样 16 kHz，丢弃 >3 小时的节目 → pyannote/speaker-diarization-community-1，按 ≥5 s 静音切段，只保留“恰好两人”的片段，丢弃 <10 s、单人占比 >80% 的片段，少于 4 个有效片段的节目整个丢弃 → DialogueSidon（扩散模型，同时做分离 + 复原）输出左右声道。https://arxiv.org/html/2607.04941v1
- 质量（随机 600 条）：DNSMOS 英 2.92 / 日 3.11，Fisher 2.72；ITD（轨间区分度）英 0.880、日 0.867，Fisher 0.840；ITC 英 0.383 = Fisher，日 0.320。作者承认日语分离较弱，原因是 DialogueSidon 日语训练数据少。https://arxiv.org/html/2607.04941v1
- 时机统计（约 700 英 / 900 日条）：英语每分钟换手 6.2 次、backchannel 3.1 次、同时说话占 10%、带重叠的换手 48%；日语 10.5 次 / 5.6 次 / 21% / 50%。https://arxiv.org/html/2607.04941v1
- 获取与许可：GitHub sarulab-speech/DuplexChat、HF sarulab-speech/DuplexChat。第三方镜像卡片称：MIT 只覆盖“重建元数据与代码”，不覆盖播客音频，音频权利仍属发布方；清单含原始节目 URL、对话区间、说话人标签，**不含转写与分离后的音轨**。https://huggingface.co/datasets/hysi-lab/DuplexChat/raw/main/README.md （镜像卡片，上游未直接读到，标“上游未核实”）
- 谁用它训过什么：论文明确“下游训练效果留待未来工作”，**无训练结果**。https://arxiv.org/html/2607.04941v1
- 相关：DialogueSidon（arXiv 2604.09344，CC BY 4.0）用 Fisher + 英/德/日/西/中 CALLHOME 约 8,902 h 的 (干净, 退化) 配对数据训练，用来做分离。https://arxiv.org/html/2604.09344
- 同类的小工作（均 2026 年，均只有数据层面评估，无下游训练）：Kezek（arXiv 2611.16933，单声道双人→分轨，保留短回应 0.83 vs pyannote→DialogueSidon 的 0.69，约 230 h 音频 / GPU 小时）https://arxiv.org/abs/2611.16933 ；ConversationalVoice（arXiv 2609.08147，三种产物：分离 / 按源转写重建 / 受源语境约束的扩写，“用真实对话的时间轴重新合成内容”的做法，明确不评估下游训练）https://arxiv.org/abs/2609.08147 ；Beyond Two Tracks（arXiv 2610.27109，说话人锚定路由，长对话轨道错配时间 43.9%→4.1%）https://arxiv.org/abs/2610.27109

### A2. J-CHAT（日语，对照用，LREC 2026）
- 单声道播客 + YouTube，v1 HTML 写 69k h（YouTube 11k + 播客 58k），共 4,937,497 段；CC BY 4.0；因为是单声道，J-Moshi 必须再做说话人分离伪造立体声。https://arxiv.org/html/2407.15828v1 ；https://arxiv.org/html/2506.02979v1
- J-Moshi（Nagoya，Interspeech 2025）：J-CHAT 预训练 → 344 h 真实双声道（Callhome 16h、CSJ 12h、旅行社对话 115h、自有闲聊 148h、咨询 53h）微调；另用 multi-stream TTS 合成 602 h，合并 946 h 二次微调后“有意义度略升”。说明：**少量真实双声道 + 大量伪双声道/合成的组合已有先例**。https://arxiv.org/html/2506.02979v1 （搜索摘要给出合成数据 WER 24.6%，正文数字未逐项核实）

### A3. Seamless Interaction（Meta，arXiv 2506.22554）
- 规模：4,000+ 小时面对面 dyadic 互动，4,000+ 参与者，约 65,000–70,000 段（每段 2–10 分钟）；真实；音频 48 kHz 16bit，每人佩戴领夹麦，**按人分轨**（并做过 AEC 去串音）；只含“活动时段”，不含休息时段。https://arxiv.org/html/2506.22554v2
- 语言：论文称采集于美国，数据卡与论文片段均未给出语种占比（推测以英语为主，**未核实**）；中文几乎为零。数据卡：https://huggingface.co/datasets/facebook/seamless-interaction/raw/main/README.md
- 标注：时间对齐转写、VAD；约 4,500+ 个“兴趣片段”有视觉行为 / 内在状态 / 理由标注（子集）；带人格（Big Five）、关系类型。https://arxiv.org/html/2506.22554v2
- **许可证有冲突**：论文页写 CC BY-SA 4.0（那是论文本身），HF 数据卡写 **CC-BY-NC 4.0**（不可商用）。以数据卡为准。https://huggingface.co/datasets/facebook/seamless-interaction/raw/main/README.md
- 用途：训练 Meta 自己的 dyadic 动作生成模型（非语音对话模型）。https://arxiv.org/html/2506.22554v2

### A4. otoSpeech（oto.earth，英语，真实，双声道，多档）
- full-duplex-280h：280 h 原始，48 kHz 分声道，含会话元数据、说话人档案、涂抹区间、参与者问卷；HF 标 CC BY 4.0（需同意共享信息才能下载）。https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h
- processed-141h：由 280h 筛选 + 降噪增强，并加入新样本，44.1 kHz，CC BY 4.0。https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-processed-141h
- turn-104h（= TurnBench 训练集，arXiv 2608.25218 在卡片上标注）：420 段、104.94 h，带说话人逐字转写 + 换手事件标注（overlap / interruption / backchannel / filler / laughter / floor hold / 非语音事件）；许可证 oto-speech-license-v1.0，**仅限非商用研究，商用需另签**。https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-turn-104h
- video-full-duplex-21h：81 段 / 27 人 / 20.65 h，每人一路 720p 视频；otoSpeech Video License 1.0：可免费用于研发与商用、含训练并商用模型，不得再分发、不得克隆声音/人脸；发布模型须把限制传递给用户。https://huggingface.co/datasets/otoearth/otoSpeech-video-full-duplex-21h
- 商用大包：页面称 1,125 h 双人英语对话商用许可“$20/小时起”。https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h
- 训过什么模型：本次未找到公开的训练结果。

### A5. Open Yap 1K（The Agentic Data Company，英语，真实，双声道）
- 1,000.245 h，1,602 段，239 说话人，平均 37.5 分钟；每个说话人自带伙伴（66% 朋友、9.8% 情侣、9.5% 同事、8.4% 家人、6.3% 陌生人）；48 kHz，每人一个文件；转写是 Deepgram Nova-3 的词级 ASR（未人工校验）；v1.0 转写里只有 word 与 filler 两类，**笑声、咳嗽等没有标**。页面称“免费，商用和研究均可”（需申请访问）。https://theagenticdatacompany.com/open-yap-1k
- 页面自述：相比 Fisher/Switchboard 分配话题与搭档，朋友间对话“打断更多、backchannel 更多、间隙更短”。这是厂商自述（未核实）。
- DuplexDrama 论文把 Open-Yap-1K 与 DuplexConv 并列为“大规模自然对话且带重叠”的真实数据。https://arxiv.org/html/2609.12872
- 训过什么模型：未找到。

### A6. DuplexConv / SmoothConv（ASLP@NPU + QualiaLabs；**中文**；真实多声道）
- DuplexConv：2,000.21 h，93,709 个音频文件，平均 76.84 s；普通话；场景为 Tutoring（辅导，目录前缀 edu）和 Social Chat；多声道 wav + JSON（逐帧每声道 VAD、每声道逐句 ASR）；**LLM 辅助标注**（转写、说话人结构、换手信息、场景标签）；许可 CC BY-NC-4.0。https://huggingface.co/datasets/qualialabsAI/DuplexConv/raw/main/README.md
- SmoothConv：100.53 h，2,503 文件，**专家人工标注**：毫秒级对齐转写、换手标签（complete / incomplete / backchannel / wait）、停顿与声音事件（笑、咳、呼吸、静音等）、说话人性别 / 年龄 / **情绪**标签、环境描述；CC BY-NC 4.0。https://huggingface.co/datasets/qualialabsAI/SmoothConv/raw/main/README.md ；https://raw.githubusercontent.com/qualialabsAI/SmoothConv-DuplexConv/main/README.md
- 注意：我们本地登记为“SmoothConv 中文 27 小时”，而上游卡片写 100.53 h；**需确认本地 27 h 是不是子集或旧版**。
- “Tutoring”可能含儿童说话人（SmoothConv 年龄字段含 child），“多方”（multi-party）而非严格两人；上游说明是 multi-party（卡片原文）。
- 2026-04 另发 FastTurn 测试集（SmoothConv 子集，换手状态预测评测）。https://raw.githubusercontent.com/qualialabsAI/SmoothConv-DuplexConv/main/README.md
- 引用它的工作：DuplexDrama、AmphionLive（见搜索结果）、arXiv 2612.10891（真实用户对话的轮次预测，未读原文，标未核实）。其官方论文 arXiv 号为占位符 0000.00000，**论文尚未公开**。

### A7. HumDial（ICASSP 2026 Human-like Spoken Dialogue Systems Challenge 全双工赛道）
- 性质：**真人录制，但不是自发对话**：DeepSeek 生成带交互线索的剧本，再由人按剧本录制。“>100 小时人类录制交互语音”，中英双语，有 train/dev/test 划分；场景：打断（追问、否定/不满、要求重复、换话题、静音/停止）与拒答（用户实时 backchannel、停顿处理、第三方说话、对他人说话）。https://arxiv.org/html/2604.21406
- 表 1 每类 train 约 1.2k 条，其中“第三方说话”train 仅 120、“对他人说话”train 为 0（dev/test 才有）。https://arxiv.org/html/2604.21406
- **对我们的缺陷“旁人说话不会拒答”最对口**，但 train 里这两类很少。
- 许可与具体下载：论文称数据已开源 GitHub ASLP-lab/HumDial-FDBench，许可证本次未核实。

### A8. Fisher / Switchboard / CALLHOME / CANDOR（经典）
- Fisher：约 2,000 h 电话对话，随机配对 + 指定话题，每方一个声道，8 kHz；Moshi 在其上微调以获得全双工能力（用 AudioSR 升到 24 kHz）。https://arxiv.org/html/2410.00037
- Open Yap 页给出交付小时：Fisher English 1,959 h、Switchboard-2 898 h、Switchboard-1 260 h、CALLHOME English 56 h（均付费，电话带宽）。https://theagenticdatacompany.com/open-yap-1k
- CANDOR（BetterUp）：1,656 段英语视频通话，约 850 h（HF 数据卡口径 860 h），1,456–1,460 人；MultiTalk 论文称其“英语、dyadic”。https://arxiv.org/html/2609.36903 ；论文原文 https://www.science.org/doi/10.1126/sciadv.adf3197 （本次抓取被 403，数字来自搜索摘要，**标未核实**；许可证未核实）
- NemotronLabs VoiceChat 的 SFT 里用了 Fisher；它的评测里用 CANDOR 子集做 pause handling。https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B/raw/main/README.md ；https://arxiv.org/html/2609.21967v1
- Moshi 另用了 170 h“多对参与者自然与脚本化对话、分声道”的监督多流数据（未披露来源），用来提升 Fisher 之外的质量。https://arxiv.org/html/2410.00037

### A9. 商业数据与小型开源样本
- MagicData / MagicHub 双轨对话开源样本：中文约 10 h + 英文约 5 h，隔音室录制、分轨、含重叠 / backchannel / 笑声等非语言发声；论文拿它微调 TTS 提升了主客观自然度。https://arxiv.org/html/2509.04093 ；下载页 https://magichub.com/datasets/multi-stream-spontaneous-conversation-training-datasets_chinese/
- 海天瑞声 / Datatang / DataHive 等：**本次未做检索，未找到**（见文末“未核实清单”；如需要再查）。
- 新产业数据：Human-1（Josh Talks，印地语，真实对话，arXiv 2604.23295）——标题说明“用真实对话训练全双工”，数据规模与许可本次未读到。https://arxiv.org/abs/2604.23295 （未核实）

## B. 合成全双工语料及构造方法

### B1. Behavior-SD（Lee, Kim, Kim；NAACL 2025；SNU）
- 108K 段 / 2,164 h，英语，CC BY 4.0；训练集 106,317 条；LLM 在 SODA 对话上生成带行为（utterance length / filler / backchannel / interruption 次数）的脚本，CosyVoice 合成；json 里有每句 start/end 时间与 backchannel 列表。https://huggingface.co/datasets/yhytoto12/behavior-sd/raw/main/README.md ；https://aclanthology.org/2025.naacl-long.484/
- 时机怎么定：由 LLM 脚本里的行为标记 + TTS 渲染决定；卡片与摘要中**未看到用真实对话统计校准**（论文正文未读，标“正文未核实”）。
- 用它训的模型：F-Actor（arXiv 2601.11329）——仅 2,164 h、52 个说话人，训出可按指令控制 backchannel / 打断次数的全双工模型；作者承认“真实宽带全双工数据不存在，合成是务实选择”。https://arxiv.org/html/2601.11329v3
- 许可：数据 CC BY 4.0，可商用；但 CosyVoice 合成的语音是否有额外限制未核实。

### B2. InteractSpeech（Chen et al.，EMNLP Findings 2025，p.8024–8033）
- 论文原文本次没找到 arXiv 版。AmphionLive 论文称其 112 h 合成 + 38 h 真实，共 150 h，标注 backchannel / 打断 / gap。https://arxiv.org/html/2612.13684 （二手，未核实）
- Gander 报告描述了这一管线（引用 Chen et al. 2025b）：先按场景 / 话题 seed 或改写真实助手日志转为对话，再标注“竞争性打断”和“支持性 backchannel”；**backchannel 词表 266 条中文 + 170 条英文，分 11 类意图**；backchannel 须嵌在对方话语内且 <8 个汉字或 <6 个英文词；每轮有显式 onset / duration / overlap 区间；规则门 + LLM 评审；打断起点在被打断轮中均匀分布，不集中在末尾。https://arxiv.org/html/2609.08977v2

### B3. DuplexDrama（arXiv 2609.12872，2026-09）
- 4 阶段：人设+场景 → 带 interrupt / backchannel / incomplete + 情绪 + 声音事件标签的脚本 → IndexTTS2 表现力合成（64 个音色、音色 + 情绪条件）→ 强制对齐后按触发词起点混入声音事件。https://arxiv.org/html/2609.12872
- 规模：生成 >2,000 h；**将开源约 800 h（6,400 段，约 500 h 中文 + 300 h 英文）**；平均 460 s / 段，约 362k 轮；行为占比：interrupt 2.4%、backchannel 0.6%、incomplete 0.7%（均按轮数计）。“将开源”，许可证声明为非商用学术（素材来源），具体 license 未给。https://arxiv.org/html/2609.12872
- 声音事件：52 类 / 2,203 个短音频，环境噪声 7 类 / 600 条长音频，用 SNR 控制混入；**每段对话每个声道配一路背景声道**；事件被放在脚本里语义合理处（对齐到触发词）。素材“来自可公开获取的来源，仅用于非商用学术研究”。https://arxiv.org/html/2609.12872
- 时机：打断 = 前一句淡出 + 后一句拉入，backchannel = 对齐叠加到另一轨；**没有用真实时间统计校准**，作者把“更真实的双工标签分布、TTS 的副语言现象”列为未来工作。
- 没有下游训练结果。

### B4. Agentic-DuplexGen（arXiv 2608.16053，Institute of Science Tokyo）
- “内容—时机—声学”三段解耦：LLM 写脚本 → 两个全双工模型（Moshi 内独白架构）互相听着“演”出脚本（脚本约束解码，受限词表 + 可调 max_padding 避免过长沉默）→ 高保真 TTS 按已生成的时机重新渲染。https://arxiv.org/html/2608.16053
- **与真实对话分布校准**：以 PriMock57（医患真实对话）为参照，FTO（floor-transfer-offset）Wasserstein 距离 0.695 → 0.366（相对降 47%），涌现的时机能复现“重叠换手模式 + 长沉默尾巴”，而拼接基线塌缩成单一接近 0 的间隙。https://arxiv.org/html/2608.16053
- 规模极小：演示库为医患对话，基准 180 段 / 175 分钟；零训练；音频仅限研究。
- 价值：给出“用一个会说话的全双工模型当时机生成器”的低成本路线。

### B5. DuplexGen（Kim et al.，arXiv 2607.26178，CC BY-SA 4.0）
- 摘要：真人语料有自然时机但缺角色与场景规范；提示式合成没有基于人类偏好；用**少量 slot 级人类偏好标注**对 LLM 预测做校准，实现按场景自适应的换手风格；在 6 个合作 / 竞争任务里更贴近人类偏好；训出的模型有“人类偏好的换手行为”。结论：“**人工校准，而非语料规模或提示设计**，决定场景化换手合成”。https://arxiv.org/abs/2607.26178 （只读到摘要，HTML 全文未读到）

### B6. MultiTalk（arXiv 2609.36903，NeurIPS 2026 Evaluations & Datasets Track；SenseTime 系）
- 57.6k h 合成：MultiTalkPT 54.4k h 双人中英预训练 + MultiTalkFT 3.2k h 多方（2–9 人，最常见 3 人）微调；另有 MultiTalkBench（真实多方录音，均长 32.6 分钟，CC BY-SA 4.0）。数据 **CC BY-NC 4.0**（受制于研究用途的文本种子数据和 Gemini API 条款），引擎 Apache-2.0。https://arxiv.org/html/2609.36903 ；https://huggingface.co/datasets/MultiTalk/MultiTalkPT/raw/main/README.md
- 时机规则：LLM 脚本里显式插入 backchannel 短轮、用 em-dash 标记打断、标记重叠、**显式静音轮 [Xs]，X∈[1,5] 秒**；渲染时同声道不重叠；“gap-compression”把相邻跨说话人边界压成**重叠 0.2–0.6 s（普通换手）/ 1–2 s（被打断时）**——这是写死的区间，不是真实统计。https://arxiv.org/html/2609.36903
- TTS：IndexTTS2，每轮带 8 维情绪向量（emotion/intensity/speed/volume/dialect 5 维控制）；全部 LLM 种子含情绪、职业、知识、角色。
- 训出的模型：Moshi-MTB（基于 Moshiko-7B，两阶段，约 560 + 33 GPU 小时）；多方 IQ 2.41→8.56，但 MultiTalkBench 总分 13.15 对人类 68.74，差距大。同一论文称合成 → 真实有声学失配。https://arxiv.org/html/2609.36903

### B7. Moshi（Kyutai，arXiv 2410.00037）
- 流程：7M 小时无监督音频预训练 → 用 pyannote 分离出的“模拟多流”后训练（**没有重叠，不活跃说话人完全静音**）→ Fisher（2,000 h）微调获得真全双工 → 170 h 监督多流数据 → 指令微调：用微调过的 Helium 生成“真实感”脚本，**用自家多流 TTS 合成超过 20k 小时**，且 TTS 以单一演员录制的 70+ 种说话风格独白为条件，保证 Moshi 音色一致。https://arxiv.org/html/2410.00037
- 要点：真人时机只来自 Fisher（电话 8 kHz 升采样）；合成指令数据负责“聪明”。

### B8. NemotronLabs VoiceChat 11B（NVIDIA，arXiv 2609.21967，权重 OpenMDW 1.1）
- 模型卡：音频训练数据约 550k h，真实 + 合成混合（Fisher、LibriVox、LibriTTS、VCTK、Voxmovies、JL-Corpus、Riva Speakers 内部集、PersonaPlex 训练集、Ultrachat 文本等）。https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B/raw/main/README.md
- 论文附录：CPT 约 530k h“把纯文本段落按句交替分给 user/agent 再 TTS”的伪对话；SFT 保留 0.40 权重的同类数据，再加 Duplex chat 约 72k h / 4.3M 对话、**Natural voice conversations 约 4.2k h / 45k 对话**、VoiceBench-targeted 3.8k h、工具调用约 7.0k h、安全约 1.1k h（合计与“约 7.9 万小时”接近：72k + 4.2k + 3.8k ≈ 80k，但这是我的加总，论文没写 79k）。https://arxiv.org/html/2609.21967v1
- **时机怎么来**：SFT 里是在线增强，不是真人统计：早期打断 p=0.1（把某个 agent 轮截断后再续 8 帧 = 640 ms 再 EOS，让下一轮 user 与之重叠）；backchannel 注入 p=0.05/样本（0.5/agent 轮），把**录制的** backchannel 音频按响度匹配混进 user 声道；agent 文本延迟 2 帧（160 ms）。噪声 DNS5 + DEMAND，SNR −30~60 dB，另有房间 / 麦克风脉冲响应、编解码增强。https://arxiv.org/html/2609.21967v1
- 评测：FDB 1.0 pause handling 在合成集 TOR 15.3%、在 CANDOR 子集 25.5%——两者差异本身说明合成→真人有落差。https://arxiv.org/html/2609.21967v1

### B9. Gander（Omni Interaction Agent，arXiv 2609.08977）/ Realtime-Venus（arXiv 2609.13814，CC BY-NC-SA 4.0）
- Gander：语音交互约占训练语料 37%、视听交互约 40%；全双工打断 / 换手一类 260.8K 对话；管线见 B2；**不披露小时数**。https://arxiv.org/html/2609.08977v2
- Realtime-Venus：音频 + 视频后训练语料 >2.8M 样本；管线三段：场景与交互规划 → 副语言与声学实现（加犹豫、填充停顿、重复、自我纠正、未说完、**笑声和呼吸**；前景对话与“场景匹配的次要说话人与环境声”混合，事件 onset/时长随机化出不同重叠条件）→ 时间对齐；覆盖**中文、英文、中英夹杂**；含“指向他人的话”和“背景人声”这类应忽略的情形。https://arxiv.org/html/2609.13814v2
  - 这是“合成中混入旁人 / 背景人声做负样本”的最直接公开描述，对应我们的缺陷。数据本身不公开（论文只给统计，未见数据发布，标未核实）。

### B10. Fun-Audio-Chat（阿里通义，arXiv 2512.20156）
- 后训练“数百万小时”级语音数据（未细分），含在内部的 voice empathy 数据；全双工阶段：“用 OmniFlatten 的数据合成方法，把高质量半双工对话数据增强为带模拟全双工行为的对话”；**未披露全双工小时数**。https://arxiv.org/html/2512.20156v2

### B11. LLM-DM（Zhang et al.，Tencent，arXiv 2502.14145）
- 这是**文本级**数据：用 Yuanbao 大模型生成带 4 种控制 token 的全双工文本对话，20,000 个 prompt，清洗后 11,990 段 / 80,338 轮，仅中文；场景占比约为正常换手 47%、真实打断 21%、非意图打断 19%、未说完 13%（搜索摘要，正文图 1(e)，数字**未逐项核实**）。**不含音频**，用来训 0.5B 语义 VAD。https://arxiv.org/html/2502.14145v1 ；评测另用“真实录音的人工标注 query 完整性”。

### B12. 时机校准小结（事实）
| 工作 | 时机怎么定 | 是否用真人统计校准 |
|---|---|---|
| Behavior-SD | LLM 脚本行为标记 + TTS | 未见（正文未核实） |
| DuplexDrama | 脚本标签 + 淡出/叠加 | 否，列为未来工作 |
| MultiTalk | 静音轮 1–5 s、重叠区间写死 | 否 |
| Nemotron VoiceChat | 在线增强：640 ms 打断、录制 backchannel 注入 | 否（概率超参） |
| Agentic-DuplexGen | 全双工模型实时演出 | **是**，用 PriMock57 的 FTO 分布评估，W 距离降 47% |
| DuplexGen | LLM 预测 + 少量人类偏好标注校准 | **是**（人类偏好） |
| ConversationalVoice | 保留真实对话的轮序 / 停顿 / 重叠，重新合成内容 | **直接继承真实时间轴** |
| J-Moshi | 真实 344 h 双声道提供时机，合成 602 h 提供内容 | 部分 |

## C. 野生音频 → 全双工训练数据 pipeline（见 A1 的细节）
- DuplexChat-Pipe（开源，英日）：RSS→过滤→两人段 pyannote→DialogueSidon 分离。质量评估指标：DNSMOS、SQUIM 的 STOI/PESQ、ITC/ITD；时机统计沿用 Full-Duplex-Bench 口径。https://arxiv.org/html/2607.04941v1
- DialogueSidon（SIGDIAL 2026）：SSL-VAE 潜空间 + 扩散预测，联合复原 + 分离；训练用 (Sidon 复原后的电话对话，人工加噪) 配对约 8,902 h。https://arxiv.org/html/2604.09344
- Kezek：“先整段决定谁何时说，再分离”，强调**短回应保留率、对方单独说话时的泄漏、声道互换、覆盖率**这些标准分离指标看不到的指标；约 230 h 音频 / GPU 小时；代码与权重“宽松许可”。https://arxiv.org/abs/2611.16933
- J-CHAT：podcast + YouTube 单声道，用 Whisper 语种识别 + pyannote 说话人段；对话占比约 41.9%（YouTube）/ 45.0%（播客，搜索摘要，未核实）。https://arxiv.org/html/2407.15828v1
- 成本：DuplexChat 英语 14 TB、日语 6.7 TB 音频；英语只跑了 2% feed 是“算力受限”；具体 GPU 小时与花费**未披露**。

## B13. 补充：把“旁人说话 / 背景人声 / 时机分布”做进合成数据（对应我们的两个缺陷）
- **A Harness for Synthesizing Diverse Naturalistic Full-duplex Conversations**（Tencent，arXiv 2609.28806）：英 + 中，两声道；用 LLM 把对话写成“事件 + 相对时间提示”，每个事件用 Qwen3-TTS 单独合成并**测量真实时长**，再按提示拼时间轴；用户声道里包含“旁人 side-talk”（对第三方说的话，不应触发回应）；**轮次让出间隙从“观测到的 floor-transfer offset 分布的重建”采样**，轮内停顿用另一个分布，两个分布故意重叠（长停顿可以长于短回复间隙）；输出的采样值可对照文献和真实语音审计；用它微调 Moshi，floor F1 0.893→0.962（teacher forcing）、自由生成的轮次覆盖率近乎翻倍。语料规模、是否公开：未披露。https://arxiv.org/html/2609.28806
- **UAF**（arXiv 2604.19221，CC BY 4.0）：统一前端 LLM，输入是“目标说话人语音 + 干扰说话人（由 VoxCeleb、CommonVoice 合成）+ 环境声（MUSAN）”的混合，标签只来自目标说话人；训练用 6,000 h（VAD/SR/ASR）+ 1,000 h（轮次检测 + QA）。https://arxiv.org/html/2604.19221 ；干扰来源细节来自搜索摘要（未核实）。
- **HumDial 获奖方案**：靠大规模合成数据训练专用分类器提升拒答。https://arxiv.org/html/2604.21406

## D. 副语言 / 情感 / 声音事件

| 数据集 | 规模 | 语言 | 真实/合成 | 标注 | 许可 | 谁用 / 效果 |
|---|---|---|---|---|---|---|
| E-chat200（E-chat，ISCSLP 2024，arXiv 2401.00475）| 184k 条 (问句文本, 回复, 情绪, 语音)，约 200 h，10 个说话人，5 类情绪（cheerful/fearful/angry/sad/neutral），10k 测试 + 10k 验证 | 中文（用中文 HuBERT + Atom-7B） | 合成（用带情绪标注的文本 + 情绪 TTS） | 情绪、回复文本 | 未找到发布页（未核实是否公开） | E-chat 自身；情绪识别准确率 74.1%。https://arxiv.org/html/2401.00475v2 |
| EChat-200K（OSUM-EChat，arXiv 2508.09600，ASLP@NPU）| 约 200k 段对话（表 1 记 0.2 Kh）| 中文为主（基于 WenetSpeech 等；语种细分未核实）| 合成 + 真实查询混合：DeepSeek 生成带副语言标签的问题 → CosyVoice2 生成问句 → **拼接对应声音事件片段** → DeepSeek 写共情回复 → CosyVoice2 合成回复；单标签（情绪、性别、年龄、声音事件）+ 多标签；**单标签情绪里有 107k 真实音频查询标签、多标签里 10k** | 情绪 / 性别 / 年龄 / 声音事件 | 仓库写“将发布”，是否已发布未核实；OSUM 代码 Apache-2.0。https://github.com/ASLP-lab/OSUM | OSUM-EChat（3B）在 EChat-eval 上得 87.1，商业模型 Doubao 在情绪维度仍更强；论文自己指出“合成情绪 TTS 的表现力不如真人，所以掺真实音频防过拟合”。https://arxiv.org/html/2508.09600v1 |
| OpenS2S（arXiv 2507.05177）| 英文 + 中文各约 50k 条共情 S2S 样本（搜索摘要，**未核实**）| 中英 | 合成：LLM 写问句与共情回复 + CosyVoice2 声音克隆 + InstructTTS 控制情绪 | 转写、情绪、年龄、性别 | 称“全开源（数据、代码、权重）”，具体 license 未读到 | OpenS2S 模型。https://arxiv.org/html/2507.05177v2 |
| ParaS2S / ParaS2SBench（ICLR 2026，arXiv 2511.08723）| 评测用合成 + 真实（IEMOCAP、MELD）；RL 用最多 100k 条语音 prompt；SFT 对照用 10k prompt = 100 h 配对数据 | 英 | 合成 prompt（gpt-4o-mini-tts、CosyVoice）+ 少量真实 | 内容 + 说话风格；**无需标签的 RL**（用奖励模型打分） | CC BY 4.0（论文）；数据发布情况未核实 | Kimi-Audio 用 GRPO 比 SFT 在内容 + 风格适当性上高 >10% 相对，且所需配对示范更少。https://arxiv.org/html/2511.08723 |
| SD-Eval 训练集（NeurIPS D&B 2024，arXiv 2406.13340）| 评测 7,303 条 / 8.76 h；训练集 1,052.72 h / 724.4k 条，由 11 个公开数据集构成 | 英 | 真实录音（8 个公开集）+ 合成回复（LLM 生成）；**环境子集用 LibriSpeech 混 AudioCaps 的 7 类环境声** | 情绪 / 口音 / 年龄 / 背景声 | 论文页 arXiv 许可；训练集发布情况未核实 | 三个基线；带副语言/环境标签的条件回复在主客观指标均更好。https://arxiv.org/html/2406.13340v1 |
| StyleTalk | 约 7 h / 2,235 段（5 轮；前 3 轮仅文本，后 2 轮含语音）；二手来源 | 英 | 合成 | 说话风格 | 未核实 | SD-Eval 相关工作指出其提供“说话风格”标注；ParaS2S 沿用它的“同一句话两种语气”测试设计。https://arxiv.org/html/2406.13340v1 |
| NonverbalTTS（NVTTS，arXiv 2507.13155）| 17 h | 英 | 真实（VoxCeleb + Expresso）+ 自动检测 + 人工校验（3 名标注） | 10 类非语言发声（呼吸、笑、叹气、打喷嚏、咳嗽、清嗓、呻吟、咕哝、打鼾、吸鼻）+ 8 类情绪 | 数据卡 Apache-2.0，但“音频遵循源数据许可（VoxCeleb、Expresso）”，商用要逐个核对 | 微调开源 TTS 后追平 CosyVoice2 等。https://huggingface.co/datasets/deepvk/NonverbalTTS/raw/main/README.md |
| NVSpeech / Emilia-NV（Amphion，arXiv 2508.04195）| 人工 48,430 条（约 76 h，1,578 人，主要来自游戏类语音）+ 自动 174,179 条 / 573.4 h（来自 Emilia 子集和 miHoYo 类语料）| **普通话**（跨语言可迁移到英语的实验）| 真实录音；人工 + 副语言 ASR 自动标 | 18 类词级副语言（笑、呼吸、咳嗽、“嗯/哦”等） | CC BY-NC-SA（研究） | 副语言 ASR（SenseVoice 最佳 CER 4.61%）+ 可控 TTS（CosyVoice/CosyVoice2 微调）。https://arxiv.org/html/2508.04195 ；https://github.com/AmphionTeam/Emilia-NV |
| Emilia2（arXiv 2611.13614，Amphion/CUHK-SZ）| 总 229,388 h / 41 语种去重；其中 **Emilia2-Dialogue 约 96,452 h（多说话人对话）**；指令标注 4.77M 条（25,053 h，其中对话 4,633 h）；NV 标签 933K 条（14,626 h，中英；对话里 4,200 h）| 41 语种（中文占比表未读到） | 真实野外音频 + 自动标注 | 说话人、停顿、自然语言风格指令、NV 标签 | “arXiv 非独占许可”只是论文；数据 license 未读到 | 训练长文本 / 对话 TTS（AR 与 NAR 模型）。**对话是单声道多说话人，不是分轨**（论文 pipeline 含 DiariZen 分段，未见分轨输出，标推断）。https://arxiv.org/html/2611.13614 |
| EmotionDialogCN（arXiv 2608.20905）| 21,880 段 / 400 h，119 名专业演员，18 类情绪，20 个场景 | 普通话 | **演员即兴表演**（面对面、音视频）| 情绪（18 类）、ASR 转写（Whisper-large-v3，WER 8.1%）| 论文页“非独占许可”；数据开放情况与 license 未核实 | 数字人 / 视听对话。https://arxiv.org/html/2608.20905 |
| SmoothConv（见 A6）| 100.53 h | 普通话 | 真实 | 专家标注的情绪、声音事件（笑、咳、呼吸）| CC BY-NC | 目前唯一同时有真人双轨时机 + 情绪 + 声音事件标注的中文集 |
| StreamAudio-2M（Audio Interaction Model，arXiv 2606.05121，CC BY 4.0）| 2.6M 条 / 302k h；MOSS 对话 392k 段渲染为 4,900 h；声音事件 ~171k 条（AudioSet、AudioX、ElevenLabs）；背景噪声 620 h（MUSAN、WHAM!、DNS）| 英中（未细分） | 合成：CosyVoice 对话 + 事件按层级策略拼成长流，**每条流配两路背景噪声**；标签是 `<silent>/<response>`，即“听到什么该开口、什么该忽略”| 流式响应 / 沉默标签 | HF zhifeixie/StreamAudio-2M（license 未读到）| Audio-Interaction；Proactive-Sound-Bench（644 个人工设计声音事件）Single 61.2 / Multi 62.8。https://arxiv.org/html/2606.05121 |

- **“门铃之后做出反应”的数据怎么造（事实）**：(1) DuplexDrama——脚本里写声音事件标签，强制对齐后在触发词起点按 SNR 混入，每声道配背景声道（见 B3）；(2) StreamAudio-2M——事件库（AudioSet 等）× 对话流组合，显式标注“何时必须回应、何时必须沉默”；(3) EChat-200K——把相关声音事件片段拼接到问句语音后面；(4) Realtime-Venus——前景对话混入“场景匹配的次要说话人 + 环境声”，事件起点 / 时长随机化；(5) SD-Eval——LibriSpeech 混 AudioCaps 的 7 类环境声。
- **没有找到**：FSD50K 直接用于对话模型“事件→反应”监督的论文（搜索只找到 FSD50K-Solo 这类素材库，arXiv 2605.13931，可作干净事件源，未读正文）。
- **Emilia 系列的情绪 / 风格版本**：未找到名为“Emilia-Emo”的发布。能确认的是 Emo-Emilia（ASLP-lab，Emilia 子集，1,400 条测试，7 类情绪，中英各 100/类）仅是情绪识别测试集（搜索摘要，未读原文，未核实）；Emilia2 提供风格指令与 NV 标签（上表）。
- 用 SpeechCraft（arXiv 2408.13608，带自然语言描述的表现力语音）本次只读到摘要页，规模未核实。https://arxiv.org/abs/2408.13608

## E. 表现力语音输出需要的数据

| 工作 | 数据披露 | 真实对话 / 带上下文 | 来源 |
|---|---|---|---|
| Sesame CSM | “公开可获得音频，经转写、说话人分离、分段、过滤后约 100 万小时，以英语为主”；训练序列最长 2,048 token（约 2 分钟）；用整段会话历史（文本 + 音频）定韵律；评测里“带上下文”的 CMOS 用 Expresso | 是：**带上下文的会话语音，来自野外音频 + 分离**，不是专门录制的对话 | https://www.sesame.com/research/crossing_the_uncanny_valley_of_voice |
| MOSS-TTSD（v0.5 博客）| 单人约 100 万 h + 对话 40 万 h（中文 10 万 h + 英文 27 万 h，另合成中英各 4 万 h 提升换人准确率）；从海量原始音频筛单人 / 多人对话，用 diarization 切成两人粗对话段 | 野外对话为主 + 少量合成 | https://openmoss.ai/blog/en/moss-ttsd/ |
| ZipVoice-Dialog / OpenDialog | OpenDialog 6.8k h（中文 1,759 h + 英文 5,074 h），**单声道**，WhisperD 重写说话人转写（因为 diarization 对 backchannel 等短句分错）；另有内部双声道人工转写 736 h 中文 + 84 h 英文（**未公开**）；数据 HF k2-fsa/OpenDialog，CC BY-NC 4.0（搜索摘要，未核实）| 真实野外 | https://arxiv.org/html/2507.09318 |
| Emilia2-Dialogue | 约 96k h 多说话人对话，带风格指令与 NV 标签 | 真实野外，单声道 | https://arxiv.org/html/2611.13614 |
| MagicData 双轨 15 h | 10 h 中文 + 5 h 英文，隔音室，含重叠 / 笑声；微调 TTS 后自然度主客观均升 | 真实，分轨 | https://arxiv.org/html/2509.04093 |
| Moshi TTS / 音色 | 一位演员录制覆盖 70+ 种说话风格的独白，用来让 Moshi 音色稳定；多流 TTS 合成 >20k h 指令数据 | 配音演员独白做“声音锚点” | https://arxiv.org/html/2410.00037 |
| Higgs Audio v3 | 仓库仅读到许可：研究与非商用许可，商用需另签；训练数据量本次未读到 | — | https://raw.githubusercontent.com/boson-ai/higgs-audio/main/README.md |
| NemotronLabs VoiceChat TTS | 3 秒参考音频做说话人条件；训练数据细节未单列 | — | https://arxiv.org/html/2609.21967v1 |
| EmotionDialogCN | 400 h 专业演员即兴表演（见 D） | 演员，面对面 | https://arxiv.org/html/2608.20905 |
| Dialogs（俄语，arXiv 2607.14310）| 20.6 h，棚内演员对话，3 人，12 类情绪 / 风格标签；作者承认没有重叠、背景噪声（摘要，未读全文）| 演员，脚本化 | https://arxiv.org/abs/2607.14310 |
| Open Yap 1K | 1,000 h 48 kHz 干净分轨，页面建议用于“表现力 TTS：自发韵律、笑、填充词、犹豫” | 真实，分轨，带上下文 | https://theagenticdatacompany.com/open-yap-1k |

- 观察（事实）：公开披露里，“对话式 TTS”几乎都是**野外音频 + 自动切分/分离**，规模 10 万–100 万小时；“配音演员”只用于音色一致或小规模表现力集（Moshi 单人 70+ 风格；俄语 20 h；EmotionDialogCN 400 h）。没有找到谁公开了“配音演员录制对话”的成本或时长。

## 总表（核心数据集）

| 数据集 | 规模 | 中文 | 真/合 | 双轨 | 主要标注 | 许可 | 训过什么 |
|---|---|---|---|---|---|---|---|
| Fisher | ~2,000 h | 否 | 真 | 是（8 kHz）| 转写 | LDC 付费 | Moshi、dGSLM、VoiceChat |
| CANDOR | ~850 h | 否 | 真 | 视频通话（轨道情况未核实）| 转写、调查 | 未核实 | 评测 / 分析 |
| Seamless Interaction | 4,000+ h | 否（基本英语，未核实）| 真 | 是（领夹麦）| 转写、VAD、视觉行为 | CC-BY-NC 4.0 | Meta 动作模型 |
| otoSpeech 280h/141h/104h/21h | 280/141/105/21 h | 否 | 真 | 是 | 会话元数据；104h 有轮次事件 | 280/141：CC BY 4.0；104h：非商用；21h 视频：可商用，限制再分发 | 未找到 |
| Open Yap 1K | 1,000 h | 否 | 真 | 是 | ASR 词级（未校验）| 称商用可（需申请）| 未找到 |
| DuplexChat | 415k h（英 283k + 日 133k）| 否 | 真（模型分离）| 分离得到 | diarization 区间；无转写 | 重建元数据 MIT；音频版权归发布方 | 无 |
| J-CHAT | 69–76k h | 否（日语）| 真，单声道 | 否 | 对话段 | CC BY 4.0 | J-Moshi |
| **DuplexConv** | 2,000 h | **是** | 真 | 是（多声道）| LLM 辅助转写、换手 | CC BY-NC 4.0 | 引用者有，训练结果未读到 |
| **SmoothConv** | 100 h | **是** | 真 | 是 | 专家：换手、情绪、声音事件 | CC BY-NC 4.0 | FastTurn 测试集 |
| **HumDial** | >100 h | **中英** | 真人按剧本录制 | 是 | 打断 / 拒答场景 | 未核实 | 挑战赛各队 |
| MagicData 双轨 | 10 h 中 + 5 h 英 | 是 | 真 | 是 | 转写，含笑声 | 未核实 | 微调 TTS |
| MagicData-RAMC | 180 h 普通话电话 | 是 | 真 | 轨道未核实 | 转写、VAD 时间戳 | CC BY-NC-ND 4.0（搜索摘要）| ASR 等 |
| Behavior-SD | 2,164 h | 否 | 合 | 是 | 打断 / backchannel / 填充词计数 | CC BY 4.0 | F-Actor、BeDLM |
| InteractSpeech | 150 h（112 合 + 38 真）| 词表含中文；语种未核实 | 混合 | 是 | backchannel / 打断 / gap | 未核实 | EMNLP Findings 2025 |
| MultiTalk PT/FT | 54.4k + 3.2k h | **是（中英）** | 合 | 是 | 词级对齐、角色 | CC BY-NC 4.0 | Moshi-MTB |
| DuplexDrama | 开源约 800 h（500 中 + 300 英）| **是** | 合 | 是（含背景声道）| 打断 / backchannel / 未说完、情绪、声音事件 | 未给出（仅非商用素材）| 无 |
| NemotronLabs VoiceChat 数据 | 约 550k h 总音频；对话 72k h + 自然对话 4.2k h | 否（英）| 合为主 + Fisher | 是 | — | 数据未公开（模型 OpenMDW）| VoiceChat |
| Emilia-NV / Emilia2 | 573 h 副语言 / 96k h 对话 | **是** | 真 | 否 | 副语言词级 / 风格指令 + NV | CC BY-NC-SA / 未核实 | NVSpeech、Emilia2 TTS |
| EChat-200K / E-chat200 / OpenS2S | ~200 h / 184k 条 / 100k 条 | **是（部分）** | 合成为主（EChat 掺真实）| 否 | 情绪等副语言 + 回复 | 发布情况未核实 | OSUM-EChat、E-chat、OpenS2S |
| StreamAudio-2M | 302k h | 含中文（占比未核实）| 合 | 否（双路背景）| 响应 / 沉默 | 未读到 | Audio-Interaction |
| Human-1（Josh Talks，印地语，对照）| 26,000 h，14,695 人 | 否 | 真，付费招募 | 是 | 质检 | **数据私有** | Human-1（Moshi 适配）|

## 三个目标：现成数据够不够 / 缺口 / 最省钱补法

> **以下全部是我的推断**，依据是上面各条事实；不代表原作者结论。

### ① 真人时机（停顿、打断、backchannel）
- 现成数据：
  - 英语真实分轨：Fisher（电话、8 kHz）、Open Yap 1K（1,000 h、48 kHz、朋友间）、otoSpeech（约 0.1–0.3k h，商用部分需付费）、Seamless（4k h 但 NC）。足够做“时机统计校准”和小规模微调，不足以单独做预训练。
  - 中文真实分轨：DuplexConv + SmoothConv（2,100 h，CC BY-NC）几乎是唯一公开大块；HumDial 是剧本录制；MagicData 双轨仅 10 h。
  - 野外大规模：DuplexChat（415k h，无中文）证明可行，但分离出来的“短回应保留”是已知难点（Kezek 论文：保留率 0.69–0.83）。
- 缺口：
  1. 合成数据的时机几乎都是**写死区间或 LLM 脚本标记**（MultiTalk 重叠 0.2–0.6 s、DuplexDrama 的 interrupt 仅占 2.4% 轮、Nemotron 的 640 ms 打断 + 5% backchannel），没人公开对照真实分布；这与我们论文里“真人停顿上抢话率 39.8% vs 合成 13.1%”的现象一致。
  2. 真人数据里 **“停顿 vs 让出”的歧义**（长停顿可以比短回复间隙更长）在合成数据里被抹平，除了 Tencent harness（2609.28806）有意让两个分布重叠。
  3. 没有公开的、带“思考停顿 / 未说完”标签的大规模中文真人数据。
- 最省钱补法（由低到高成本）：
  1. **用真人统计校准现有合成管线**：从 DuplexConv / SmoothConv（中）与 Open Yap / CANDOR / otoSpeech（英）统计 FTO、轮内停顿、backchannel 位置分布，替换写死区间（参照 harness 与 Agentic-DuplexGen 的做法）。成本几乎只是算力，且 Agentic-DuplexGen 已给出评价指标（FTO 的 Wasserstein 距离）。
  2. **“真实时间轴 + 重新合成内容”**：ConversationalVoice 方式——取真实对话的轮序、停顿、重叠，换内容重新合成（该论文自己没验证下游训练，需要我们自己做对照实验）。可直接用 DuplexConv 的逐帧 VAD 作为时间轴来源，但它是 CC BY-NC，**产出能否发布需法务判断**。
  3. **少量真人 + 大量合成的分阶段**：J-Moshi 的 344 h 真实 + 602 h 合成、Moshi 的 Fisher、Human-1 的两阶段，都是同一套路；所以真人部分不需要几万小时，千小时级就有先例（Human-1 的精选 1,000 h 微调）。
  4. 若要真人新数据：Human-1 证明“付费招募两人各自一路录音”可做到 26,000 h / 14,695 人（成本未披露）；开源数据里 Open Yap 的“让朋友互相邀请”能带来更多打断和更短间隙（厂商自述，未核实），可借鉴招募方式。

### ② 听懂情绪 / 语气 / 环境声并合理回应
- 现成数据：
  - 情绪共情对话：EChat-200K、E-chat200、OpenS2S、ParaS2S 的 prompt 集，**绝大多数是合成**；EChat-200K 论文明确指出合成情绪 TTS 表现力不如真人，因此掺了真实音频查询（单标签情绪里 107k 条）。
  - 非语言发声：中文有 Emilia-NV（573 h，NC），英文有 NonverbalTTS（17 h）。
  - 环境声：SD-Eval 的 AudioCaps 混音、StreamAudio-2M 的事件 × 对话流、DuplexDrama 的声音事件库（52 类、2,203 条；素材仅非商用学术）。
  - 中文真人情绪 + 事件标注：SmoothConv（100 h，专家标注）。
- 缺口：
  1. “真实对话里的情绪变化 + 对应的合适回应”没有公开大数据：EmotionDialogCN（400 h）是演员面对面、含视频，和纯语音全双工的格式不同；公开共情回复全是合成回复语音。
  2. “声音事件 → 恰当反应”的**监督是纯合成混音**，没有真实场景（真实家庭 / 车内环境中的门铃、警报）的对话数据；Realtime-Venus 与 StreamAudio-2M 的数据未见开放，只有 StreamAudio-2M 在 HF 上。
  3. 副语言感知很难在“文字中性”的句子上区分：ParaS2S 专门要求查询文字中性（需要靠声音判断），多数共情集合的问句文字本身就带情绪，模型可能只靠文字。
- 最省钱补法：
  1. 沿用 EChat-200K 管线（LLM 写带标签的问题 → 情绪 TTS → 拼声音事件 → LLM 写回复），但**把问句文字改成中性**，并按 ParaS2S 做“同一句话两种语气”的对照对；其中真实语音问句可用 SmoothConv / DuplexConv 的情绪标签 + Emilia-NV 的笑 / 呼吸片段抽取（均 NC，需法务）。
  2. 回复用 ParaS2S 的做法：不收集示范回复，而用奖励模型 + RL，示范数据需求更少（论文称 10k prompt / 100 h 配对数据即可做热身）。
  3. 环境声：直接复用 DuplexDrama / StreamAudio-2M 的“事件库 × 触发词对齐 × SNR”配方；事件库用 FSD50K / AudioSet 需逐条核对许可（AudioSet 只给 YouTube 链接，FSD50K 逐条 CC 许可，此条为我的背景知识，**未在本次来源中核实**）。
  4. 真实环境声数据是缺口；可以把我们自己 Emilia 系列带背景的真实片段当“真实噪声下的语音”来源。

### ③ 有人味的语音输出
- 现成数据：
  - 带上下文的会话 TTS：Sesame 靠约 100 万小时野外音频 + 分离（英）；MOSS-TTSD 40 万小时对话（中 10 万 h）；Emilia2-Dialogue 约 96k h；OpenDialog 6.8k h（中 1,759 h）。
  - 干净分轨且自发：Open Yap 1K（1,000 h，48 kHz）、otoSpeech、Seamless（领夹麦，NC）。
  - 非语言发声：Emilia-NV、NonverbalTTS。
- 缺口：
  1. 中文的**干净、分轨、自发、带笑声 / 叹气**的数据：DuplexConv 的录音条件未披露音质指标；MagicData 双轨仅 10 h。
  2. 公开资料里没有谁披露“配音演员对话录音”的成本与时长，只有 Moshi 的单人独白（70+ 风格）和 EmotionDialogCN 的 400 h 演员表演。
  3. Open Yap 页面指出 v1.0 转写**没有标笑声 / 咳嗽**，需要补标。
- 最省钱补法：
  1. 把 Emilia-NV 的副语言 ASR 反过来用于给自有真实对话（DuplexConv / 播客分离）**自动补标笑、呼吸、填充词**，再训练 talker；Emilia-NV 自己已经用这条路得到 573 h（自动部分）。
  2. 用 DuplexChat-Pipe 式的流程在**中文播客**上建带上下文的对话语音（DuplexChat 的 pipeline 开源、语言无关，中文是我们的推断：日语已从 PodcastIndex 全量跑过，说明按语言标签过滤的方法可迁移；但 DialogueSidon 的日语训练数据少导致分离变差，中文预计也有同样问题，需先评估）。
  3. 少量演员数据只用于“声音锚点”和风格覆盖（Moshi 做法），不追求对话规模。

## 中文方向单列（均为推断，事实依据见上）
- 公开可用的中文真实多声道对话：**DuplexConv 2,000 h + SmoothConv 100 h（CC BY-NC 4.0）**；MagicData 双轨 10 h；MagicData-RAMC 180 h（电话，CC BY-NC-ND，轨道情况未核实）；HumDial >100 h（剧本录制，中英）。合起来约 2.3k h，且多数不可商用。
- 中文合成：MultiTalk 中英（CC BY-NC）、DuplexDrama 约 500 h 中文（尚未发布）。
- 中文野外单声道：OpenDialog 1,759 h、Emilia2-Dialogue（96k h 总，中文占比未读到）、MOSS-TTSD 内部 10 万 h（不公开）。
- 够不够：
  - 对“时机校准 + 微调”基本够用（Human-1 的千小时精选微调有先例、J-Moshi 的 344 h 真实有先例），但**许可是瓶颈**：我们要发布开源权重与 Apache-2.0 数据，而这批真实数据都是 NC。若只在内部做统计校准、不重分发数据，风险较小，是否可行请法务确认。
  - 对“预训练规模”不够：没有中文版 DuplexChat。
  - DuplexConv 的“Tutoring + Social Chat”两个领域偏窄，辅导场景可能含儿童说话人（年龄字段含 child）。
- 补法（由省到贵）：① 做中文播客 / 访谈的 DuplexChat-Pipe（需先评估 DialogueSidon 在中文的分离质量，用 Kezek 的“短回应保留率”类指标）；② 用中文真实时间统计校准 MultiTalk 类合成管线；③ 付费招募两人分轨录音（Human-1 与 otoSpeech 商用包 $20/小时是价格参照）。

## 未核实 / 未找到清单
- **未找到或未检索**：海天瑞声、Datatang、DataHive 的对话数据（本次只搜到 MagicData；检索无结果）；CANDOR 许可证与音轨形式；Fisher / Switchboard 的 LDC 授权条款（页面未读到条款）。
- **只在二手来源看到**：DuplexChat 许可与镜像卡（上游卡片未读到）；OpenS2S 50k+50k；StyleTalk 7 h；MOSS-TTSD 中英细分（博客读到了总量，细分来自博客正文；论文 v1.0 未读到）；SpeechCraft 规模；Emo-Emilia；InteractSpeech 112 h + 38 h；LLM-DM 场景占比；J-Moshi 合成 WER 24.6%；J-CHAT 对话占比。
- **读到了摘要但没读到全文**：DuplexGen（2607.26178）；Behavior-SD 论文正文（时机是否有校准）；Human-1 成本；Kezek；ConversationalVoice 细节。
- **本地数据对不上**：SmoothConv 本地登记 27 h，上游 100.53 h；NemotronLabs VoiceChat“约 7.9 万小时”在论文里没有这个数，只能得到 72k + 4.2k + 3.8k ≈ 80k 的加总（我自己加的）。
- **Gander / Realtime-Venus / Fun-Audio-Chat 的全双工小时数：未披露**。
- **许可证冲突**：Seamless Interaction（论文页 CC BY-SA 4.0 vs 数据卡 CC-BY-NC 4.0，以数据卡为准）。
- 其他：HumDial 许可、DuplexDrama 开源后许可、EChat-200K 是否已发布、StreamAudio-2M 许可、OpenDialog 许可（搜索摘要称 CC BY-NC 4.0）、Open Yap 1K“商用可”条款原文、otoSpeech 商用大包价格仅来自 HF 页面横幅。
