# 全双工 / 实时语音对话模型评测基准调研（C-benchmarks）

调研日期：2026-12-11。所有事实后附来源；仅二手来源的标"（未核实）"；未找到的写"未披露/未找到"。
"【推断】"开头的是调研员判断，不是来源原文。本文件按 A/B/C/D 分组逐步写入。

---

## A. 双工行为

### A1. Full-Duplex-Bench v1.0（Lin et al.，ASRU 2025）
- 测什么：pause handling、backchanneling、smooth turn-taking、user interruption 四项。arXiv 2503.04721（3 Mar 2025 提交，v3 2025-08-16）。https://arxiv.org/abs/2503.04721
- 样本量：Candor pause handling 216、Candor smooth turn-taking 119、ICC backchannel 55、合成 user interruption 200、合成 pause handling 137。https://arxiv.org/html/2503.04721
- 语言：论文数据为英文（Candor、ICC、GPT-4o 脚本 + ChatTTS）；未见中文。https://arxiv.org/html/2503.04721
- 数据真假：混合；Candor/ICC 为真实对话片段，interruption/部分 pause 为 GPT-4o 写稿 + ChatTTS 合成。同上。
- 指标/裁判：规则指标（TOR、latency 等）+ GPT-4o 打 0–5 分评回复质量；ASR 用 parakeet-tdt-0.6b-v2。https://arxiv.org/html/2503.04721 ；https://raw.githubusercontent.com/DanielLin94144/Full-Duplex-Bench/main/README.md
- 接入方式：离线 server-client 推理（静态预录音频），不要求实时 WebRTC。同上 README。
- 开源：GitHub 代码；README 称 LICENSE 仅适用于代码和作者自有数据，Candor 子集自 2026/11 起只能从 BetterUp 的受限 HF 仓库申请，不得再分发；ICC 遵守原条款。https://raw.githubusercontent.com/DanielLin94144/Full-Duplex-Bench/main/README.md 。具体代码许可证类型：README 未写明（未找到）。
- 最好成绩：v1 论文原文未在本次抓取中核出单一"榜首"；官方 README 无榜单。未披露。
- 已知问题：Candor 子集现需申请，复现门槛上升（同上 README）。其余【推断】：合成 interruption/pause 与真实偏差，ChatTTS 声音偏单一。

### A2. Full-Duplex-Bench v1.5（ICASSP 2026）
- 测什么：重叠语音处理。四个场景：user interruption、user backchannel、talking to others、background speech；指标含行为类别（Respond/Resume/Uncertain/Unknown）、stop/response latency、韵律适应。arXiv 2507.23159（2025-07-30，v4 2026-04-26）。https://arxiv.org/abs/2507.23159
- 裁判：GPT-4o 只看 Parakeet-TDT 的 ASR 转写做语义分类。https://arxiv.org/html/2507.23159
- 语言：英文（未见中文）。数据由作者创建。README："The synthetic v1.0 subsets and v1.5 data are created by us"。https://raw.githubusercontent.com/DanielLin94144/Full-Duplex-Bench/main/README.md
- 接入：离线 server-client，兼容开源和商用 API 模型。https://arxiv.org/abs/2507.23159
- 成绩（原文，较早模型）：GPT-4o Realtime 在 user interruption 的 Respond=0.78；Gemini 在 background speech 的 Resume=0.99、stop latency>1.7 s。https://arxiv.org/html/2507.23159 。（这是 2025 年的测试结果，之后 README 新增 Gemini 3.1 Flash Live Preview 支持，但未见新数字。）
- 已知问题：论文自述出现"积极响应"与"占住话轮"两种相反策略，没有单一最优；评分依赖 ASR 转写。

### A3. Full-Duplex-Bench v2（ACL 2026）
- 测什么：实时多轮。自动考官（gpt-realtime 扮演 Examiner）通过 WebRTC 与被测模型对话；四类任务 Daily / Correction / Entity Tracking / Safety；快慢两种节奏。指标：Turn-Taking Fluency（1–5）、Multi-turn Instruction Following（1–5）、任务专项分（1–5）。https://arxiv.org/abs/2510.07838 ；https://arxiv.org/html/2510.07838
- 裁判：gemini-2.5-flash-preview-09-2025 打分；120 个会话做了人评对照。https://arxiv.org/html/2510.07838
- 语言：英文（未见中文）。样本总量：未在抓取摘要中找到。
- 接入：必须实时流式（Node.js WebRTC orchestrator + Python），48 kHz 10 ms 帧。需 OpenAI（Examiner）和 Gemini（裁判）API。https://arxiv.org/html/2510.07838 ；README https://raw.githubusercontent.com/DanielLin94144/Full-Duplex-Bench/main/README.md
- 成绩：论文仅测 GPT-Realtime、Moshi、Freeze-Omni；GPT-Realtime 在 Correction/Entity/Safety 全面最强，所有系统随对话变长而下降。https://arxiv.org/html/2510.07838
- 已知问题：Examiner 本身是 SLM，会引入随机性【推断】；Examiner 与被测模型都用商用 API，成本不低。

### A4. Full-Duplex-Bench-v3（2026-04，arXiv 2604.04847）
- 测什么：真实人类带不流畅（filler、pause、hesitation、false start、self-correction）的语音 + 多步工具调用；四个任务域；100 个场景、12 位说话人，日常内置麦克风录音；21 个场景含 self-correction。https://arxiv.org/html/2604.04847v1
- 语言：英文，含非母语口音（韩、俄背景）。无中文。同上。
- 数据：真实录音；工具为本地确定性 mock API。同上。
- 指标：Tool Selection、Argument Accuracy（GPT-4o 判）、Response Quality（GPT-4o 判）、Pass@1（三项同时满足）、Take-turn、Task Completion Latency、Interrupt 率、Filler 率。同上。
- 接入：必须流式；通过 LiveKit Realtime Voice Agent 框架接入；README 要 OPENAI_API_KEY（评测 LLM judge）等。代码和数据 2026/5/20 公开（数据放在 Google Drive）。https://raw.githubusercontent.com/DanielLin94144/Full-Duplex-Bench/main/v3/README.md ；https://raw.githubusercontent.com/DanielLin94144/Full-Duplex-Bench/main/README.md 。数据具体许可证：未找到（论文页面是 CC BY-SA 4.0，那是论文版权，不等于数据）。
- 最好成绩（论文表 2，2026-04）：GPT-Realtime Pass@1=0.600、Tool Sel 0.876、Arg Acc 0.680、Resp Qual 0.792、Take-turn 96.0%、latency 6.89 s、Interrupt 13.5%；Gemini Live 3.1 latency 4.25 s 最快、Take-turn 78.0%、Pass@1 0.540；Cascaded Take-turn 100%、latency 10.12 s、Pass@1 0.450；Ultravox Pass@1 0.410、Filler 88.0%。https://arxiv.org/html/2604.04847v1
- 已知问题：只有 100 个场景，统计功效有限；mock API 不反映真实网络延迟；GPT-4o 作裁判，且被测的 GPT-Realtime 同厂【推断】；官方榜单页：未找到，只有论文表和 demo 站。

### A5. M3-DuplexBench（NTT，arXiv 2607.29125）
- 测什么：多轮、多语言、多领域；交互时序（smooth turn-taking、pause handling、user backchannel、user barge-in 的 TOR/延迟/stop latency）+ 回复内容（relevance、consistency、QA score）。英语和日语，闲聊（真实）+ 多轮 QA（合成）。https://arxiv.org/abs/2607.29125 ；https://arxiv.org/html/2607.29125
- 样本量（测试集）：Chat En 31 段 1.04 h、Chat Ja 33 段 1.01 h、MT-QA En 49 段 1.02 h、MT-QA Ja 45 段 1.01 h。同上。
- 语言：英、日；没有中文。（论文称日语闲聊用 MagicData 约 10 h；MagicData 公开语料通常为普通话，此处与论文的"Japanese"表述疑似不符，我未能核实，不作结论。）
- 数据：Chat 来自 CANDOR / MagicData 真实对话；MT-QA 以 TopiOCQA 文本经 Gemma 4 31B 改写 + CosyVoice2 合成，按真实对话统计采样 SHIFT 时机。同上。
- 裁判：GPT-5 nano（gpt-5-nano-2025-08-07）评内容。同上。
- 开源：https://github.com/nttcslab-sp/m3-duplexbench ；许可证本次抓取的 README 片段未见（未找到）。
- 成绩（原文）：英文中 Moshi-RL 在 Chat 的 smooth turn-taking TOR 最高、延迟最低；QA score 即使最强也低于 30（部分因 TopiOCQA 知识性问题难，原研究文本 LLM 最好 F1 31.8%）。https://arxiv.org/html/2607.29125
- 已知问题：QA 部分为合成语音；论文自述 stop latency 在部分模型样本<20（标 †）。

### A6. ICASSP 2026 HumDial Challenge / HumDial-FDBench（arXiv 2604.21406）
- 测什么：Interruption（5 个子场景，如 Follow-up Question、Negation、Repetition Request、Topic Switch…）与 Rejection（4 个子场景，如用户 backchannel、旁人说话、噪声、side speech）。数据集 100 小时以上人录双通道语音。https://arxiv.org/html/2604.21406 ；https://arxiv.org/abs/2604.21406
- 语言：**中文 + 英文**。ASR 用 Paraformer（中）/ Parakeet-TDT（英），DeepSeek-V3 做回复语义分类。同上。
- 数据：真人录制，但先由 LLM 写脚本再让人录（两阶段构造），非完全自发。同上。测试集每场景 600 条（Interruption 前几项）。同上。
- 指标：Interruption 分、Rejection 分、延迟（stop / response / first response latency）折算 Delay score，加权为 Final。同上。
- 接入：需要模型实时/准实时对流式输入给出行为（挑战赛形式），具体 harness 需读仓库；数据在 HF ASLP-lab/HumDial-FDBench，代码 Apache 2.0。https://raw.githubusercontent.com/ASLP-lab/HumDial-FDBench/main/README.md 。数据许可证：未找到。
- 成绩（论文表 2，2026-04）：Final 第 1 名 Cookie asr 76.6（Int 79.3 / Rej 72.2 / 延迟 1.260 s）；第 2 Badcat 73.5（Int 89.7，Rej 57.8）；第 3 SenseDialog 71.0；非排名参照：Gemini-2.5 62.3（Int 79.8，Rej 36.5）、Freeze-Omni 43.8、Moshi 34.5（Int 35.4，Rej 22.8）。https://arxiv.org/html/2604.21406 。官方榜单页：仓库称有 public leaderboard，具体页面链接未核实。
- 已知问题（论文自述）：多说话人环境下第三方叠音导致误判；背景瞬态噪声造成误触发/漏检。同上。篇幅仅 5 页，评分细节少【推断】。

### A7. FD-Bench（Peng et al.，Interspeech 2025，arXiv 2507.19040）
- 测什么：用 LLM + TTS + ASR 构造的打断场景，含 MUSAN 背景噪声（持续噪声 / 仅静音段噪声，多 SNR）。指标 SRRate、SIRate、SRIRate、EIRate、NIRate、Interrupt-Response-Delay。293 段模拟对话、约 1,196–1,200 次打断、40+ 小时合成语音。https://arxiv.org/abs/2507.19040 ；https://arxiv.org/html/2507.19040
- 语言：英文（未见中文）。全合成。开源：https://github.com/pengyizhou/FD-Bench 。许可证未核实。
- 结论：Moshi 在打断指标上优于 VAD 类 Freeze-Omni、VITA-1.5；噪声下全体困难。同上。
- 已知问题：全合成；仅测 3 个模型，2025 年的模型。

### A8. Talking Turns（Arora et al.，ICLR 2025，arXiv 2503.01174）
- 测什么：音频基础模型能否理解、预测、执行 turn-taking 事件；用"在人-人对话上训练的监督模型当裁判"评估话轮行为，并用 Switchboard 测试集测理解/预测。https://arxiv.org/abs/2503.01174
- 语言：Switchboard，英文。裁判为监督模型，不是 LLM。接入：对话式用户研究（需要与系统实时对话）。
- 开源：摘要称"将开源评测平台"；实际仓库状态未核实。成绩：论文为定性结论（系统常不知何时开口、打断过激、很少 backchannel）。https://arxiv.org/abs/2503.01174
- 已知问题：2025 年初的系统，已较旧。

### A9. FLEXI（arXiv 2509.22243）
- 测什么：全双工 LLM 与人的语音交互，首个明确加入"紧急场景下打断模型"的基准；六种人机交互场景；指标含 Topic Shift Score（TSS）、Emergency Detection Score（EDS）、延迟。https://arxiv.org/abs/2509.22243
- 语言/样本量/许可证：本次未核出（未披露/未找到）。成绩：论文称开源与商用模型在紧急感知、话轮终止、延迟上有显著差距。

### A10. MTalk-Bench——见 C1。

### A11. Game-Time（Chang, Hu, Lee, Glass；ICASSP 2026，arXiv 2509.26388）
- 测什么：SLM 的时间动态（节奏/速度/同步说话）；基础指令跟随任务 + 带时间约束的高级任务（tempo adherence、synchronized responses）。https://arxiv.org/abs/2509.26388
- 结论：最强模型基础任务好，但几乎所有模型在时间约束下大幅退化。语言、样本量、许可证本次未核出（项目站有 demo/数据，未读）。

### A12. 2026 下半年新基准（主动开口 / 长会话 / 多人 / 噪声旁人）
- **MultiTalkBench**（NeurIPS 2026，arXiv 2609.36903，2026-09-29）：长会话（平均 32.6 分钟，最长 43.6 min）+ 多人（≥3）+ **中英双语**；104 个评测样本，总时长 56.5 h；音频来自 AMI、ICSI、CHiME-6、AISHELL-4、AliMeeting、AISHELL-5、MagicData-RAMC 的**真实**测试集；探针含长程实体追踪、话题连贯、addressee 选择；指标分 General / Multi-Party IQ / Role-conditional / Participation 四组，LLM 裁判（Gemma-4-31B、Qwen3.5-27B 与人评 Spearman ρ≥0.84，Final 0.898）。**内容分是把模型回复离线插入转写后评，不测延迟或打断时机**。论文最好成绩：自家 Moshi-MTB Final 13.15（EN 10.87、ZH 16.27），对 Moshiko-7B 4.66、MiniCPM-o-4.5、Qwen3-Omni 为基线；人类参考 68.74。https://arxiv.org/html/2609.36903 。数据/代码开放（摘要含链接），许可证未核实。
- **Duplex-MPE**（arXiv 2609.31948，2026-09-25，v2 2026-11-02）：2,000 场景、3–4 人 + 1 助手；每个请求配对显式/隐式称呼；模型只收连续音频，无转写、无话轮边界；四个分：fresh response initiation、answer accuracy、silence preservation、stopping。人类话轮用 Qwen3-TTS 合成。测 8 个开源模型，MiniCPM-o 4.5 三项领先。https://arxiv.org/abs/2609.31948 ；https://arxiv.org/html/2609.31948 。语言：未披露（页面未见中文）。
- **MP-Bench**（EMNLP 2026 Findings，arXiv 2609.13076）：把语音 agent 当多方对话参与者，测 turn-taking awareness 与 response appropriateness + 理解 QA；12 个 agent，实时语音 agent 多方理解 ≤22%、话轮预测近随机。https://arxiv.org/abs/2609.13076 。语言/许可证未核出。
- **DuplexAct**（arXiv 2610.17738，2026-10-13）：8 类交互动作、24 个条件，4,691 条测试实例（其中 2,531 条来自真实对话录音），覆盖闲聊/会议/客服/面试；规则判定动作是否在正确时点发生；14 个模型（Moshi、Freeze-Omni、VITA-1.5、Mini-Omni2、Gemini 3.1 Flash Live、GPT-Realtime-2.1、Grok Voice、Qwen3.5-Omni-Flash-Realtime 等）。https://arxiv.org/abs/2610.17738 ；https://arxiv.org/html/2610.17738 。语言未核出；论文标"Under review"。
- **ProVoice-Bench**（Interspeech 2026，arXiv 2604.15037）：主动语音 agent，4 个任务（隐式意图、用户自定义条件、上下文矛盾、声学事件触发），1,182 条合成构造样本，暴露 over-triggering。https://arxiv.org/abs/2604.15037
- **ProactiveAudioBench**（arXiv 2611.41621）：用户指定监听条件（声音/语音/音乐），模型满足条件时主动通知；4 个任务族 22 个子任务、1,999 条请求，23 个模型-接口配置，测通知时机与内容、也测不该说时保持沉默；结论：事件覆盖高≠执行可靠，漏报和多报都多。https://arxiv.org/abs/2611.41621 。
- **InteractionBench**（arXiv 2611.02430）：同一批录音测四件事：交互时序、口述任务准确率、whisper 与音量（副语言可控）、>20 轮的 groundedness；221 条 / 13 场景 / 1,519 次评分运行；被测 GPT-Live、GPT-Realtime、Gemini Live、Moshi、PersonaPlex、Freeze-Omni、级联；托管系统 groundedness 通过 67–88%，开源全双工 14–35%；只有 Gemini Live 在大多数请求下能压低声音（8/10）。https://arxiv.org/abs/2611.02430 。语言/许可证未核出。
- **EchoChain**（arXiv 2604.16456）：打断后的状态更新推理（contextual inertia、interruption amnesia、objective displacement）；评测的实时语音模型无一超过 50% 通过率。https://arxiv.org/abs/2604.16456
- **TurnBench**（SLT 2026，arXiv 2608.25218）：30 小时手标双人对话语料 + end-of-turn/interruption 检测协议，14 个系统，附公开榜单；人类顺利换手时平均提前 151 ms 开口，没有系统能不带过多误报地做到。https://arxiv.org/abs/2608.25218 。（只测话轮检测，不测对话生成。）
- 评测综述：《Evaluating Real-Time Voice Agents》（arXiv 2609.30798）统计 136 篇工作：91 篇评测中仅 13 篇检查外部状态或动作轨迹，21 个 grounded-outcome 基准里仅 5 个用真人语音。https://arxiv.org/abs/2609.30798
- 搜索结果还提到 Instruct-FD（2607.20460）、TurnNat（2607.01345）、Why Full-Duplex Models Collapse in Long Conversations（2610.32349）、RoleBreak（2609.16614）；仅见标题，未读（未核实）。


---

## B. 智能与工具

### B1. VoiceBench（Chen et al.，arXiv 2410.17196）
- 测什么：LLM 语音助手，语音进、文本/语音评答案；覆盖说话人（口音）、环境噪声、内容变化。子集样本量：alpacaeval 199（完整版 636，榜单用完整版）、commoneval 200（真人）、wildvoice 1,000（真人）、openbookqa 455、mmsu 3,074、sd-qa 553（真人）、ifeval 345、advbench 520（安全）、bbh；多数为 Google TTS 合成，少数真人。https://raw.githubusercontent.com/MatthewCYM/VoiceBench/main/README.md ；https://arxiv.org/abs/2410.17196
- 语言：英文为主，无中文。同上。
- 指标/裁判：开放题用 gpt-4o-mini 打分，选择/规则题规则判；输入是整段音频，不要求流式（离线）。同上 README。
- 开源：GitHub + HF（hlt-lab/voicebench）；许可证本次未核出。需 OpenAI API（gpt-4o-mini）。
- 最好成绩（官方榜单页，抓取日期 2026-12，页面自身无日期）：#1 Launa V1 Overall 90.60（闭源）；#2 BR-Voice-Reasoner 90.46（开源）；#3 LFG-3 89.88；Qwen3-Omni-30B-A3B-Thinking 88.80；47 个模型。https://matthewcym.github.io/VoiceBench/
- 已知问题：头部已挤在 88–91，【推断】接近饱和；TTS 合成占大头；榜单含自报提交（README 鼓励提交 issue），Launa V1 注明"authors' updated submission"。

### B2. OpenAudioBench（Baichuan，随 Baichuan-Audio / Baichuan-Omni-1.5 发布）
- 测什么：语音问答智力。子集：Reasoning QA 202、Llama Questions 300、Web Questions 1,000、TriviaQA 1,000、AlpacaEval 199。合计约 2.9k 条。https://huggingface.co/datasets/baichuan-inc/OpenAudioBench ；https://arxiv.org/abs/2502.17239
- 语言：英文（这些源数据集均为英文；HF 页未写语言，此处为推断）。数据为音频，含 TTS 合成还是真人未在 HF 页说明（未披露）。
- 指标：Acc / GPT 打分；离线，需要自己起模型服务。许可证：HF 页 YAML 为空（未披露）。
- 成绩：本次未取得官方榜单（无独立榜单页，未找到）。
- 已知问题【推断】：源题多为公开 QA，有训练污染风险；题目短、偏知识问答，不测对话行为。

### B3. URO-Bench（Yan et al.，arXiv 2502.17810）
- 测什么：S2S 对话系统，basic / pro 两条赛道各 20 个测试集，维度 Understanding / Reasoning / Oral conversation；含多轮、多语言、副语言（emotion、speaker aware、环境声 ClothoEval、音乐 MuChoEval、风格/情绪生成 GenEmotion/GenStyle、唱/朗诵 SRT）。https://arxiv.org/abs/2502.17810 ；https://arxiv.org/html/2502.17810
- 语言：**有中文**。basic 赛道 10 英文 + 10 中文测试集；pro 赛道 11 英文 + 8 中文 + 1 多语言。同上。样本量例：UnderEmotion-en 137 / -zh 79；GenEmotion-en 54 / -zh 43；GenStyle-en 44 / -zh 39；SpeakerAware-zh 49；MLCpro-zh 64。同上。
- 数据：文本题经 GPT-4o 生成或选自现有集，再用 TTS 合成，经 Whisper-large-v3 回检与两轮人审（即合成为主）。同上。
- 指标/裁判：ASR 转写后 GPT-4o mini 评内容；情绪/风格类用 Gemini 2.0 Flash、GPT-4o-Audio-Preview 或 emotion2vec 直接评输出音频；另报 UTMOS、ASR-WER/CER、延迟。同上。
- 开源：https://github.com/Ruiqi-Yan/URO-Bench（README 本次抓取 404，仓库地址取自论文，许可证未核实）。
- 成绩：论文为 2025 年模型（6 个开源 SDM + GPT-4o-Audio-Preview 参考）；结论是开源 SDM 在副语言与音频理解上"subpar"。无持续更新的官方榜单（未找到）。
- 已知问题【推断】：合成输入偏干净；GPT-4o 系裁判对情绪/语气类判断可靠性未见验证数据（原文未给人评一致率，未核实）。

### B4. Big Bench Audio（Artificial Analysis）
- 测什么：语音推理。1,000 条音频题改编自 Big Bench Hard，四类各 250（Formal Fallacies、Navigate、Object Counting、Web of Lies）；音频进、音频出，判对错。https://artificialanalysis.ai/speech-to-speech ；HF 页：License MIT，语言 English。https://huggingface.co/datasets/ArtificialAnalysis/big_bench_audio
- 实际榜单使用 40 题子集计算成本（"fixed 40-question Big Bench Audio subset"，仅用于成本/速度）。https://artificialanalysis.ai/speech-to-speech
- 成绩：AA 发帖称 Qwen Audio 3.0 Realtime Plus 99.2%（此前最佳 Qwen3.5 Omni Plus Realtime 98.7%）（日期约 2026-07，来自 X 帖，未在官方页直接核实）。https://x.com/ArtificialAnlys/status/2082179251407917475 ；2026-06-23 的二手报道称 Step-Audio R1.1 Realtime 97.6%、Grok Voice Think Fast 1.0 97.1%（未核实）。https://alphasignal.ai/news/artificial-analysis-ranks-every-voice-ai-model-into-one-score 。开源全双工模型很低：Nemotron 3 VoiceChat 29.2%、Freeze-Omni 33.9%、PersonaPlex 12.6%、Moshi 1.7%（AA，2026-03-13）。https://artificialanalysis.ai/articles/nemotron-3-voicechat-leader-speech-pareto
- 已知问题：头部 97–99%，已饱和（AA 页面与二手报道一致，见上）；任务是逻辑题，不代表对话智能【推断】。

### B5. Artificial Analysis Speech to Speech 榜（artificialanalysis.ai/speech-to-speech）
- 当前页面（抓取 2026-12-11）：Speech to Speech Index = Speech Reasoning（Big Bench Audio）、Agentic Performance（τ-Voice 2.0）、Arena Preference（人评 Elo 换算）、Task Success Rate 四项等权；Conversational Dynamics 单列，来自 Full Duplex Bench v1 + v1.5 的子集（pause handling、turn taking、user interruption、backchannel）。https://artificialanalysis.ai/speech-to-speech
- 另有 "Speech Agent Arena"：真人完成同一场景（如预约牙医），对两个匿名 S2S 模型做偏好比较，Bradley–Terry Elo，GPT Realtime 1.5 锚定 1000；含 agentic / non-agentic 分栏；同时跑级联系统（Cartesia、Deepgram、ElevenLabs、Inworld 默认栈）。同上。**这是目前唯一见到的公开"人类偏好 + 工具调用"实时语音榜，但仅限接入其托管 API 的模型【推断】**。
- 语言：英文（τ-Voice 2.0 的 50 英文任务/域）。开放自训模型能否上榜：页面未说明接入流程（未披露）。
- 页面数值是图表渲染，文本抓取拿不到当前分数。可核到的历史数字：2026-06-23 指数首发，GPT-Realtime-2 77.2% 居首，Grok Voice Think Fast 1.0 在 agentic 项 52.1%（二手，未核实）；约 2026-07 AA 帖称 Qwen Audio 3.0 Realtime Plus 以 84.1% 居首，τ-Voice 54.6%，Full Duplex Bench 子集 98.4%（此时指数的构成还是三项，与现行四项构成不同）。https://x.com/ArtificialAnlys/status/2082179251407917475 。二手报道称 2026-10 Grok Voice 3.0 以 86.9 居首（未核实）。https://alphasignal.ai/news/artificial-analysis-ranks-every-voice-ai-model-into-one-score
- 已知问题：Conversational Dynamics 子集已达 96–98%，【推断】对头部饱和；指数构成一变历史数字不可比；GPT-Live-1 在 Sierra 默认设置下被额外指令要求"把任务推理和工具调用交给后端模型"（页面注）——即榜单已有委派式系统同台。https://artificialanalysis.ai/speech-to-speech

### B6. τ-Voice（Sierra，arXiv 2603.13686，2026-03-14）与 τ-Voice 2.0
- τ-Voice v1：在 τ²-bench 上扩到全双工语音，3 个域（airline/retail/telecom）共 278 个任务，英文；可控语音用户模拟器（口音、背景噪声、turn-taking），评判是**环境最终状态是否与真值一致**（可验证）。结果：干净条件下语音 agent 31–51%，真实条件（噪声+口音+打断）26–38%，GPT-5（reasoning）文本 85%。https://arxiv.org/html/2603.13686
- τ-Voice 2.0（τ-bench v2.0.0，2026-10 冻结）：用户模拟器 GPT-5.5 + ElevenLabs eleven_v3；每域 50 个英文任务；每通电话上限 2,400 s；pass@1，3 次平均；另有 τ-i18n（6 语言：英、西、葡、印地、**中文**、韩）、τ-Entity/Elicitation、banking_knowledge、post-hoc judges（naturalness、speech fidelity、tool use、interaction）。https://raw.githubusercontent.com/sierra-research/tau2-bench/main/README.md ；https://artificialanalysis.ai/speech-to-speech
- 开源：tau2-bench（GitHub）；需 OPENAI_API_KEY 及各 realtime 厂商 key，自己建模拟器声音（需 ElevenLabs 等）。许可证：README 抓取片段未见（未核实）。接入必须是实时 audio-native provider（OpenAI / Gemini / xAI 等）；自研模型要写 provider adapter（src/tau2/voice/audio_native/README.md，未读）。
- 成绩：τ-bench 官方榜单 taubench.com（未能抓取内容，未核实）。2.0 voice leaderboard 首批 9 个包（冻结自 2026-10-02，PR 合并 2026-10-21）：gpt-live-1 Task completion 79.9%、grok-voice-think-fast-2.0 71.4%、gemini-3.8-live-extended-thinking 68.5%；"Interaction"和"Generation quality"另报。https://github.com/sierra-research/tau2-bench/pull/640 。AA 帖：τ-Voice Plus 54.6%（旧版）。https://x.com/ArtificialAnlys/status/2082179251407917475
- τ-Multilingual（arXiv 2609.35820）：4,500 通全双工电话、5 个配置；Mandarin 相比英文下降 8.4 点，Korean 14.7 点；Mandarin 系统更常抢话（interrupt），两者在工具和实体上都弱。https://arxiv.org/abs/2609.35820
- 已知问题：第三方 Veris 称 τ-Voice 偏不现实（其银行基准上 Sierra 榜 22.7% vs 自家 18.6%，约一半差距来自 caller 行为）——厂商博客，需谨慎。https://veris.ai/blog/tau-voice-is-an-unrealistic-benchmark 。用户模拟器和 judge 依赖商用 API，复现成本高【推断】。τ-Elicitation（arXiv 2609.13602）：200 任务，10 类实体，语音配置的 robust exact success 0.14–0.41，而文本 agent 全过。https://arxiv.org/abs/2609.13602

### B7. 委派 / 异步后台任务类
- **Joi-Bench-Task**（arXiv 2611.12118，2026-11-09）：测全双工语音 agent 的"任务协调"：跟踪正在执行什么、完成了什么、已告知用户什么、还要汇报什么；用户模拟器在工具执行/结果播报的指定时点插入变更或打断。评 5 个商用语音 agent（含 Grok Voice 3.0、Gemini 3.8 Live）：请求变更下最高完成率仅 55%；打断后 5 个里 4 个信息遗漏率≥23%。https://arxiv.org/abs/2611.12118 ；https://arxiv.org/html/2611.12118 。语言、许可证、代码是否开源：未核出。
- **前后端委派架构论文**（arXiv 2609.19334）：双工前端学会输出 delegation token，把流式 ASR 转写转发给文本后端 LLM 做工具调用；单轮工具调用 recall 92–97%，拒绝无关调用 81.2%；换 Qwen3-235B-A22B 后端后在 FDB-v3 上与开源/闭源模型有竞争力，并在 EVA-Bench 上显著超过 GPT-realtime-mini 和 Qwen3-Omni-30B-A3B-Instruct。这是方法论文，不是基准，但同时说明 **FDB-v3 和 EVA-Bench 已被用来评委派架构**。https://arxiv.org/abs/2609.19334
- **EVA-Bench**（Bogavelli et al., 2026）：据 Joi-Bench-Task 引述，测 task completion、faithfulness、speech fidelity、conversational quality（二手引述，未核实原文，未找到 arXiv 链接）。https://arxiv.org/html/2611.12118
- **综述视角**：评测综述（arXiv 2609.30798）统计，只有 13/91 评测检查外部状态或动作轨迹。https://arxiv.org/abs/2609.30798
- 【推断】没有任何一个公开基准同时测"前端继续对话 + 后台长任务进度播报 + 中途改需求 + 中文"；Joi-Bench-Task 最接近但为英文商用 agent 测评、代码状态未知。


---

## C. 听懂非文字信息（副语言 + 声音事件）

### C1. MTalk-Bench（CUHK-SZ / FreedomIntelligence，arXiv 2508.18240）
- 测什么：多轮 S2S 对话，三个维度：Semantic Information、Paralinguistic Information（理解 + 生成）、Ambient Sound（环境声感知、多方交互）。https://raw.githubusercontent.com/FreedomIntelligence/MTalk-Bench/main/README.md ；https://arxiv.org/html/2508.18240
- 语言：英文（MTurk 母语英语者录音，副语言段按标注带情绪录制，再用 Seed-VC 转换声音）。无中文。同上 html。样本总量：本次未核出。
- 数据：真人录音 + 声音转换，非纯 TTS。同上。
- 裁判/指标：两套协议，Arena 式（成对比较，Elo，K=4）与分层 Rubrics（二值标准平均）；人评 + LLM 评委（README 示例：gpt-4o-audio-preview、gemini-2.5-pro）；二协议相关 Spearman ρ=0.838（二手搜索摘要，未在原文核实该数）。需 OpenAI/Google API。
- 开源：GitHub + HF 数据集，"research license"。同上 README。
- 结论（论文）：语义强、副语言与环境声弱。成绩具体数字未抄（原文用图展示）。

### C2. URO-Bench（见 B3）
- 含 UnderEmotion-en/zh（137 / 79）、GenEmotion、GenStyle、SpeakerAware、ClothoEval（环境声，仅英文 265）、MuChoEval（音乐，英文 311）。中文只覆盖情绪/风格/说话人，环境声无中文。合成为主。https://arxiv.org/html/2502.17810

### C3. VocalBench / VocalBench-zh（SJTU，arXiv 2505.15727）
- 测什么：约 24k 实例，英文 + 普通话，4 维度（semantic quality、acoustic performance、conversational abilities、robustness），14 个能力（知识、推理、创作、单/多轮对话、指令跟随、情感共情、安全、code-switch/方言等）；27 个主流模型。https://arxiv.org/abs/2505.15727 ；https://arxiv.org/html/2505.15727
- 数据：以公开文本 QA 改写，CosyVoice 合成语音（说话人 prompt 来自 seed_tts、Common Voice）+ 人工检查——合成为主。同上 html。
- 指标：客观准确率、指令跟随率、拒答率；开放题用 LLM 评；声学用 UTMOS、WER。同上。Mandarin 子集独立仓库 VocalBench-zh（2025-11 加入）。https://raw.githubusercontent.com/SJTU-OmniAgent/VocalBench/main/README.md
- 开源：GitHub，Apache-2.0。同上。
- 成绩：论文观察"LLM 主干是整体表现的主因"，Qwen3-Omni（30B MoE）明显优于 7–8B 稠密模型；"SpeechLLMs 对副语言线索缺乏控制"。https://arxiv.org/html/2505.15727 。官方单一榜首数字：本次未核出。
- 已知问题【推断】：合成输入；情感类仅"共情"一项，无环境声。

### C4. 其他理解类（偏"听"，非对话回应）
| 基准 | 规模/语言 | 要点 | 来源 |
|---|---|---|---|
| MMAU | 10k 音频 QA、27 技能，语音/环境声/音乐 | 多选理解推理；2024-10 时 Gemini Pro v1.5 52.97%（论文原文）；官方榜单页文本抓取仍停留在旧模型 | https://arxiv.org/abs/2410.19168 ；https://mmaubench.github.io/ |
| MMAU-Pro | 5,305 条、49 技能，in-the-wild 音频，含长音频/空间/多音频 | Gemini 2.5 Flash 仅 59.2%（论文，2025-08）；CC BY 4.0（论文页） | https://arxiv.org/abs/2508.13992 ；https://arxiv.org/html/2508.13992 |
| MMAR | 1,000 条，真实网络视频，四层推理（Signal/Perception/Semantic/Cultural）+ CoT | 论文 2025-05：Gemini 2.0 Flash 最强，开源里 Qwen-2.5-Omni 最强；中文未核实 | https://arxiv.org/abs/2505.13032 ；https://arxiv.org/html/2505.13032 |
| MMSU | 5,000 条、47 任务，含 phonetics/prosody/paralinguistics | 测"听懂"而非回应；语言构成未核实（作者为 CUHK） | https://arxiv.org/abs/2506.04779 |
| AIR-Bench | foundation 19 任务约 19k 选择题 + chat 题 | 2024 年，语音/自然声/音乐理解；用 GPT 类裁判评 chat 部分 | https://arxiv.org/abs/2402.07729 |
| SD-Eval | 7,303 句 / 8.76 h，聚合自 8 个公开数据集 | 情绪、口音、年龄、背景声四视角；评回复生成（BLEU/ROUGE/LLM/主观） | https://arxiv.org/abs/2406.13340 |
- 共同问题【推断】：这类题是"回答关于音频的问题"，被测模型只需文本/选项输出；不直接测"在对话里是否因此改变回应"。MMAU/MMAR/AIR-Bench 均为 2024–2025 发布，头部模型已较高但我未取得各自最新官方榜单数字（见"未核实"清单）。

### C5. "对话里是否据副语言做出合适回应"（与我们最相关）
- **ParaS2S / ParaS2SBench**（ICLR 2026，arXiv 2511.08723）：同一内容两种对比说话风格，应得到不同回应；覆盖情绪、讽刺、年龄、性别；合成语音 + 经筛选的 IEMOCAP/MELD 真实语音；评"内容适当 + 风格适当"，自带 PolyTone 训练的自动裁判（声称与人评相关好，防止音频 LLM 裁判的 style hallucination）。结论：现有 S2S 模型对副语言响应并不比级联基线好。语言：英文（中文未见）。许可证：论文 CC BY 4.0（论文页）。https://arxiv.org/abs/2511.08723 ；https://arxiv.org/html/2511.08723
- **StyleTalk**（ACL 2024，arXiv 2402.12786）：同一句话不同说话风格 → 不同回复的 S2S 数据集；ParaS2S 将其归为只评输出文本的一类。https://arxiv.org/abs/2402.12786 。语言/规模本次未核。
- **EChat-eval**（随 OSUM-EChat，arXiv 2508.09600）：每个任务 280 条，约 1/3 真实录音，GPT-4o 评 + emotion2vec-Large 抽取回复语音情绪标签；覆盖情绪、性别、年龄、声音事件（来自搜索摘要，未读原文，未核实）。https://arxiv.org/abs/2508.09600 。OSUM 团队来自 NPU，语言为中文的可能性大，但**未核实**。
- **SpeechParaling-Bench**（arXiv 2604.20842，2026-04）：副语言感知的语音**生成**；100+ 细粒度特征、1,000+ **中英平行**语音 query；三个任务：fine-grained control、intra-utterance variation、context-aware adaptation；用 LALM 与固定基线成对比较（相对偏好，避免绝对打分主观）；发现情境对话失败的 43.3% 源于没听懂用户语音中的副语言线索。https://arxiv.org/abs/2604.20842 ；https://arxiv.org/html/2604.20842 。开源状态：项目页 speechparaling-bench.github.io（未读），许可证未核实。
- **HumDial-EIBench**（arXiv 2604.11594，2026-04）：基于 ICASSP 2026 HumDial 的**真人录制多轮**情商基准；4 个任务：情绪轨迹检测、因果推理（均改多选题，对抗干扰项）、共情回复生成（1–5 分，文本部分由 Qwen3-Omni/Gemini-2.5-Pro 评，语音表现力 D2/D3 靠人评）、声学-语义冲突识别；52 位说话人录制；8 个 ALM（含 Doubao-realtime、GPT-4o-audio、Gemini-2.5-flash 等）；发现文本与声学共情"脱钩"，跨模态冲突时严重偏向文本。https://arxiv.org/abs/2604.11594 ；https://arxiv.org/html/2604.11594 ；代码 https://github.com/ASLP-lab/HumDial-EIBench 。语言：论文未显式写，团队为 NPU ASLP，HumDial 为中英，**中文占比未核实**。
- **ParaIntent**（arXiv 2608.03054，2026-08）：**中文**口语情感对话基准，14 类意图、显式/隐式各半；评 intent fulfillment、response quality、emotional expression；同文提出 ALPO（文本/声学解耦的 RL）。https://arxiv.org/abs/2608.03054 。样本量/许可证/裁判细节本次未核出。
- **Hear2Act**（arXiv 2608.19515，2026-08）：480 个场景；用户需求在文字里不出现、只通过韵律表达；可验证任务成功率。结果：把音频加到转写上，任务成功率只从 14.3% 到 15.1%；先让模型把"是否仍未解决"推断出来写进文本，再用，成功率升到 39.6%（真值状态 40.5%）——"感知-行动鸿沟"。https://arxiv.org/abs/2608.19515 。语言英文（未见中文）。
- **VoiceLongMemEval**（arXiv 2609.00570）：问题答案依赖情绪标签、韵律描述、声音事件这些元数据；对仅读转写的强 LLM 对抗过滤；音频原生模型能抽取这些线索（0.354–0.412 vs 盲答 0.325）。https://arxiv.org/abs/2609.00570 。语言未核；代码"录用后发布"。
- **RW-Voice-EQ**（Hume，arXiv 2607.14846，2026-07）：覆盖 TTS / STS / 语音理解 / ASR；STS 部分考"是否利用语气（vocal affect）、犹豫、紧迫、敌意等"；人评总计 785,679 条 TTS 评分 + 48,053 条 STS 评分；评分者为美英加母语英语者；发现部分 STS agent 仍主要靠转写。https://arxiv.org/abs/2607.14846 ；https://arxiv.org/html/2607.14846 。语言：英文为主（语言切换评测另有母语者筛选）。榜单地址在论文页，具体 URL 未核。
- **InteractionBench**（见 A12）含 whisper 与音量（从音频信号直接评分，客观）。
- **S2S-Arena**（ACL 2026，arXiv 2503.05085）：1,243 条语音样本、100+ 真实任务，四级副语言复杂度；语音原生成对（arena）评测；10 个系统、1,000+ 次比较；学术模型与工业模型差距大。https://arxiv.org/abs/2503.05085 ；https://github.com/FreedomIntelligence/S2S-Arena 。一则二手摘要称 LALM 当裁判与人排序一致度仅约 30%（未核实）。
- **VoxDialogue**（ICLR 2025）：12 个"词之外"声学属性、共 4.5K 多轮样本（搜索摘要；原文 PDF 未解析，未核实）；EMNLP 2025 论文批评其依赖 TTS 合成（二手）。https://openreview.net/forum?id=vbmSSIhKAM
- **ParaPairAudioBench**（arXiv 2606.24648）：5,175 对音频，评"音频 LLM 当裁判"在 Style/Rate/Emphasis/Age/Gender 上的可靠性——LALM 裁判比人低 32 个百分点，并且在"平局应弃权"的情形严重失准。https://arxiv.org/abs/2606.24648 。【推断】：直接影响我们是否能依赖 LLM 裁判评情绪。

### C 组小结（推断）
- 对"听懂"：已有真人/半真人数据的有 MTalk-Bench（英）、HumDial-EIBench（真人录制，中英待核）、Hear2Act（可验证，英）。多数其余为 TTS 合成。
- 对"听懂后回应得当"且是**中文**：URO-Bench zh 子集（小，几十条）、SpeechParaling-Bench（中英平行，约 1,000 query）、ParaIntent（中文，规模未核）、VocalBench-zh（共情项）。尚无大规模、真人录音、中文、含环境声事件的对话回应基准【推断】。

---

## D. 说得像不像人（输出语音）

### D1. EmergentTTS-Eval（Boson AI，NeurIPS 2025 D&B，arXiv 2505.23009）
- 测什么：TTS 在 6 类难点上的表现：emotions、paralinguistics、foreign words、syntactic complexity、complex pronunciation、questions；1,645 条文本样本（LLM 迭代扩写）。https://arxiv.org/abs/2505.23009 （样本数来自搜索摘要，未在原文逐字核对）
- 裁判：Gemini-2.5-Pro 音频裁判，与固定基线 gpt-4o-mini-tts-alloy 成对比较（基线按构造 50%）；同时报 WER。https://raw.githubusercontent.com/boson-ai/EmergentTTS-Eval-public/main/README.md
- 语言：英文为主（README 未见中文项，未找到）。输入是**文本**，所以评的是 TTS 后端，不是对话语音模型；不要求流式。需 Gemini API 作裁判；自研模型需实现 generate_audio_out 接口。同上。
- 成绩（官方 README 榜，Gemini-2.5-Pro 裁判，更新注 2025-08-10）：Gemini-2.5-Flash-Preview-TTS（Zephyr，强提示）Overall win-rate 75.57%、WER 10.39；Emotions win-rate 97.32%；gpt-4o-audio-preview（Ballad）72.67%。同上 README。后来者自报（Fish Audio S2 81.88%、dots.tts 报告）为二手（未核实）。
- 已知问题：头部在 Emotions 类已 95%+（上表），【推断】此类别对头部区分度下降；裁判是单一商用模型，且基线与裁判同属 OpenAI/Google 生态，可能有偏；LALM 裁判在副语言上不可靠（见 C 组 ParaPairAudioBench）。

### D2. 人评榜：TTS Arena V2 / Artificial Analysis Speech Arena / S2S 偏好榜
- **TTS Arena V2**（HF）：盲测成对投票，Elo/Bradley-Terry。二手聚合页（17nas.com）2026-12-02 快照第 1 名 Speech-02-HD 1584（未核实）。https://github.com/huggingface/blog/blob/main/arena-tts.md ；https://17nas.com/tts-leaderboard.php
- **Artificial Analysis Speech Arena（TTS）**：盲测成对，Bradley-Terry；Provider Voice Arena（同性别/口音类别）与 Controlled Voice Arena（统一用同一批克隆声）；已扩展到 9 种非英语语言（含中文，据 AA X 帖，未在方法页核实）。https://artificialanalysis.ai/methodology/text-to-speech ；https://x.com/ArtificialAnlys/status/2102490340678856997 。当前榜首：搜索结果相互矛盾（Qwen-Audio-3.1-TTS-Plus 1355 Elo vs 旧缓存 Sonic 3.6 等），不抄。
- **AA Speech Agent Arena**（2026-08-24 发布）：真人在 15 个 agentic + 20 个非 agentic 场景与两个匿名 S2S 模型各聊一次再投票，Preference Elo + Task Success Rate；付费筛选参与者；场景提示和工具 schema 多数私有。2026-08-24 首发数据：Arena Preference Gemini 3.1 Flash Live Preview（Minimal）1,046 Elo；Task Success Rate Grok Voice Think Fast 2.0 High 94.7%、GPT-Realtime-2.1 High 91.5%；偏好高的模型往往响应快、听感自然、杂音少，但偏好 Elo 与任务成功不一致（Gemini 偏好第一但成功率 74.6%）。https://artificialanalysis.ai/articles/announcing-the-speech-agent-arena 。
- **S2S-Arena**：见 C5。
- 局限【推断】：人评榜只对接得上其 API 的模型；中文 S2S 对话的人评榜我没找到。

### D3. 类人度 / 对话自然度专项
- **SPEARBench**（arXiv 2607.05365，2026-07）：从 Seamless Interaction 语料取两人问答片段，对比人类原回答与流式 S2S 模型回答；指标含响应延迟、打断、语音质量、ASR 鲁棒性、语言/方言一致、情感自然度、人际立场（interpersonal stance）、可解释分布基线；结论：模型可以信号级质量高、ASR 错误低，同时在延迟、重叠、方言保持、情感适应、立场动态上与人类不同。https://arxiv.org/abs/2607.05365 ；https://arxiv.org/html/2607.05365 。语言：以 Seamless Interaction 为准（含方言一致项，具体语种未核实）；代码为匿名链接，许可证未核实。
- **Conversational Speech Naturalness Predictor**（arXiv 2603.01467）：现有单说话人自然度预测器与**对话级**自然度人评相关低甚至为负；提出双声道估计器。https://arxiv.org/abs/2603.01467
- **Human-likeness vs conversational preference**（arXiv 2611.16051，2026-11）：120 个客服回合，6 个商用 TTS × 8 声音；类人度与"想继续聊"排序不同；听者选系统而非演员的比例，类人度试验 19%、对话偏好试验 36%（最受欢迎系统 49%）；三种自动自然度分数中两个反而预测更低类人度，没有一个预测对话偏好；听者偏好更快语速、更少停顿。https://arxiv.org/abs/2611.16051 。
- **DRAMA-Eval**（arXiv 2610.31796，2026-10）：上下文感知、多轮、多说话人语音生成基准，LLM-as-Judge，含客观/局部/全局三层；弱点：长程说话人一致性、隐含指令。https://arxiv.org/abs/2610.31796 。语言/许可证未核。
- **VoiceMOS Challenge 2026**（arXiv 2609.13792）：加入 emotional TTS（QMOS/EMOS）和 accented TTS 轨道。（来自搜索摘要，未读原文）。

### D4. 常用自动指标及局限（事实 + 推断分开）
事实（来源）：
- UTMOS：URO-Bench 用它评 S2S 回复语音质量（"clarity, naturalness, fluency"）。https://arxiv.org/html/2502.17810 ；VocalBench 同。https://arxiv.org/html/2505.15727 
- ASR-WER/CER：URO-Bench 用其衡量语音-文本对齐，并作为语音生成质量的间接指标。https://arxiv.org/html/2502.17810
- emotion2vec 抽回复语音情绪标签（URO-Bench、EChat-eval）。同上；https://arxiv.org/abs/2508.09600 （EChat 部分为搜索摘要）
- UTMOS 局限（搜索摘要，原文已读部分有限）：对话级自然度相关性低甚至为负（arXiv 2603.01467，已读摘要）；类人度研究中 UTMOS/UTMOSv2 越高越不像人（arXiv 2611.16051，已读摘要）；ICLR 2026 SpeechJudge 称表达性子集上 WER 开始失效、UTMOS 的自然度偏好准确率约 54%（搜索摘要，未读原文）；UTMOS 以英文 MOS 数据训练，在声调语言上退化（Picovoice 博客，二手，未核实）。
- SPEARBench 原文：WER 和 UTMOS"有用，但不能抓住交互维度"，可以低 WER 高音质却在错误时点回答、声音平板。https://arxiv.org/html/2607.05365
- LALM 作裁判的局限：ParaPairAudioBench 比人低 32 个百分点；S2S-Arena 引用的先前结论称 LALM 裁判有位置和长度偏置（SpeechParaling-Bench 原文转述）。https://arxiv.org/abs/2606.24648 ；https://arxiv.org/html/2604.20842
- 说话人相似度（speaker similarity，如 WavLM-SV 余弦）：本次调研**未找到**把它用于 S2S 对话模型的基准定义原文（RW-Voice-EQ 评 "speaker identity / identity stability" 用人评，https://arxiv.org/html/2607.14846 ）。
推断：
- UTMOS/WER 可作"没坏"的闸门（防吞字、爆音），不能作"像人"的证据。
- 情感分类一致性（emotion2vec 对回复语音的分类 vs 目标情绪）只测"分类器听得出"，不等于听起来自然；对中文的可靠性我没找到验证。


---

## E. 归纳

### E1. 总表
"流式"= 被测模型是否必须实时流式接入（否 = 离线给整段音频即可）。"开源"= 代码/数据公开情况（许可证未核实处标"?"）。

| 基准 | 维度 | 语言 | 数据 | 流式接入 | 裁判 | 开源 |
|---|---|---|---|---|---|---|
| FDB v1.0 | 双工行为 | 英 | 真实 + 合成 | 否（离线 server-client） | 规则 + GPT-4o | 代码；Candor 需申请 |
| FDB v1.5 | 重叠/旁人/背景声 | 英 | 自建（合成为主，未逐项核） | 否 | GPT-4o（看 ASR 转写） | 是 |
| FDB v2 | 多轮双工 + 纠错/实体/安全 | 英 | 实时对话 | 是（WebRTC） | gemini-2.5-flash | 是 |
| FDB v3 | 工具调用 + 不流畅真人语音 | 英 | 真人录音 100 条 | 是（LiveKit） | GPT-4o + 规则 | 代码+数据（Google Drive） |
| HumDial-FDBench | 打断 / 拒识（旁人、噪声） | **中、英** | 真人录制（脚本化） | 近实时（挑战赛协议） | DeepSeek-V3 + 规则 | 代码 Apache-2.0；数据在 HF |
| M3-DuplexBench | 多轮时序 + 内容 | 英、日 | 真实闲聊 + 合成 QA | 是（带历史） | 规则 + GPT-5 nano | 是（?） |
| MultiTalkBench | 长会话、多人 | **中、英** | 真实会议录音 | 离线（只评内容） | LLM（Gemma-4-31B） | 是（?） |
| Duplex-MPE | 多人、何时开口/沉默 | 未披露 | 合成（Qwen3-TTS） | 是 | 规则 + 评分 | ? |
| MP-Bench | 多方参与者 | 未核出 | ? | ? | ? | ? |
| DuplexAct | 8 类交互动作 | 未核出 | 2,531/4,691 为真实 | 是（含 Simulator） | 规则 + GPT-5.4 | ? |
| ProVoice-Bench / ProactiveAudioBench | 主动开口 | 未核出（英居多） | 合成 / 构造 | 是 / 可模拟 | LLM | ? |
| FD-Bench | 打断 + 噪声 | 英 | 合成 | 是 | 规则 + LLM | 是（?） |
| Talking Turns | 话轮理解/预测/执行 | 英 | Switchboard | 是 | 监督模型 | 部分（?） |
| FLEXI / Game-Time | 紧急打断 / 时间节奏 | 未核出 | ? | 是 / ? | ? | ? |
| InteractionBench | 时序+任务+耳语音量+长程 groundedness | 未核出 | 录制 | 是 | 规则 + 信号 | ? |
| VoiceBench | 智能（语音问答） | 英 | TTS + 部分真人 | 否 | gpt-4o-mini | 是 |
| OpenAudioBench | 智能 | 英 | ? | 否 | GPT 打分 | 是（HF，无许可证声明） |
| URO-Bench | 智能 + 副语言 + 多轮 | **中、英** | 合成为主 | 否 | GPT-4o + emotion2vec + UTMOS | 是（?） |
| Big Bench Audio | 智能（推理） | 英 | 合成 | 否 | 规则 | MIT；已饱和 |
| AA S2S 榜 | 智能+动态+agent+偏好 | 英 | — | 是（API） | 多种 | 榜单，接入受限 |
| τ-Voice 1/2 | 工具调用（可验证） | 英；**τ-i18n 含中文** | 模拟器 | 是（realtime provider） | 环境状态规则 + 少量 LLM | 是（tau2-bench） |
| Joi-Bench-Task | 委派/任务协调 | 未核出 | 模拟 | 是 | ? | ? |
| MTalk-Bench | 语义+副语言+环境声 | 英 | 真人+声音转换 | 否 | 人评 + LLM | 是（research license） |
| VocalBench(-zh) | 综合（含共情、鲁棒） | **中、英** | 合成 | 否 | 规则 + LLM | Apache-2.0 |
| MMAU / MMAU-Pro / MMAR / MMSU / AIR-Bench | 音频理解 | 英为主（未逐项核） | 真实/混合 | 否 | 选择题规则 | 是 |
| SD-Eval | 副语言+环境声回应 | 英 | 公开数据聚合 | 否 | BLEU/LLM/人 | 是 |
| ParaS2SBench | 副语言响应 | 英 | 合成 + IEMOCAP/MELD | 否 | 自训裁判 | 是（?） |
| SpeechParaling-Bench | 副语言生成 | **中英平行** | 合成? | 否 | LALM 成对 | ? |
| HumDial-EIBench | 情商（真人多轮） | 中英待核 | 真人录制 | 否 | 选择题 + LLM + 人评 | GitHub |
| ParaIntent | 情感对话意图 | **中** | ? | 否 | ? | ? |
| Hear2Act / VoiceLongMemEval | 韵律改变决策 / 记住语气 | 英? | 构造 | 否 | 可验证 | ? |
| RW-Voice-EQ | TTS/STS/理解/ASR 人评 | 英为主 | 人评 | 否 | 人评 | 榜单 |
| EmergentTTS-Eval | TTS 表现力 | 英 | 文本 → 合成 | 否 | Gemini-2.5-Pro 成对 | 是 |
| TTS Arena / AA Speech Arena | TTS 人评 | 多语（AA 含中文，未核） | 人投票 | 否 | 人 | 榜单 |
| AA Speech Agent Arena | S2S 偏好 + 任务成功 | 英 | 真人 | 是（API） | 人 | 榜单 |
| SPEARBench | 对话自然度 | ? | 真实对话 prompt | 是 | 多模型指标 | ?（匿名链接） |

### E2. 推荐评测组合【以下为我的推断，不是来源原文】
目标：量出 AmphionLive 三个缺陷是否改善（听不到非语言信息、不够聪明、没"人味"），并覆盖中文。

| 维度 | 主评测（1–2 个） | 理由 | 缺口 |
|---|---|---|---|
| ① 双工行为 | **HumDial-FDBench**（中英、真人、含拒识旁人/噪声）；**FDB v1.5 + v2**（已用的 v1.5 保持可比，v2 测多轮纠错/安全） | HumDial 是唯一同时有中文、旁人/噪声拒识、真人录音、公开数据的；FDB 系列便于与论文和 AA 榜对齐 | 主动开口、多人、长会话：Duplex-MPE、MultiTalkBench（中英）可作辅助；它们较新，复现风险未评估 |
| ② 智能 | **VoiceBench**（或其 MMSU/OBQA 子集）+ **VocalBench-zh / URO-Bench zh**（中文智力） | VoiceBench 是社区通用线但接近饱和；Big Bench Audio 已 97–99% 不再区分 | 没找到大规模、真人录音、中文、对话式智力基准 |
| ③ 副语言/声音事件感知 | **HumDial-EIBench**（真人、选择题客观为主）+ **MTalk-Bench（环境声）** 或 **Hear2Act**（可验证"听到后是否改变行动"） | EIBench 与 HumDial 同源，真人录制，客观题降低裁判噪声；Hear2Act 直接测"感知-行动鸿沟"，对应我们的缺陷(1) | **环境声/笑声等声音事件 × 中文 × 对话回应：没有合适公开基准，需自建**；ParaPairAudioBench 显示 LALM 裁判不可靠，自建时应以选择题/可验证判据为主 |
| ④ 表现力与类人度 | **SPEARBench**（对话级、含情感自然度/延迟/重叠）+ **自建人评 A/B（类人度 与 想继续聊 两问，2611.16051 的做法）**；自动指标仅用 WER + UTMOS 作闸门 | 公开自动指标和人感不一致（见 D4）；AA Speech Agent Arena 是外部人评参照但只对接托管 API | **中文对话语音的类人度公开基准基本没有**（AA Speech Arena 含中文但评的是 TTS 文本朗读）；需自建中文人评 |
| ⑤ 工具调用与委派 | **FDB v3**（真人不流畅语音+工具，已在用）+ **τ-Voice 2.0**（可验证状态；已在用）；**Joi-Bench-Task** 若代码开放则用于测"后台任务进度/改需求/打断后遗漏" | v3/τ-Voice 有可验证判据；委派论文（2609.19334）已用 FDB-v3 评委派架构，可对照 | 公开基准里没有"前端持续对话 + 后端长耗时 agent + 异步回报"的标准评测，Joi-Bench-Task 最近但状态未核，**很可能要自建**，且要有中文 |
| ⑥ 中文 | **τ-Voice 2.0 的 τ-i18n 中文包**（任务完成）+ **HumDial-FDBench 中文部分** + **MultiTalkBench 中文部分** + VocalBench-zh | 这四项覆盖 工具/双工/多人长会话/综合智力 的中文；τ-Multilingual 显示 Mandarin 比英文低 8.4 点且更爱抢话，是现成的诊断点 | 中文副语言回应（SpeechParaling-Bench、ParaIntent 可作起点，规模和开源状态未核）和中文类人度需自建 |

补充建议【推断】：
1. 所有 LLM 裁判评分先做小样本人评校准（ParaPairAudioBench 提示裁判在副语言上不可靠；MultiTalkBench 做了 ρ≥0.84 的校准，值得照做）。
2. 带"外部 API 裁判"的基准（FDB v2/v3、τ-Voice、URO-Bench）要预算 API 费用并固定裁判版本，因为 Gemini/GPT 版本会被下线（EmergentTTS-Eval 已因裁判下线重排榜）。
3. 自建集建议：真人录音、中文、含笑声/叹气/环境声/语气反差（acoustic-semantic conflict，参照 EIBench Task 4），判据尽量可验证（选择题或"后续行动是否改变"，参照 Hear2Act）。

### E3. 没有合适公开基准、需要自建的维度（推断）
1. 中文 + 真人 + 环境声/笑声等声音事件 + 对话式回应。
2. 中文对话语音的类人度（人评协议 + 稳定自动代理指标）。
3. 前端实时对话 + 后端 agent 异步委派的端到端（含中文）。
4. 旁人说话/噪声拒识：HumDial 已覆盖，但其数据是脚本化录制，开放场景覆盖度未知。

### E4. 本次未能核实的条目
- FDB v1.0/v1.5/v2 的官方"最好成绩"和 v2 样本量；FDB v3 数据许可证；HumDial 数据许可证与官方榜单页链接。
- M3-DuplexBench 与 MultiTalkBench、Duplex-MPE、MP-Bench、DuplexAct、ProVoice-Bench、FLEXI、Game-Time 的许可证和（部分）语言；MagicData 被称作 Japanese 的疑点。
- OpenAudioBench 的官方榜单与语言；URO-Bench 仓库 README（抓取 404）、许可证。
- EChat-eval、VoxDialogue、StyleTalk 的详细规模/语言（仅搜索摘要）；MMAU / MMAR / MMSU / AIR-Bench 的当前官方榜首与语言。
- τ-Voice 官方榜单 taubench.com 当前数字；AA 榜单页当前数字（页面图表无法抓取文本）；AA 2026-10 Grok Voice 3.0 86.9 为二手。
- TTS Arena V2 榜首（仅二手聚合）；AA TTS Arena 当前榜首（来源矛盾）。
- MTalk-Bench 的 ρ=0.838 与样本总量；HumDial-EIBench 的中文占比；ParaIntent 规模/裁判；SpeechParaling 许可证；EVA-Bench 原文。
- speaker similarity 在 S2S 对话评测中的标准用法：未找到原始来源。



