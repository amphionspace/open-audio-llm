# B. 闭源 / 商用前沿实时语音交互系统调研

调研日期 2026-12-11。原文缓存在 `/workspace/workspace/mingdong/scratch/fd-survey/txt/b-*.txt`。
标注约定：【一手】官方博客/文档/论文；【搜索摘要】只看到搜索引擎对官方页的转述，未读原文；（二手，未核实）媒体/博客转述。未披露即“未披露”。

## 1. Thinking Machines Lab — interaction models（TML-Interaction-Small）
- 发布：2026-05-11，research preview，博客，无独立论文（引用见下）。【一手】https://thinkingmachines.ai/blog/interaction-models/ （2026-05-11）。博客称“未来数月开有限预览，年内更广发布”；截至本调研日未找到公开 API/价格（未找到）。
- 架构（均出自该博客）：从零训练；276B MoE、12B active；200 ms micro-turn，每步交织“处理 200 ms 输入 + 生成 200 ms 输出”；多流（音频/视频/文本）合成单一交织 token 序列；**encoder-free early fusion**：音频以 dMel 经轻量 embedding 输入，图像 40x40 patch + hMLP，音频输出用 flow head，全部与 transformer 一起从头联训；无 VAD / 对话管理 harness。端到端：是（前台模型直接出音频）。
- 推理工程：streaming sessions（客户端每 200 ms 发一个请求，服务器在 GPU 常驻序列上追加），已上游到 SGLang；MoE 用 gather+gemv；batch-invariant kernel 保证 trainer-sampler bitwise 对齐。
- 后台委派：交互模型遇到需要深度推理时，把“完整对话上下文”（不是独立 query）发给异步 background model；结果流式返回，交互模型“在对用户合适的时刻”织入。两者共享上下文。博客写明承袭 Qwen-omni、KAME、MoshiRAG。
- 能力（博客证据）：无单独对话管理、可主动插话（含视觉线索触发）、同时说话（同传）、时间感知（TimeSpeak 64.7 vs GPT-realtime-2.0 minimal 4.3）、CueSpeak 81.7 vs 2.9、视觉计数 RepCount-A、Charades；边说边搜索/生成 UI。**情绪/语气感知、环境声事件、带表现力输出、多语种/中文、音色定制：博客未专门披露**（未披露）。
- 基准（TML 自报）：FD-bench v1 turn-taking latency 0.40 s（GPT-realtime-2.0 minimal 1.18、Gemini-3.1-flash-live 0.57）；FD-bench v1.5 77.8；FD-bench v3 Pass@1 68.0（开后台 agent）；Audio MultiChallenge 43.4；BigBench Audio 75.7（无后台）/ 96.5（开后台）。
- 短板（博客自述）：长会话上下文管理；需要稳定低延迟网络；更大模型“目前太慢无法服务”；背景 agent 还较初级。
- 相关论文：RUBATO（arXiv 2610.14299，2026-10-09）讨论全双工模型思考流与说话流解耦时钟，非 TML 官方论文。【一手】https://arxiv.org/abs/2610.14299

## 2. OpenAI — GPT-Live-1 / 1.1，gpt-realtime-2 系列
- 时间线：ChatGPT 语音默认模型 GPT-Live-1 / mini 于 2026-07-08 上线（搜索摘要，来自 mindstudio/eesel 等，（二手，未核实））；API 2026-09-10【一手】https://openai.com/index/introducing-gpt-live-1-in-the-api/ ；GPT-Live-1.1 API 2026-11-19、ChatGPT 自 10-15（二手：OpenAI Developer Community 帖/搜索摘要，https://community.openai.com/t/gpt-live-1-1-has-arrived-in-the-api/1418537）。GPT-Live-1 在文档页标记 Deprecated，2027-06-01 下线，迁到 1.1【一手】https://developers.openai.com/api/docs/models/gpt-live-1 。无论文/技术报告（未找到）。
- 架构：参数量、音频表示、双工粒度、输出方式均**未披露**。官方只说“单一模型同时对输入输出音频做推理，避免 STT–LLM–TTS 级联”，原生输出 ASR 转写和回复文本，仍原生支持 turn detection；文档页模态：音频+文本输入输出，**图像/视频不支持**。
- 前台+后台：官方明确“可把推理与工具调用委派给后端文本模型（如 GPT-6 Astra，或第三方模型）”；开发者选后端模型/agent harness；示例接 Codex。协议（搜索摘要自官方 live-delegation 文档）：Live 发 `session.delegation.created` → 应用做事 → 用 `session.commentary.append`（≤500 token，需 delegation_id，模型会“转述”）或 `session.thinking.append`（只补事实上下文）回灌；有自动 acknowledgement，append 到来会取消待发的自动确认。https://developers.openai.com/api/docs/guides/live-delegation 【搜索摘要】。官方还强调“不逐步旁白、静默处理背景噪声与沉默”。
- 能力：打断/背景人声/静默管理（官方）；语调/语速/风格可通过 system prompt 调（官方）；38 voices（二手）/“更多口音方言语言”（官方）；自定义音色需联系销售（官方：“For custom voice access, contact sales”）；演示文案提到“笑、犹豫”能被处理，但**官方未给出情绪感知评测**；SynthID 水印（搜索摘要，2026-07-31 更新）。中文：官方页未单列，未披露。
- 价格：$0.05/分钟（前台语音层），1.1 新增 standby $0.02/分钟（WebRTC，空闲暂停推理）；后端模型与工具另计。
- 基准：官方称 Full-Duplex-Bench 比 GPT-Realtime-2.1 高 30 个百分点；搭 Astra(medium) 在 τ³ 排第一。Artificial Analysis 页：GPT-Live-1 (Astra,medium) S2S Index 83.3，BBA 90.1%，τ-Voice 2.0 74.5%，TTFA 1.34 s，$5.83/h；Sol(low) 82.5。https://artificialanalysis.ai/speech-to-speech （本次抓取，页内写“截至 2026-11”）。Boson 对比表里 FDB v1.5 GPT-Live-1 = 80.1（Boson 自报）。
- 短板：AA 页上 GPT-Live-1 BBA 低于 gpt-realtime-2 High（90.1 vs 96.6），说明依赖后端补智；TTFA 1.3 s 并非最快。官方无第三方短板评述（未找到）。
- gpt-realtime-2 / 2.1：仅在 AA 页和 TML/Boson 表中出现（GPT-Realtime-2 High：BBA 96.6、τ-Voice2 39.8、TTFA 1.14；2.1 High：index 73.4、$10.75/h）。其官方发布页未读（未核实）。

## 3. 阶跃 StepFun — StepAudio 3 Realtime
- 时间：技术报告 arXiv 2609.14005，2026-09-12【一手】https://arxiv.org/html/2609.14005v1 ；有 StepFun 开放平台 API（搜索摘要）。
- 架构（报告）：MoE，约 196B 总参 / 11B active，LM 主干基于 Step 3.7 Flash；音频前端用 **Qwen3-Omni 的 AuT encoder** + adapter（说明输入是连续编码器表示，非离散 token）；全双工：用户音频与模型音频两路都过 encoder 进 decoder；文本 token 走独立输入路径；输出由 “generator” 流式生成语音，带“语境相称的语气和节奏、停顿与犹豫等表现性线索”；音频按 **320 ms block** 组织，每 block 后接一个状态/文本 token；上下文 128K；预训练 1.2T tokens；SFT/中训练包含语音、音乐、环境声、副语言数据。
- 能力：Deep Perception（副语言、声学事件、说话人、音乐的分类数据；MTalk-Bench 的 ambient/paralinguistic 子集有评测）；Seamless Duplex（停顿、backchannel、打断）；**Think-While-Speaking**（说话同时私下推理，Adaptive Thinking 决定何时思考，MTP 加速）；Voice Agent（流式、澄清缺失参数、确认后再执行、异步后端执行，用户可边等边聊）。视觉：未提及。多语种：报告称扩展语言覆盖，具体清单未读到。音色定制：未披露。
- 工具/委派：模型在“直接回答 / 轻量工具（天气、搜索）/ 异步后端执行”三者间路由；私有上下文或多步任务交后端。**注意：是同一个 196B 模型自己决定，后端是任务执行 agent，不一定是更大的模型**。
- 基准（报告自报）：MMSU 90.6；AA Full-Duplex Bench 98.9；τ-Voice 56.0%（Grok Voice Think Fast 2.0 High 56.5）；StepAudioChat 73.0。AA 页：BBA 99.7%，FDB 98.9%，**TTFA 8.83 s**，无 τ-Voice 2.0 和 Index。
- 短板（报告自述）：多轮约束遵循和零售工具任务；Adaptive Thinking 对不同类别效果不均。（对 TTFA 8.83 s 的原因未找到解释，推断：AA 测评时开了思考。）

## 4. Boson AI — Higgs Realtime Duplex（及 Higgs Realtime 1.5）
- 时间：2026-11-05，research preview，API “即将”；无论文。【一手】https://www.boson.ai/blog/higgs-realtime-duplex 。Higgs Realtime / Higgs Avatar 已有 API（官方导航栏）。
- 架构（博客）：前台 45B MoE，在文本预训练模型上续训约 2T tokens（文本+音频+视频）；160 ms chunk；每 chunk 输入 1 个音频 token（6.25 tok/s）、输出 2 个（12.5 tok/s）、每 6 chunk 一帧相机（约十几 token）、2 个脸部 latent；音频+视觉约 2.6K token/分钟；静默也以 chunk 表示；输出由两个 decoder 渲染：**因果 flow-matching 音频 decoder（参考音频 zero-shot 定音色）**、因果 DiT 视频 decoder（参考图 zero-shot 定脸）；音色/脸不烙进模型。端到端：是（前台模型出 latent，decoder 渲染）。
- 后训练：multi-teacher on-policy distillation（GRPO 专家：自然对话、交互行为、动态委派、任务完成）；RSI 自我改进环（模拟器含打断、重叠语音、旁人说话、噪声）。
- 前后台设计：**与 TML 明确不同**：前台自己思考、调工具；仅超出能力才委派给更大后端（含完整共享上下文），异步，期间前台继续聊别的。理由：全委派训练简单，但推理大模型一次可能 10 s+，且每轮都调成本难控。
- 能力：视觉（摄像头/共享屏幕）、渲染自己的脸、判断话是不是对自己说的、backchannel、提前回答、被打断后重规划；情绪感知：博客称“需要情商来读人和情境”，但**无专门评测**。多语种：博客未列（Higgs TTS 页称 100+ 语言，属另一产品）。
- 基准（Boson 自报，对 TML/GPT/Gemini）：BBA 98.9；Audio MultiChallenge 44.9；FDB v1.5 75.5；QIVD 56.0；ProactiveVideoQA 31.9；τ-Voice 69.8；IFEval 94.1。AA 页上的已发布 Higgs Realtime（非 Duplex）：BBA 68.6、FDB 92.8、τ-Voice2 18.6，TTFA 1.47。
- 可用性：research preview；媒体称等候名单（二手，未核实），无公开价格；设计目标是“一小时成本 ≤ 人工一小时的 1/10”。

## 5. 阿里 Qwen — Qwen Audio 3.0/3.1 Realtime、Qwen3.5/3.8-Omni、Qwen Audio Agent
- 时间线：Qwen3.5-Omni 2026-03-26 前后（Alibaba Cloud 发布说明列 qwen3.5-omni-plus-realtime 2026-03-26；二手搜索摘要）；Qwen Audio 3.0 Realtime（Plus/Flash）2026-07（AA 推文 7-28 称“本月初发布”，二手）；qwen-audio-3.1-realtime-plus 2026-09-20（Alibaba Cloud 发布说明，搜索摘要）；Qwen3.8-Omni 报告 2609.25611；Alibaba Cloud S2S 文档（更新 2026-11-23）列 qwen-audio-3.1-live（“边调工具边聊”）、3.1-realtime-plus/flash、qwen3.8-omni-flash-realtime、livetranslate 系列。【一手】https://www.alibabacloud.com/help/en/model-studio/s2s-model
- 论文：Qwen-Audio-3.1-Realtime（arXiv 2609.25176，2026-09-21）；Qwen-Audio-Agent Technical Report（2609.25195）；Qwen3.8-Omni（2609.25611，MoE，1M 上下文，附开源 Qwen-Live-Harness）。【一手】https://arxiv.org/html/2609.25176v1
- 架构（3.1 报告）：**两条 “Audio Encoder + LLM” 路径**：一条 full-duplex 决策模型（预测继续听/开始说/停/恢复），一条 speech-to-text 模型生成回复文本；再由 **context-aware voice renderer**（结合文本、对话历史、voice cues、声学上下文）流式合成语音。参数量、chunk 大小：**未披露**。这与 AmphionLive 的“编码器+文本LLM+文本TTS”最接近，但 renderer 能看到声学上下文。
- 感知非文字信息：后训练约 100 万小时配对音频文本，覆盖情绪与共情、语用意图、声学场景；用 GRPO 训练 emotion/empathy、pragmatic intent、acoustic scene 专家，再 Multi-Teacher OPD 合并；VoiceChat 的“persona 与复合情绪切换”3.0→3.1 3.469→4.106 / 2.929→4.000。
- 全双工：FDB v1.5 背景语音响应率 73%→13%。
- 委派：Qwen Audio Agent（Apache-2.0，GitHub 3.4k star）= 前台 Frontend Agent（对话、选择直接工具或委派）+ Backend Agent（独立上下文）+ Orchestration Runtime（任务状态、权限请求、结果回送时机；区分“语音打断”与“任务取消”、“执行完成”与“结果送达”）；适配 Claude Code/Codex/ACP/A2A；混合路由（直接工具+委派）使平均任务延迟降 26.73%/30.91%（报告自报）。3.1 报告 Voice Harness：混合路由任务成功 91.04%，比纯前台高 18.66 pt，比全委派高 10.45 pt（134 个座舱用例，合成语音，自建评测）。https://github.com/QwenAudio/qwen-audio-agent ；https://arxiv.org/abs/2609.25195
- 多语种：Qwen3.5/3.8-Omni 输入 113 种语言/方言、输出 36 种（Alibaba Cloud 文档）；中文及方言支持强（文档提 8 种中文方言属 Qwen3-Omni）。音色：3.1 Plus 支持 voice cloning（搜索摘要，Alibaba 发布说明）。视觉：Omni 系列支持音视频；Audio Realtime 系列未提。
- 基准（AA 页）：Qwen Audio 3.0 Realtime Plus：Index 75.7，BBA 99.2%，FDB 98.4%，τ-Voice2 54.6%，TTFA 1.54 s（AA 7-28 推文早期报 4.02 s，二手）；Flash：Index 64.8，BBA 96.1%。3.1 尚未上 AA 页。
- 短板：早期 TTFA 慢（AA 推文）；3.1 报告自述评测多为合成语音、模拟工具；τ-Voice 为自己的 S2T 半双工改编。

## 6. Google — Gemini 3.1 Flash Live / 3.8 Live / Gemini 4 Live
- Gemini 3.1 Flash Live：2026-03-26【一手】https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-flash-live/ ：原生音频，音频进音频出（二手：LiveKit 推文“first Gemini 3 native audio model on Live API”），**识别 pitch/pace 等声学细节，更能适应用户的沮丧/困惑**（官方），ComplexFuncBench Audio 90.8%、Audio MultiChallenge 36.1%（thinking）；所有音频带 SynthID。参数量/架构未披露。Search Live 扩到 200+ 国家。
- Gemini 3.8 Live（含 Extended Thinking）：只在 AA 页和阿里文档中出现，官方发布页未读（未找到）。
- Gemini 4 Live：2026-12-02（二手：VentureBeat/MarkTechPost/DeepMind X 推文摘要）：基于 Gemini 3 Pro + Gemini 4 Hydrogen 能力（二手）；音频/图像/视频/文本入，音频/文本出；TTFA 0.39 s；τ-Voice v2 79.6%（high，较 3.8 Live 的 65.1%）；主动视频（看相机/屏幕，仅在有用时插话）；2000+ 表现力声音；企业定制音色需 Tier 3 且需声音所有者口头同意；价格 $3/M 入、$12/M 出 token（VentureBeat，二手，未核实）。AA 页：Gemini 4 Live (High) Index 84.7，BBA 98.3%，FDB 94.5%，τ-Voice2 75.0%，TTFA 0.39 s，$4.15/h。https://venturebeat.com/technology/google-unveils-gemini-4-live-and-live-translate-undercutting-elevenlabs-and-flagship-openai-voice-models-by-3x （二手）。
- 委派设计：Live API 支持（顺序）function calling，工具响应需手动处理（二手，MarkTechPost）；是单一模型内 thinkingLevel 控制，未见“前台+更大后台”官方说法。
- 短板：AA 页上 3.1 Flash Live 的 τ-Voice2 仅 37.7（High）/26.2（minimal），FDB 74.3/72.3（比 OpenAI 低很多）——Gemini 3.x 的打断/轮转弱于同期。Gemini 3.8 Live 的 τ-Voice2 30.1。

## 7. xAI / SpaceXAI — Grok Voice
- Grok Voice 1.0 2026-04-23；Think Fast 2.0 2026-07-29；Grok Voice 3.0 2026-10-14（二手搜索摘要，原文 x.ai 页 403 抓取失败）。API $0.08/分钟，`/v1/realtime` WebSocket，模型 grok-voice-3.0，grok-voice-latest 别名。Think Fast 会边说边推理（二手）；转写比 Deepgram Nova 3 / Scribe v2 好 1.5–2 倍（xAI 自称，二手）。架构、参数量未披露。
- AA 页：Grok Voice 3.0 Index 85.5（页面）/ 86.9（MarkTechPost 报道）——差异未解决；BBA 98.5%，FDB 97.0%，τ-Voice2 71.6%，TTFA 0.81 s，$4.80/h；Arena Elo 1062，Task Success 94.8%。落地：Tesla 车内、Starlink 客服每天约 2 万通、约 70% 无需人工（xAI 称，二手）。
- 公司名：AA 页写 “SpaceXAI”，媒体称 xAI 已更名（二手）。

## 8. ElevenLabs — Eleven Realtime v1 (Mini/Max)
- 2026-10-20（二手：X 推文/新闻摘要）。架构被描述为“级联但端到端调优，文本在每一步保留”（二手，说法有冲突）；OpenAI Realtime 兼容 API；90+ 语言；Max BBA 98.8、FDB 94.1、TTFA 0.57 s；AA 页 Index 80.1，τ-Voice2 47.6，$4.80/h；Mini Index 65.9。
- 价值：这是“工程化级联+强 TTS”依然进入榜单前列的证据（推断）。
- 另：ElevenLabs Agents（含 Scribe v2 Realtime + Gemini 2.5 Flash + Eleven Flash v2）作为级联基线列在 AA 页。

## 9. Phonic（新进入者）
- Phonic 1（约 2026-10/11）、Phonic 1.1（2026-11-23）：AA S2S Index 第一（推文 89.1；页面 90.1），BBA 99.5，τ-Voice2 87.1%（推文，页面 82.8%），TTFA 0.80 s，$4.20/h（$0.07/分钟）。架构未披露。https://phonic.ai/blog/phonic-1-1 （搜索得到，未读全文）
- 注：AA 页 index 与推文数字不一致，说明榜单会重算/更新。

## 6b. Google 补充：Gemini 3.8 Live（官方文档）
- 2026-09（官方文档页写 “September 2026”；二手称 9-15 发布，含 Extended Thinking）。【一手】https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live ；https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/guides/gemini-3-8-live
- 输入：文本/图像/音频（Cloud 文档：音频 16 kHz PCM，视频 1 FPS JPEG），输出文本+音频（24 kHz）；Cloud 版另有 **Live Avatar**（24 FPS 同步视频头像）；2000+ 表现力声音；interleaved reasoning 内置；**默认异步非阻塞函数调用**（NON_BLOCKING）；proactive audio 永久开启（模型自己判断哪些输入无需回应）；输入上下文 131,072 token；价格：音频入 $3.00/M 或 $0.005/分钟，音频出 $12.00/M 或 $0.018/分钟。
- 情感：两份官方文档冲突——Gemini API 页写 “Affective dialogue is removed from the API”；Cloud 页写 3.8 Live “默认启用 affective dialogue，处理用户音频的韵律、声音线索、停顿、语调来调整回复”。以实际 API 行为为准，未核实。
- 参数量、双工粒度：未披露。

## 10. 字节 Seed — Seeduplex / SeedRealtime / 豆包实时语音
- Seeduplex：2026-04-09 在豆包 App 上线，原生全双工；无技术报告（二手，搜索摘要：EastFrontier/PANews）。官方页 research.doubao.com/en/seeduplex（未读到）。TML 博客把 “Seeduplex” 列为全双工例子（一手：TML 博客）。
- SeedRealtime：2026-08-05 部署到豆包，声称音频/视频/文本单架构（二手：https://pondero.ai/news/2026-08-11-bytedance-seedrealtime-full-duplex/ ，页面自己写“无论文、无独立基准，均为厂商自称”）；约 155M 周活（二手）。
- **“SeedDuplex 3.0” 这个名字我没有找到**，只找到 Seeduplex 与 SeedRealtime。火山引擎产品页列有“豆包实时语音模型（Doubao-Seed-RealtimeVoice）”，称端到端、高拟人（搜索摘要）；其 TTS 2.0 / 声音复刻 2.0（2025-10-16）强调情绪演绎与副语言（二手），属 TTS 线而非实时模型。
- 架构、参数量、委派设计：未披露。AA 榜上没有 Seed 系列条目（本次抓取的页面）。

## 11. 其它商用厂商
- **Amazon Nova 2 Sonic**（Bedrock，模型 ID amazon.nova-2-sonic-v1:0）：【一手】https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-conversational-speech.html 双向流式 API，原生 turn-taking、打断、**“根据输入语音韵律动态调整回复语气（adaptive speech response）”**、异步工具（边说边等工具）、音频+文本混合输入、语言：英/法/意/德/西/葡/印地（**无中文**）、polyglot 声音、连接上限 8 分钟。参数量/双工粒度未披露。AA 页：Nova 2.0 Sonic (Mar 2026) BBA 88.1%，TTFA 1.14 s，$4.89/h，无 τ-Voice 2 成绩。
- **Sesame（Maya/Miles）**：无技术报告；CSM-1B 开源（2025-03，Apache-2.0）；生产模型（约 8B）未开源；2026-05-28 iOS 公测（39 国）、2026-10-06 全面开放 iOS/Android，新增 computer use，可编排 Devin/Claude Code/Codex；英语为主；无 API（二手，搜索摘要多源：orcarouter / aiwiki 等，未核实）。AA 榜无条目。
- **Hume（EVI）**：EVI 4-mini（2025-10）为最近版本，需外接 LLM；2026-01-22 Google DeepMind 以 acqui-hire 方式带走创始人 Alan Cowen 及约 7 名工程师并获非独占授权（二手：TechCrunch 经 fullduplex.ai 转述）；fullduplex.ai 称 Octave/EVI API 将于 2026-11-13 终止（单一二手来源，未核实；文章含更正说明）。https://www.fullduplex.ai/blog/v04-hume-ai 。其“27 类情绪/24 类声音爆发”标签体系是 Cowen 论文（2017 PNAS，2019 Am. Psychol.）（同来源）。
- **Kyutai**：没有 “Moshi 2”。2026-04-30 发布 MoshiRAG（异步知识检索，Moshi 继续说话同时后台检索，TriviaQA 22.8%→73.7%，后端可换 Gemma/GPT-4.1/Tavily，开源权重）（二手：alphasignal 摘要；一手博客页文本未抓到：https://kyutai.org/blog/2026-04-30-moshi-rag/）；Unmute（2025-07）是级联方案。NVIDIA PersonaPlex-7B（2026-01，基于 Moshi）开源。TML 博客提到 Moshi、PersonaPlex、Nemotron VoiceChat 为小规模全双工。AA 页：Moshi BBA 4.4%，PersonaPlex 19.1%/FDB 91.0%，Nemotron Voicechat 27.0%。
- **Microsoft**：MAI-Realtime 为未公布的内测模型（2026-08-02 TestingCatalog 发现，二手），据称原生 S2S、17 种语言、2 个声音、边聊边用工具；MAI-Voice-1/2、MAI-Transcribe 为 TTS/ASR 产品（二手）。官方未公告 → 不计入对比。
- **Meta**：仅有 2025-04 全双工演示和 Synchronous LLMs 研究论文（二手）；Muse Voice 被标为非全双工，权重未公布（二手：pasqualepillitteri 比较文）。无 2026 年用户级全双工产品证据。
- **腾讯**：Hy Realtime，2026-11-13（二手：Pandaily/AASTOCKS 摘要，Pandaily 原文未抓到正文），已用于元宝通话与腾讯客服，将开放腾讯云 API；能力：补全半截话的意图、自主判断是否搜索、**唱歌**（与腾讯音乐合作）；**全双工尚非已确认功能**，被列为下一步（与前后台 agent 协同、长期记忆并列）。
- **小米 MiMo-Audio / 月之暗面 Kimi-Audio / MiniMax**：没有找到任何实时全双工产品。MiMo-Audio 是 7B 音频语言模型（开源，非双工）；MiMo-V2-Omni（2026-03-18）多模态但非双工，MiMo-V2.5 的音频编码器由 MiMo-Audio 初始化（二手：搜索摘要）。MiniMax Speech 2.8（2026-01-23）是 TTS，有 sound tags 可笑/呼吸/“嗯”（二手）；Kimi-Audio 本次搜索无结果（未找到）。
- **Ant Group**：Ming-3.0-audio-flash 在 AA 页 BBA 99.8%（榜首）；Realtime-Venus（arXiv 2609.13814，2026-09-12，Ant Venus 团队与清华）：两个独立训练的 9B 前台模型（Omni 与 Audio），继承 MiniCPM-o 4.5 的 Omni-Flow；**1 秒 chunk、三条流（用户/助手/后台）共用时间线**；助手流 = 前台文本 + 对齐的 S3 语音 token（约 25 token/s）+ 隐藏的 delegate 文本；用 `<delegate>`/`<backend>` 控制 token 把任务发给更强后端并异步回灌；`<|listen|>`/`<|speak|>`/`<|turn_eos|>` 控制双工；输入 Whisper-Medium + SigLIP2。FDB v1.5 打断响应 75%。【一手】https://arxiv.org/abs/2609.13814 / https://arxiv.org/html/2609.13814v2 。这与 AmphionLive 最接近，论文可对标（是否开源本次未核实）。
- **NVIDIA**：arXiv 2609.19334（2026-09-16）“A frontend-backend architecture for tool calls in full-duplex speech models”，用 FDB-v3 评测（只读了摘要页头，细节未核实）。

## 12. 基准与榜单口径（读数时注意）
- Artificial Analysis Speech to Speech Index：BBA（语音推理）+ τ-Voice 2.0（agentic，仅全双工模型）+ Arena 偏好 + Task Success Rate 四项等权；模型须四项齐全才有 Index。https://artificialanalysis.ai/speech-to-speech （本次抓取，页内“截至 2026-11”）。Index 会重算：Phonic 1.1 推文 89.1 vs 页面 90.1，Qwen 3.0 Plus 推文 84.1 vs 页面 75.7，Grok Voice 3.0 页面 85.5 vs 报道 86.9。**引用时必须带日期与来源。**
- τ-Voice：Sierra，arXiv 2603.13686（2026-03-14），把 τ²-bench 扩到全双工语音，含口音、噪声和轮转模拟用户；τ³ 加 banking_knowledge；AA 的 τ-Voice 2.0 用 GPT-5.5 低推理 + ElevenLabs eleven_v3 作模拟用户，航空/零售/电信各 50 英文任务。GPT-Live 在 AA 里使用“Sierra 默认”：额外指令让语音模型把推理和工具调用交给后端，且模拟用户开 realtime 生成——**与其他模型口径不同**，不能直接比。
- Full-Duplex-Bench v1/v1.5/v3：v3（arXiv 2604.04847，2026-04）测真实自发语音下的工具调用，仅 100 条录音、12 说话人；在该论文中 Gemini Live 3.1 首次工具调用 2.43 s、完成 3.92 s，比 GPT-Realtime 的 9.20 s 快 2.3 倍。AA 的 “Full Duplex Bench” 是子集，**与 TML/Boson 自报的 FDB v1.5 平均分（77.8/75.5/80.1）不是同一个数**（AA 页 FDB 为 90 多）。
- 早期 AA 对中文无专门榜；AA 评测集为英文，**所有榜单名次不反映中文能力**（推断：本次所有基准均为英文）。

## 13. 总对比表
（“有”=有官方/一手证据；“?”=未披露；“二”=仅二手。情感感知=感知用户情绪/语气；环境声=声音事件/背景；表现力=输出带情感、笑叹、语速语调；委派=前台+异步后端）

| 系统（发布） | 规模/粒度 | 输入表示 → 输出 | 端到端 | 情感感知 | 环境声 | 表现力输出 | 委派/异步工具 | 视觉 | 中文/多语 | 音色定制 | 价格 / 可用性 | 代表基准（口径见上） |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TML-Interaction-Small（2026-05 预览） | 276B MoE/12B act，200 ms | dMel+轻 embedding（无独立编码器）→ flow head 音频 | 是 | ? | ? | ? | 有：后台模型，共享完整上下文 | 有 | ? | ? | 未开放（有限预览待定） | FDB1 延迟 0.40 s；FDB1.5 77.8（自报） |
| GPT-Live-1/1.1（API 2026-09/11） | ?；? | ? | 称单模型 | 无评测证据 | “处理背景噪声”（官方） | prompt 控语气语速 | 有：后端文本模型 + commentary/thinking append | 否（文档不支持） | 多口音语言，中文?；38 声（二） | 联系销售 | $0.05/分钟，standby $0.02 | AA Index 83.3（Astra）；τ-Voice2 74.5；TTFA 1.34 s |
| Gemini 3.8 Live / 4 Live（2026-09 / 12-02） | ? | 16 kHz PCM → 24 kHz 音频；4 Live 含视频 | 称原生音频 | 有（Cloud 文档 affective dialogue；与 API 文档冲突） | ? | 2000+ 声；Avatar | 有：默认异步 NON_BLOCKING；interleaved reasoning | 有（4 Live 主动视频） | 97 语言（二） | 有（Tier 3 + 授权） | 3.8：$0.005/分钟入；4 Live 预览 | 4 Live Index 84.7，τ-Voice2 75.0，TTFA 0.39 s |
| 阶跃 StepAudio 3 Realtime（2026-09） | 196B MoE/11B act，320 ms block | AuT 编码器 → generator 流式语音 | 是 | 有（Deep Perception，MTalk 子集） | 有（声音事件数据） | 有（停顿、犹豫、语气节奏，报告原话） | 有：同一模型路由 直答/轻工具/异步后端 | ? | 扩展语种，清单?；中文强（推断，未核实） | ? | StepFun 开放平台 | FDB 98.9；τ-Voice 56.0；TTFA 8.83 s |
| Boson Higgs Realtime Duplex（2026-11 预览） | 45B MoE，160 ms | 1 音频 token/chunk → 因果 flow-matching 声码 + DiT 脸 | 是 | “需要情商”但无评测 | ? | zero-shot 音色/脸 | 有：自己想+调工具，超出才委派大模型 | 有+渲染人脸 | ? | 有（参考音频） | 预览，API 待发 | 自报 BBA 98.9，τ-Voice 69.8，FDB1.5 75.5 |
| 阿里 Qwen Audio 3.1 Realtime/Live（2026-09） | ? | 双 Audio Encoder+LLM（双工决策 / S2T）→ 上下文感知 voice renderer | 否（模块化，但声学上下文进 renderer） | 有（情绪/共情专家 + OPD） | 有（声学场景专家） | 有（renderer 读对话和声学上下文） | 有：Qwen-Audio-Agent 前台/后端 + 3.1-live 原生委派 | Omni 系列有 | 强（113 输入语种；中文方言） | 有（3.1 Plus cloning，二） | 百炼 API；Agent 运行时 Apache-2.0 | 3.0 Plus Index 75.7，BBA 99.2；3.1 报告 FDB1.5 背景语音响应 13% |
| xAI/SpaceXAI Grok Voice 3.0（2026-10） | ? | ? | 称 S2S | ? | 称噪声下评测（二） | ? | 有工具（细节?） | ? | 24 语言转写（二，Think Fast 2.0） | ? | $0.08/分钟 | Index 85.5；τ-Voice2 71.6；TTFA 0.81 s |
| ElevenLabs Eleven Realtime v1（2026-10） | ? | 级联但联调（二，有冲突） | 否/?（二） | ? | ? | 强 TTS 背景 | 有工具 | ? | 90+ 语言（二） | 有（ElevenLabs 声音库，推断） | OpenAI-Realtime 兼容 API | Index 80.1；τ-Voice2 47.6；TTFA 0.57 s |
| Phonic 1.1（2026-11） | ? | ? | ? | ? | ? | ? | 有 | ? | ? | ? | $0.07/分钟 | Index 90.1（页）/89.1（推文）；τ-Voice2 82.8–87.1；TTFA 0.80 s |
| 字节 Seeduplex/SeedRealtime（2026-04/08） | ? | ? | 称原生 | ? | 区分主说话人与环境说话人（二） | ? | ? | SeedRealtime 有（二） | 中文强（推断：豆包） | ? | 豆包 App；无独立 API 证据 | 无 AA 条目；内部 MOS 指标（二） |
| Amazon Nova 2 Sonic | ? | PCM → PCM | 称原生 | 部分：随输入韵律调整回复 | 抗背景噪声（官方） | 声音 | 有：异步工具 | 否 | 7 语种，无中文 | polyglot 声音 | Bedrock | BBA 88.1；TTFA 1.14 s |
| 腾讯 Hy Realtime（2026-11） | ? | ? | ? | ? | ? | 有（唱歌） | 有（自主搜索）；前后台协同为下一步 | ? | 中文强（推断） | ? | 元宝；腾讯云 API 待发 | 无 |
| Sesame Maya | ~8B（二） | ? | ? | 声称“情感智能”（二） | ? | 有（产品卖点，二） | 有（computer use / 编排 Claude Code 等，二） | ? | 英文 | ? | 免费 App，无 API | 无 |

## 14. 范式归纳：interaction model = 常驻语音前端 + 异步后端
**事实（有来源）**
- 谁提出/形成：
  - TML 2026-05-11 博客把它命名为 interaction model + background model，并说明承袭 Qwen-omni、KAME、MoshiRAG（一手，TML 博客）。
  - Kyutai MoshiRAG（2026-04-30）是“边说边异步检索”的开源先例（二手摘要）。
  - OpenAI GPT-Live（ChatGPT 2026-07-08，API 09-10）：单一全双工前端 + 后端文本模型/agent；协议里有 delegation id 与 commentary/thinking append（一手 + 文档摘要）。
  - 阿里 Qwen-Audio-Agent（2026-09，开源）与 3.1-live：前台 Frontend Agent + Backend Agent + Orchestration Runtime（一手论文/GitHub）；Ant Realtime-Venus（`<delegate>` 控制 token，一手论文）。
  - Boson 明确反对“全部委派”，主张前台自己想+调工具，超出再委派（一手）。
  - StepAudio 3：同一模型自己路由 直答/轻工具/后台；用 Think-While-Speaking 在说话时私下推理（一手）。
  - Google：Live API 默认异步工具调用，interleaved reasoning，未见“前台+更大后台”的官方说法（一手文档）。
  - Amazon Nova 2 Sonic：异步工具处理（一手）。
- 实现差异：
  | 维度 | 取舍点 |
  |---|---|
  | 前台是否自己推理 | TML/OpenAI 偏“前台轻，推理交后端”；Boson/Step/Google 偏“前台自己想”。Boson 给出理由：全委派训练简单但大推理模型一次可 10 s+、成本难控。 |
  | 前台语音路径 | TML 无编码器直接早融合 + flow head；Step 用 AuT 编码器；Boson 用 1 token/chunk 的离散化输入 + 流匹配声码器；Qwen 3.1 与 Venus 采用“文本中间层”+ voice renderer / S3 token，仍保留较多模块化。 |
  | 双工粒度 | 160 ms（Boson）/ 200 ms（TML）/ 320 ms（Step）/ 1 s（Venus）；OpenAI、Google、Qwen 未披露。 |
  | 回灌方式 | OpenAI：后端结果以文本 commentary 回灌，模型转述（≤500 token）；TML：在“对用户合适时机”织入；Qwen：runtime 区分“语音打断”与“任务取消”、“完成”与“送达”。 |
- 与单一端到端大模型的取舍（有证据的部分）：
  - TML 博客论点：交互性应由模型本身获得，harness（VAD 等）会被 bitter lesson 淘汰；代价：276B MoE 才能达到智能，“更大模型太慢无法服务”。
  - Boson：前台 45B 是“智能与成本的折中”。
  - OpenAI AA 结果显示：GPT-Live 的 BBA（90.1）低于 GPT-Realtime-2 High（96.6），但 τ-Voice 2.0 更高（74.5 vs 39.8），说明“前台+强后端”在 agentic 任务上收益明显，纯语音推理上不占优（来源：AA 页，口径不同，见 12 节）。
  - Qwen 3.1 报告自测：混合路由（直接工具+委派）91.04% 比纯前台高 18.66 pt、比全委派高 10.45 pt（自建 134 例，合成语音）。
  - 推断：“后端越强越好”与“前台自己够聪明”并非对立，榜单上最高的几个都在 τ-Voice 70%+（GPT-Live+Astra、Grok 3.0、Gemini 4 Live、Phonic），但机制不尽相同。

## 15. 前沿系统在“听懂非文字信息”和“说得像人”上公开了什么
**听懂非文字信息（均有来源）**
- StepAudio 3：训练数据分层标注词汇、副语言、声学事件、说话人/时序、音乐；以 MTalk-Bench 的 ambient/paralinguistic 子集评测（一手报告）。
- Qwen-Audio-3.1：约 100 万小时配对音频文本含情绪与共情、语用意图、声学场景；GRPO 训练各领域专家，再多教师 OPD 合并；composite-emotion 切换评分 2.929→4.000；安全评测含“拟人化与情感依赖”（一手报告）。
- Gemini 3.1 Flash Live：识别 pitch/pace，更善于适应沮丧/困惑（官方博客，无量化）；Gemini 3.8 Live Cloud 文档：affective dialogue 处理韵律、声音线索、停顿、语调（官方文档，但与 API 文档冲突）。
- Nova 2 Sonic：根据输入语音韵律调整回复（官方文档）。
- TML：无专门的情绪感知披露；其时间感知与“视觉/语音线索触发开口”是另一类非文字信息。
- OpenAI：官方只提背景噪声和静默管理，没有情感评测。
- Hume 是“情绪=韵律”的原创者，但其团队已被 DeepMind 带走、API 据称下线（单一二手来源）。
**说得像人**
- Boson：音色/脸为 zero-shot 参考条件，由因果 flow-matching decoder 渲染，不烙进模型（一手）。
- TML：音频解码为 flow head，与 transformer 联训（一手）。
- Qwen 3.1：context-aware voice renderer，同时输入文本、对话历史、voice cues、声学上下文，且与双工决策联动（一手）。
- StepAudio 3：generator 产生“符合语境的语气与节奏，包含停顿与犹豫”（一手）。
- Gemini：2000+ 表现力声音，自定义音色需授权（官方）；OpenAI：prompt 调语气语速（官方）；MiniMax：sound tags 控笑/呼吸（二手）。
- 笑、叹气等非言语声音：没有任何一家给出“输出侧可控且有评测”的一手证据（OpenAI 演示文案写“Laugh”是输入侧，Gemini 4 与 Hy 的“唱歌”属特殊能力）。（这是我的未找到结论，不等于不存在。）

## 16. 对 2027 H1 开源下一代模型的判断（推断，非事实）
**已成门槛（没有就落后，依据：多家一手披露 + 榜单可见）**
1. 真全双工：打断、backchannel、对旁人说话/背景语音不应答。Qwen 3.1 专项优化“背景语音”，OpenAI/TML/Boson/Step 均以此为卖点。
2. 异步工具/委派 + 播报：Google、Amazon、OpenAI、Qwen、Boson 都已默认。需要有“任务生命周期、结果送达时机、与打断解耦”的协议（Qwen runtime、OpenAI delegation id 可参考）。
3. 英文外至少中英文可用的 τ-Voice 类 agentic 成绩：榜单头部都在 70% 以上（AA 页，口径不同）。
4. 首响应延迟 ≲1 s（AA 页：Gemini 4 Live 0.39、Grok 0.81、Phonic 0.80、GPT-Live 1.34）。
5. 视觉输入正在变成标配（TML、Boson、Gemini 4 Live、Qwen3.8-Omni、Realtime-Venus-Omni）；对只做语音的开源模型至少应有接口规划。
**仍是差异化机会**
- 声音事件与副语言“真的进入决策”：目前只有 Step、Qwen、Gemini 有一手文字，量化评测很少；开源的、能解释的评测（情绪、笑声、环境声）还是空白。
- “说得像人”的输出侧：笑、叹气、语速与情绪随语境变化的可控性与评测，几乎无一手证据；你们的缺陷 (3) 正对应这里。Qwen 3.1 的“上下文感知 renderer”与 Boson 的 zero-shot 声码器是两个可参照的路线。
- 前台自己能想（Think-While-Speaking/Boson 式）与后端委派的路由学习：只有 Step、Boson、Qwen（报告）披露了训练方法（GRPO/OPD/RSI）。
- 中文及方言、长会话上下文管理（TML 自述未解决）、低成本（Boson 的 1/10 人工成本目标）、边缘/小模型。
- 评测口径统一：AA 口径与自报口径差异很大，开源方发布时应同时给两种。
**风险/不确定**
- 几乎所有榜单为英文；中文能力无独立第三方对比（未找到）。
- 参数规模与能力关系：TML 276B、Step 196B、Boson 45B（前台）都很大；你们 1.7B–9B 的前台应靠“强后端 + 路由”补智，而不是追前台参数。这是推断。

## 17. 未能核实 / 未找到清单
- “SeedDuplex 3.0” 名称；Seed 系列架构、参数、委派设计。
- “Qwen-Audio-3.1-RT Plus”：官方文档名为 qwen-audio-3.1-realtime-plus / qwen-audio-3.1-live；参数量、chunk 未披露；3.1 尚无 AA 数。
- GPT-Live 官方发布页（openai.com/index/introducing-gpt-live/）与系统卡、gpt-realtime-2 官方页：抓取 404/403，仅用文档页与二手；GPT-Live 的架构与情感能力未披露。
- Gemini 4 Live 官方博客（404）、Grok Voice 3.0 / Think Fast 2.0 官方页（403）、Eleven Realtime 官方页、Phonic 博客正文、Hy Realtime 原文：仅有二手摘要。
- Hume 的下线日期（单一二手来源）；Microsoft MAI-Realtime（未公布）；Sesame 细节（二手）；Kimi-Audio、小米/MiniMax 实时对话产品：未找到。
- 各榜单数字在页面与推文/报道间存在差异（见 12 节），均未复算。
- 未能找到任何一家输出侧“笑/叹气”的一手评测。
