# G：最终方案的独立评审（评审日 2026-12-11）

> 来源：把 8.4 的最终方案和实现代码交给另一个模型（GPT 6.3 astra）做独立调研和评审，下面是它的原文，没有改动。
> 文中的本地路径（`PLAN.md`、`checks.py`、`web/` 等）在本机 `scratch/fd-review-codex/`，没有进仓库。
> 哪些意见采纳了、哪些没有，见主文档 8.5。

评审日 2026-12-11。对象为本目录 PLAN.md，引用版本及路径缩写见第 8 节。数值均为原作者报告或明确标注的本地 CPU 检查、算术推导。未重新评测任何模型。

## 1. 总评

**判断**：可以保留 80 ms 文本 Thinker 与解耦 Talker 作为基线，不能按当前配方直接开多卡长训。第一，先修波形时钟、双帧 mask 并统一工具结束后的服务状态，并让蒸馏数据按卡分片。第二，用已有 9B 体系做低成本的监督和读出对照，把真人抢话、拒识、语义保持设为选型条件，再决定换塔和扩大底座。第三，分离开口、闭口和让话三个代价，连同线上阈值一起校准，尤其别把其他模型的控制 token 权重直接搬到独立 BCE 头上。证据见下表及第 4 节。

## 2. 发现清单

### 必须改

|问题|证据|判断与建议|把握|
|---|---|---|---|
|“无前瞻”只证到 mel 输入，双帧臂受 padding 污染且不能流式运行|B/features.py:40-49，A/audio/streaming_aut.py:157-166,197-199，checks.txt:5-6|先定 PCM 级延迟契约和尾包规则，再比较 0/1 帧 lag。|高|
|工具写完后两种服务引擎的槽状态不同，yield 负例域也与推理有差异|B/sequence.py:46-55,91-109，R/engine.py:674-679,780-789，R/batched_engine.py:422-427，checks.txt:10|逐槽对拍，工具专用 EOS 单独处理，按实际可停止的回复重建监督。|高|
|两条 Thinker 路径在指定环境都被配置类型挡住，Qwen4 另有确定的输入接口缺失|checks.txt:1-4，web/mimo.html:6-62，web/q4m.html:1607-1623,1681-1701，B/modeling_duplex.py:223-226,306-308|先隔离兼容版本，抽文本塔，检查两类 attention 的 LoRA 注入和离线/缓存前向。暂不把 Qwen4 列为承诺交付。|高|
|多卡 S0 的小时数、数据占比和导出物不可按计划解释|B/train.py:189-203,292-318，B/distill.py:122-189，PLAN.md:45-46|按有效秒数、唯一来源、重复次数分别记账，分片后再定步数。中途候选也要能还原整塔。|高|
|PAD、开闭口、让话和解码阈值混为一套默认值|[Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12），表 5，[AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08），§2，R/decode_presets.py:24-38|先分离三个决策，在固定误触发率和延迟下比较。具体权重是否导致抢话尚未实测。|高|
|S2 没有内容退化退出条件，S0 又只按识别率选前瞻|PLAN.md:35,43,46，[DuplexJev](https://arxiv.org/abs/2610.02638)（2026-10-02），表 3|把真人内容 QA、事件和情绪配对动作带到 S0、S2、S3 每次选模，留出独立人群和来源。|高|
|评测混用中间 ASR、最终系统和服务策略|T/amphionlive.txt:438-441,1023-1026,1207-1211,2226|锁定 checkpoint、prompt、服务模式、裁剪、judge 与重试，按阶段建同口径基线。|高|

### 应该改

|问题|证据|判断与建议|把握|
|---|---|---|---|
|把 8 项平均当成事件增益，用静态结果决定因果塔|[Spark-Audio 1.0](https://arxiv.org/abs/2610.31292)（2026-10-22），表 8、9，T/d-spark.txt:1277-1358|把中英 ASR、事件、场景、人声属性拆开，加入同监督 ASR 塔和原生流式对照。|高|
|蒸馏老师已改窗，冻结卷积与 D2 训练范围不同|[Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12），式 4、附录 C，A/audio/streaming_aut.py:97-155|用原生老师标定改窗损失，加一臂解冻前端或短任务联合训练。|高|
|把拒识和打断困难合并为“听不见”，真人标签来源空缺|T/amphionlive.txt:478-488，[Known in Latent, Lost in Decoding](https://arxiv.org/abs/2612.07578)（2026-12-04），web/gap.txt:38-43|做定向、保持、停止、停止后答对四类独立诊断，保留真实双轨与困难负例。|高|
|假定“有真实录音”等于有足够的可用小时|[DuplexConv](https://huggingface.co/datasets/qualialabsAI/DuplexConv)（访问 2026-12-11），[Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction)（访问 2026-12-11），[MagicData-RAMC](https://arxiv.org/abs/2203.16844)（访问 2026-12-11）|核对用途许可、独立说话人和有效单轨时长。真实源混合增强另记，勿当新录音。|高|
|训练路径可能冻结随机 connector，S2 的 LoRA 能否接入未验证|B/train.py:84-86,137-150|接入前检查加载键清单和数值，冻结基础权重时验证各阶段继承关系。|高|
|Talker 的“有上下文”没有定义条件与可执行标记|[MOSS-TTS-Realtime 模型卡](https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_realtime_model_card.md)（访问 2026-12-11），web/moss.html:3-7,136-155，[SASLM](https://arxiv.org/abs/2604.11424)（2026-06-01），§5.1|先确认标签能被执行、取消和流式解析，再对同一文本交换声学历史做盲评。|中|

### 可以考虑

|问题|证据|判断与建议|把握|
|---|---|---|---|
|没有冻结底座只学轮次动作的廉价对照|[Known in Latent, Lost in Decoding](https://arxiv.org/abs/2612.07578)（2026-12-04），[An LLM Is All You Need](https://arxiv.org/abs/2611.14774)（2026-11-10）|插入一个仅训练读出的基线，先判定收益来自表征还是决策。|中|
|即时开口与复杂任务推理共用一条延迟预算|[Speak Early, Commit Late](https://arxiv.org/abs/2612.12517)（2026-12-08），PLAN.md:26-27|沿用委派接口，比较简短确认后异步执行与即时直答，测取消和重复执行。|中|
|纯文本风格码的表达能力未知|[SASLM](https://arxiv.org/abs/2604.11424)（2026-06-01），T/e-selfaware.txt:382-385|测试小型意图瓶颈，严格限制容量，只在固定文本下有听感增益才继续。|中|

## 3. 对 PLAN 第 5 节的九条判断

1. **判断：部分成立。** [DuplexJev](https://arxiv.org/abs/2610.02638)（2026-10-02） 表 3 的最后层线性探针确为性别 97.5、四情绪 92.5。两个连接器在转写条件蒸馏后性别均 53，答案 CE 后 89.4/87.9，情绪分别 71.8/85.5。性别有同条件损失对照，蒸馏行的情绪列为空。是冻结 Qwen3-ASR-0.6B、Qwen3-32B、整句池化或封闭选项，不能给 Nemotron 3.5、重叠的在线前缀或开放式动作下同一结论（T/d-duplexjev.txt:54-72,161-250）。
2. **判断：部分成立。** [Spark-Audio 1.0](https://arxiv.org/abs/2610.31292)（2026-10-22） 同 Qwen3-4B、冻结两端训 adapter 的 8 项均值 AuT 54.54、Whisper 33.49，相差 21.05。ESC-50 是 31.50 对 25.25（+6.25），NonSpeech7K 是 63.31 对 47.72（+15.59）。还包括年龄、性别与场景，且同表 Spark 的 ESC-50 为 59.50。多语 FLEURS 带星的 AuT 多了一轮联合训练。该表没比 Qwen3-ASR、Nemotron 或严格 80 ms（T/d-spark.txt:1085-1092,1239-1358）。
3. **判断：不成立。** [NemotronLabs VoiceChat](https://arxiv.org/abs/2609.21967)（2026-10-01） 与 [VoiceChat 模型卡](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)（访问 2026-12-11） 能查到 64 GPU 和约 550k h，但卡写的是 Nemotron-Speech-Streaming-En-0.6b，论文写 70 帧左窗、无右看，还有独立工具流与 RNN-T（T/a-vchf.txt:38-39,75-79，T/a-vc.txt:24,51-60,187）。不足以认定与 1.0 完全同款。没报告情绪/事件结果并不能证明扩数据无效，更不能证明该架构上限。
4. **判断：部分成立。** 卷积区间、位置取值范围对，整条链路严格零额外等待不对，96 改了时间分布和老师。第 4.1 节给出可复现反例。
5. **判断：部分成立。** [Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12） 明确是 338+66.4≈404.4 h、30k updates、batch 4。它训练卷积，老师保持原版，目标是恢复双工和通用能力。核心消融在 LLaMA-Omni 2 上。没有数据量饱和曲线或本方案中英、情绪、事件保持的证明（T/a-d2.txt:88-96,167,647-650）。
6. **判断：部分成立。** 第二层 PLE 确实存在，但官方提供独立 ID 通道。按现有调用会触发不合适的反查。能否达到成本与工具目标未核实。见 web/q4c.html:90-105，web/q4m.html:1530-1548,1607-1623,1681-1701 和第 5.3 节。
7. **判断：部分成立。** [Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12） 明确是 RESPONSE/INTERRUPT=20，PAD=0.05，词=1，另有音频 EOS。表 5 在 100 ms 的 LLaMA-Omni 2 上每种只追加 1k 步，及时接话从双 1 的 62.2 升到 100，未列抢话。[BayLing-Duplex](https://arxiv.org/abs/2606.14528)（2026-06-12） 用的是角色/静音 10/0.1，及时接话 88.9%。[AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08） 只确认 PAD 0.05 和说话帧 BCE。没有查到本模型两个 im 标记都乘 20、独立让话再乘 20 的直接消融。未找到不代表没有先例（T/a-d2.txt:170,652-685，T/a-bayling.txt:344，T/amphionlive.txt:320-322）。
8. **判断：部分成立。** 1.0 称 Talker 大多忽略输入隐状态，属于预实验。[Qwen3-Omni](https://arxiv.org/abs/2509.17765)（2025-09-22） 去掉高层文本表示，仍用音视频条件。[SASLM](https://arxiv.org/abs/2604.11424)（2026-06-01） 生加隐状态使 overall 4.17→4.20、WER 3.61→8.29%，VIB+AdaLN 有 4.31、4.74%。[MOSS-TTS-Realtime 模型卡](https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_realtime_model_card.md)（访问 2026-12-11） 支持历史，未证明标签加上一句为最佳。见 T/amphionlive.txt:232-233，T/d-qwen3omni.txt:45-47，T/e-selfaware.txt:382-385。
9. **判断：部分成立。** 0.72/1.04 s 是普通开口和插入打断的构造规则（T/amphionlive.txt:345-347,379）。样本中 reply_decision_frame 减 ceil(user_end_sample/1280) 最常见 9 帧，也有 10、15、88 等，包含工具与异步回复，未分层，不能解释成普遍抖动（checks.txt:11）。[AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08） 更短的 560/560 ms 回放将停止时延从 0.99 降至 0.68 s，早抢从 4.2 升至 9.2%，附和误让从 2/98 变 13/98（T/amphionlive.txt:1226-1240）。真人间隙重采样能改善 CANDOR 仍未核实。

## 4. 代码问题

**复现环境。** 当前目录的 [checks.py](checks.py) 和 [checks.txt](checks.txt) 只验证现有函数与数据语义，未加载模型权重。运行下列命令即可复现。另按委托在 O 运行指定四个 pytest 文件，31 passed，1 warning（PEFT 为 GPT 风格 Conv1D 自动调整 fan_in_fan_out）。均为 CPU，未训练或评测 checkpoint。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/workspace/workspace/mingdong/repo/oal-live-next/src
/workspace/workspace/mingdong/repo/open-audio-llm/.venv/bin/python checks.py
```

### 4.1 从波形到帧

1. **确认有未来样本依赖。** 三层 kernel 3、stride 2、padding 1 卷积的有效区间从 ±1、±3 到 ±7，中心为块内 8i。于第 8i+7 个 mel 已就绪时可出帧，跨块越界部分由 padding 代替。见 H/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py:655-657,715-759，A/audio/streaming_aut.py:107-110,125-142。可 B/features.py:12-16,40-49 的 torch.stft 默认居中，末窗中心距块起点 1120 点，右界到 1319（含），超出 1280 点边界 40 点即 2.5 ms。两条波形仅 sample[1280] 不同，首 8 个 mel 的末个最大绝对差 1.1450（checks.py:20-25，checks.txt:5）。末尾就地截断再 reflect 也不等价。O/tests/test_streaming_aut.py:55-68 从 mel 开始改，另一个波形测试 O/tests/test_duplex_data.py:117-128 主动避开窗边界，均未断言 80 ms 整包立刻可出。**判断**：明确 40 点缓冲或将分析窗固定左移 40 点并重做对齐。不要简单开 center=False 后沿用原索引。用整段和任意切包的 PCM 比出帧时间及数值，覆盖尾包。lag=1 时可吸收这段缓冲，lag=0 无此余量。
2. **确认双帧分块受 batch 影响。** causal 分支只检查块号和左窗，没与 valid key 相交。3 帧独立运行与补零到 4 帧且 length 仍为 3，末帧最大差 0.18079，前两帧约 10⁻⁷（checks.py:26-35，checks.txt:6）。30 s 恰好 375 帧。new_stream 还明确拒绝 chunk>1。见 A/audio/streaming_aut.py:150-166,174-199。**判断**：mask 掉超长 key，约定奇数尾帧 flush，再补两帧 streaming 路径。此 bug 不指向单帧主臂。两帧成组时首帧等 80 ms，第二帧等 0，另加前端和排队，不能与固定每帧延后 1 帧等同。
3. **老师已改变。** 原配置 n_window=50、n_window_infer=800，正常长输入是 8×13=104 个位置一窗，末帧中心在 mel 96，右侧截断。改成 12×8=96 mel 后，位置 0–11 确实都见过，但第 13 个输出消失，卷积左端补零与位置重置每 960 ms 一次，老师 96 个输出只覆盖 7.68 s。见 /workspace/model/Qwen3-Omni-30B-A3B-Instruct/config.json:213-252，H 同文件:715-759，A/audio/streaming_aut.py:97-117,133-155。O/tests/test_streaming_aut.py:28-52 对照模型已设 n_window=48、n_window_infer=4800 且去投影，验证的是改参后的实现。**判断**：保留原 100 离线、96 离线、96 因果三条可分解对照，按真实时间重采样或按区间池化原老师，禁止逐下标硬配 13 Hz 与 12.5 Hz。96 同格老师可用作工程对照。
4. **归一化也有状态。** peak 经 clamp_min(0)，并非单纯历史最大值。全静音时原特征为 −1.5，学生为 −1，响声之后地板只升不降。StreamState 只存 mel 块与 KV，log_mel 不返回更新后的 peak，step 接受预制 mel，且逐步重卷积当前块（B/features.py:27-49，A/audio/streaming_aut.py:83-89,202-218）。非 16 kHz 输入还经过整段 resample_poly（B/distill.py:155-160）。**判断**：固定前端采样率或计入重采样群延迟。跨包保存窗尾、峰值和相位，比较固定地板与运行峰值，在静音起始、突然爆音后轻声、长通话上验收。卷积权重相同不保证输入逐帧相同。
5. **窗口口径。** 每层只看当前与前 95 帧，32 层可传递最多 3040 帧历史，不能称整塔只看 7.68 s。单帧流缓存只需保留每层 95 对 K/V（A/audio/streaming_aut.py:157-166,188-193,210-218）。**判断**：比较重启与连续运行，避免把训练 30 秒裁片外推到长通话。

### 4.2 推理状态和监督

|检查|证据与复现|判断及修正|
|---|---|---|
|正常路径基本一致|逐步比 B/sequence.py:80-109、B/modeling_duplex.py:119-131,219-232 与 R/engine.py:612-630,699-739,789-790。prompt/in 自读且不改 prev，frame/out 右移一次，头尾和首词可在同帧写出，yield 丢当次预测、下一帧用控制嵌入。B/modules.py:91-138、R/model.py:163-178 均有 open 用户残差。|不要给已有 labels 再做 LM shift。closed 由状态和 prev 共同决定，open 也能看到用户。融合历史按槽，音频头按物理帧，工具长串会挤掉融合历史。|
|**工具结束后与单路推理分歧**|R/engine.py:780-789 在 call_after_reply 分支强制写 im_end 且立即 is_open=False。构造 frame(start), out(header…), out(tool_close), out(end), frame(PAD)。B/sequence.py:91-109 在最后一个 out 检查的是 prev=tool_close，下一帧先判 open，之后才关。p001 三个文件九个行组共 68 会话，128 个此类边界全部 open，前一词 ID 248059 为工具闭符（checks.py:36-71，checks.txt:7-10，web/q4tok.html:124-125）。|R/batched_engine.py:229-233,294-299,356-361,422-427 的普通 tool_only 保留 is_open，下一帧先算 closed 再关，与训练一致。单路应为 closed、writing=False。明确以哪个引擎为准并对拍，勿把普通 EOS 一律提前关。|
|**说话范围不等价**|B/sequence.py:46-56 用 reply_decision 至 patch_end 优先、yield 直接覆盖终点，104 行正例即使越界也保留。R/engine.py:674-679 在本次建 reply 之前判旧 reply，排除 speech_pending，还区分有无 Talker。批量版还排除已让过的 rid，可切换独立监听（R/batched_engine.py:265-275）。单个无旧回复的开口帧，训练纳入负例，线上不判。|分开记录决策、首正文、播放开始、已播完和取消，按推理可触发帧重建 risk set。正例越界单列检查，别默默扩域。68 条中未见越界正例，不能保证全集（checks.txt:10）。|
|让话读出|B/modeling_duplex.py:176-187,228-232,315-324 帧丢弃作用于所有帧，写作段额外整段丢，写作帧边际概率 1−0.7×0.5=0.65。eval 对所有 writing 用 null。R/engine.py:338-341,651-654、R/decode_presets.py:24-38 区分版本。|方向一致，但写作段由输入 open 定义，含 yield 嵌入。核对无文字播放尾段、强制开口及工具等待。DuplexStream 明说没有服务策略（B/modeling_duplex.py:265-270），自对拍不能证明复刻 1.0。|
|用户延后|B/data.py:103-118 是 PCM 前置静音并丢末块，B/train.py:260-263 取 config 默认。|与编码后挪一帧不同，尤其会移动块边界。lag=0 应显式贯通配置和回放，冻结同一标签比较，同时报告真正可用上下文。|

### 4.3 损失、读取、分布式训练和导出

- **局部公式没发现算错。** IGNORE 先过滤，再按目标 ID 赋权，CE 分块求和除权重和。让话取有效 scope，BCE 的 mean 除有效帧数，pos_weight 只乘正项，两任务再加权。control_head 是随机 Linear 加常偏置，音频残差末层置零，初始 logit 不恒为 −6.65（B/modeling_duplex.py:84-95,125-174,236-250，B/modules.py:160-171）。**判断**：分开监测正文、PAD、开口、闭口、工具和让话项的梯度及分母。
- **全局目标有差异。** 不同 rank 的分母随长度与事件数而变。两个 rank 损失和分别为 1、0，权重和 1、9，平均局部均值为 0.5，全局应为 0.1。带 `**kwargs` 未消费 num_items_in_batch，Trainer 有自动缩放分支（B/modeling_duplex.py:191-205,234-250，H/trainer.py:635-641,4060-4065,4098-4108,4150-4156）。**判断**：若要全局逐 token 目标，两项分别跨卡和累积窗口汇总分母并补偿 DDP 平均。若目标是等 batch 权重则明确写下。加一次单卡拼接与分卡等效检查。
- **S0 多卡未分片。** StageTrainer 覆写 loader，返回普通 shuffle DataLoader，S0 不传 sampler，绕开默认 accelerator.prepare(DataLoader)。每进程遍历整个集，同 seed 还有同序风险。S3 训练手动传 rank/world，验证 sampler 没传（B/train.py:189-203,267-285,300-311，B/data.py:210-229，H/trainer.py:1117,2375,2466-2487）。**判断**：S0 只分片一次，打印各 rank 样本 ID 交集、全局唯一小时与曝光小时。验证也按样本去重。未实跑 DDP，不能断言每步必重复。
- **配比和时长不受保证。** S0 是 manifest 拼接，按行均匀，seed 只看 index，每轮裁同一处，短于 1 s 补静音后向下取整到 0.96 s，补入帧也算有效，多声道默认平均。S3 只按正权过滤，未用权值大小，按帧预算不计 prompt/out，超预算单例仍可进入（B/distill.py:122-189，B/data.py:47-61,80-90,210-228）。**判断**：按实际保留秒数调混合和停训，保留短事件原长度，显式选轨，按 epoch 更新 crop，记录槽总长。若采用权重采样需说明其语义。各 rank 同时写同名 index_cache 还可能读半份 JSON，预建一次即可。
- **蒸馏与导出核心算式通过静态核对。** 最终输出经 ln_post，抽层在之前，每个额外层默认再加 0.5 倍，L1 按元素平均，余弦先按帧求再取负 log-sigmoid，空白同权；训练范围与 LoRA 合并见 B/distill.py:32-72,96-111，A/audio/streaming_aut.py:187-193,224-248。**判断**：加两层会改变总梯度尺度，应报告每项量级并做等尺度消融。未发现普通未分片 LoRA 合并公式错误。
- **权重交接可静默失败。** B/train.py:96-113,137-150,217-231,292-318 允许缺 tower 路径，S0 两塔会分别随机初始化。init_from 过滤后只查 unexpected，不查缺失，空映射可通过，默认 connector_lr=0 可能冻结随机连接器。中间 trained.safetensors 仅可训参数，最终 audio_tower.safetensors 才是合并整塔，窗口和分块不在 tensor 里。**判断**：校验基础权重身份、必需键和配置，导出每个候选时用同一输入比合并前后输出，勿把中间件作整塔。真实 S1/S2 交接、分片导出未核实。

## 5. 我会怎么做

### 5.1 先确定最小必要改动

|可选路线|一手证据|判断、代价与去留条件|
|---|---|---|
|文本 LLM + 连续特征 + 解耦 TTS|[AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08） 证明能做实时委派和工具调用。[An LLM Is All You Need](https://arxiv.org/abs/2611.14774)（2026-11-10） 在 80 ms 上冻结通用多模态 LLM，只训约 97M，离散控制加状态约束，作者报约 30 GPU-hours（web/word.txt:34-45）。|先固定 9B、TTS、麦克风链路。做已有表示只换监督或决策头的低成本下限，再换编码器。30 GPU-hours 不可外推到本任务、语言和吞吐。代价是语音表达需独立训练，且词时钟约束中英输出速率。|
|半双工 omni 改全双工|[Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12） 的 Qwen3-Omni-D2 在 80 ms 的 VoiceBench 70.1，接话/打断 521/403 ms，但停顿处理成功 21.3%，到 1040 ms 块才 61.6%（T/a-d2.txt:575-578,689）。|值得做强对照，可复用语义对齐和 Talker。先比较相同语音 QA 与停顿协议，勿把不同端点的 ms 当播放延迟。若收益集中在 QA 且仍频繁抢话，保留为教师。代码权重可用性及一周内重建未核实。|
|端到端音频 LLM|[Moshi](https://arxiv.org/abs/2410.00037)（2024-10-02） §3 用并行语音流、时间对齐文本，先说话人分离模拟多流，再用 Fisher 学双工并用脚本交互调优（T/a-moshi.txt:62,100）。[BayLing-Duplex](https://arxiv.org/abs/2606.14528)（2026-06-12） 将角色控制、语音与文本放进一个自回归序列。|适合测试自声反馈、短附和和节律，训练要有助手声轨或 codec 标记，还要重做文本工具接口。对只有用户音频的 Compact，直接转换成本高。以成对听感而非架构名决定是否投入。|
|现成双工继续训练|[VoiceChat 模型卡](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)（访问 2026-12-11） 指向公开 [NeMo 分支](https://github.com/NVIDIA-NeMo/Speech/tree/nemotron-labs-voicechat)（访问 2026-12-11），语音编码器来自英语模型。[Known in Latent, Lost in Decoding](https://arxiv.org/abs/2612.07578)（2026-12-04） 在四种冻结底座上读当前状态和变化，分别修正说与听的动作，按折留出做校准（web/gap.txt:38-43,112,142）。|最先用公开 1.0 推理侧冻结特征做读出试验，不依赖未公开训练代码。VoiceChat 可作英语基线，移植中文、Compact 工具协议和双流解码有成本。BRIDGE 的四个模型不含 1.0，先验证能否迁移。|

**判断**：2026 下半年最能改变顺序的是小参数适配、冻结状态双门和 D2 的停顿代价。优先跑一个统一硬件与延迟口径的最小双工试验，哪一臂在相同抢话上限下仍提升有效答复和真实拒识，再给它完整预算。PLAN.md:84 没有实测吞吐、可用卡时段、端点 P95 或数据就绪依赖，周数未核实。

### 5.2 编码器与 S0

|候选|事实|判断|
|---|---|---|
|Omni AuT|[StepAudio 3 Realtime](https://arxiv.org/abs/2609.14005)（2026-09-12） 明言前端使用 Qwen3-Omni AuT（T/b-step3.txt:43）。[Spark-Audio 1.0](https://arxiv.org/abs/2610.31292)（2026-10-22） 表 8 同 adapter 条件下中文平均错误率 Spark 8.93、AuT 10.47、Whisper 32.35。|主候选合理。StepAudio 3 选用说明可集成，不能证明严格因果后最优。保留原版用作测量上限的参照。|
|Qwen3-ASR|[Qwen3-ASR](https://arxiv.org/abs/2601.21337)（2026-01-30） 也使用 AuT，动态 1–8 s，流式结果有 2 s 设置（T/d-qwen3asr.txt:42,873）。[DuplexJev](https://arxiv.org/abs/2610.02638)（2026-10-02） 用 0.6B。|优先做 1.7B 同时钟对照，0.6B 加做成本下限。不得将 0.6B 的探针移植成另一尺寸的分数。两种 AuT 不宜当完全独立架构。|
|Voxtral Realtime|[Voxtral Realtime](https://arxiv.org/abs/2602.11298)（2026-04-06） 原生因果卷积与注意力，塔 50 Hz，adapter 每 4 帧合成 12.5 Hz，维护两套缓存（T/d-voxtralrt.txt:79-82,138）。|最有价值的免改窗对照，复用或重训 4:1 池化。因果编码器不保证零识别延迟，且高频塔算力和中文事件能力需实测。|
|Whisper 系|[WhisperRT](https://arxiv.org/abs/2508.12301)（2026-04-05） 通过因果化及延迟对齐生成转写（T/g1-careless.txt:29-34）。[Spark-Audio 1.0](https://arxiv.org/abs/2610.31292)（2026-10-22） 里 large-v3 在事件上仍有信号。|可作多语工程基线。即使能流式 ASR，也需重新证明事件与情感。|
|Spark-Audio、Step-Audio 2|[Spark-Audio 1.0](https://arxiv.org/abs/2610.31292)（2026-10-22） 支持同权重流式/非流式，架构沿 Whisper large-v3（T/d-spark.txt:48-51）。[Step-Audio 2](https://arxiv.org/abs/2507.16632)（2025-08-27） 编码器 25 Hz、冻结，预训含事件及说话人属性（T/d-stepaudio2.txt:84-85）。|优先核实 Spark 独立权重与可用最小块，未核实到可直接替换的 80 ms 版本。Step 2 可两帧合并，但 25 Hz 不证明因果性。|
|2026 流式通用理解|[Audio Interaction Model](https://arxiv.org/abs/2606.05121)（2026-08-21） 的 SoundFlow 以异步 FIFO 解开生成与持续编码，基于 Qwen2.5-Omni（T/f-aim.txt:61,107）。[Spark-Audio 1.0](https://arxiv.org/abs/2610.31292)（2026-10-22） 与 [StepAudio 3 Realtime](https://arxiv.org/abs/2609.14005)（2026-09-12） 提供另外两种系统证据。|区别可流式接收的系统、块流式编码器和逐帧因果塔。本轮未核实到新开源塔在同预算、中文、80 ms 和事件三项同时胜出。|

**判断**：不能给出“因果后保留 X%”。[Where Does the Sound Go?](https://arxiv.org/abs/2609.05871)（2026-09-05） 在其设置中发现仅替换前端不足，[Heard but Not Heeded](https://arxiv.org/abs/2609.00727)（2026-09-01） 的七类 LOSO 探针在编码器后段达到峰值（T/d-wheresound.txt:50-56，T/e-heard.txt:123）。反面证据是 [How Much Prosody Does Your ASR Encoder Already Know](https://arxiv.org/abs/2611.02602)（2026-11-02），流式 Zipformer 的韵律重建中层 R² 0.53/0.48，末层 0.20/0.09，末层仍可用于轮次判断（web/pros.txt:28-32,507-522）。这说明 ASR 末层可能丢失任务之外的细节。PLAN.md:47-54 的四条音频只给相似度，没提供抽样、静音筛选、参考时间轴和方差，原数未复现。

**判断，最低成本的区分实验**：在同说话人隔离的开发集上冻结各塔，比较中层、末层、连接器后、最终动作四处。匹配参数预算与上下文，测事件 mAP、按事件起点的检出延迟与误报/小时、情绪 UAR、相同台词不同语气的配对动作准确率、中文 CER 和英文 WER。按 0.32/0.96/整句前缀分列，加无声、乱序音频、只给文字的反事实。报告离线→改块→因果→蒸馏后各指标的绝对变化与按说话人 bootstrap 区间。不要以余弦代替动作。只有中层好才试可学习层混合，额外显存与读带宽换取避免重训全塔。

**判断，蒸馏路线**：

1. 先用相同 96 格点对齐作为便宜基线。L1 希望匹配尺度，余弦希望匹配方向，式 4 实现一致。老师有未来且整段峰值，未来才能识别的词和事件不一定可由当前帧推出。按窗首尾、起声后、静音分开看损失。再比较老师限制未来、同因果特征输入两塔，以及在相同延迟预算下稍后输出对齐早一帧老师。一次只动一个变量。
2. [Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12） 表 6 是前端全训 5e−5、注意力全训 2e−6、MLP/**projector** LoRA r32 1e−4，常数学习率，每个块长各训（T/a-d2.txt:1083-1105）。当前只训注意力与 FFN LoRA，去 projector、冻卷积和 LN 是新假设。先训后 16 层可省反传，若改窗前后浅层差显著，再解冻前端；对 24/28 层按尺度匹配，不把高余弦当已恢复。
3. 更强的替代是把小批有标签 ASR、事件多标签和情绪任务与特征蒸馏混训，或直接小规模做 S1+S2，不训 S0 作为消融。[Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12） 表 4 的监督版 VoiceBench 35.4 高于蒸馏 34.7，但中断后质量 3.09 低于 3.33，停顿成功 61.6 低于 74.5，跳过 S0 的 VoiceBench 30.9（T/a-d2.txt:612-650）。尚无证据一种方法全胜。
4. 先比较 0、约 400–500 和 1,500 有效小时。若剩余差距集中于不能预知的帧，先比较 0/80 ms 前瞻和任务监督，仍有持续收益才到 3k/5k。按 O/examples/configs/train/duplex-distill.yaml:8-32 的 4 卡、每卡 8、30k 步，若每条都满 30 s，上限为 8,000 曝光小时，非 5,000 唯一小时。总步数不能替代数据计量。

### 5.3 Thinker 先过接口和资源关

- [MiMo 9B 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/blob/main/config.json)（访问 2026-12-11） 最外层是 qwen3_5，内部 qwen3_5_text，[Qwen4 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)（访问 2026-12-11） 是 qwen4_moe 和 qwen4_moe_text。指定环境 4.57.6 对三个受测类型均不识别（web/mimo.html:6-62，web/q4c.html:7-20,77-105，checks.txt:1-4）。**判断**：本机失败已可用 AutoConfig 重现，无需加载大权重。先验证正确文本类、键前缀、lm_head、tokenizer、chat template，再谈 LoRA。Qwen3.8-27B 的本地兼容性也未核实。若依赖暂时不能替换，可用受支持的 Qwen3-4B 做工程验证，但 Compact 要重分词、重排时钟，不能直接换 ID。
- [Transformers Qwen4 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)（访问 2026-12-11） 第二层通过 2/3-gram 历史哈希取表，有 EOS 分界、缓存及门控卷积。只给 inputs_embeds 时 reverse_embedding 作精确相等比较，广播形状 B×L×248320×2048。即便一个位置也约 485 MiB 布尔临时量（按 eager 每元素 1 byte 推算）。任意连续音频或已经叠加残差的文字通常匹配不到原行，随后 reshape 可能报错（web/q4m.html:793-904,921-974,1530-1548,1607-1657,1681-1701）。多模态模型自己保留替换前的 ID（web/q4m.html:2335-2356,2399）。
- **判断**：训练、prefill、逐槽 decode 始终显式传 ple_input_ids 与 inputs_embeds。文字用本槽输入 ID，不能偷用 label。音频、yield 分别用稳定且不与 EOS 混淆的占位 ID，attention_mask 只遮真 padding。对照为音频位和受其覆盖的混合 n-gram 暂关 PLE 残差，仍推进缓存。248044 既是 Compact 静默又是该配置 eos，直接套用会重复切断历史（web/q4c.html:13，web/q4m.html:828-871，B/train.py:119-124）。比纯文本一致性、连续闭槽后头两个文本 token、yield 与工具跨界、整段/增量一致性。占位/屏蔽优劣未核实。tokenizer 几个特殊 ID 一致也不足以证明整套兼容，需比较普通词、控制词和完整工具串 round-trip。
- [Hugging Face Qwen4 技术说明](https://github.com/huggingface/blog/blob/main/qwen4.md)（访问 2026-12-11） 给出约 35B 主体、3.8B 激活、20.5B PLE（web/q4blog.html:21-40）。[Qwen4 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)（访问 2026-12-11） 为 40 层中 10 层 full attention。**判断**：只算 BF16，35B≈65.2 GiB，PLE≈38.2 GiB，合计约 103.4 GiB。按 PLAN 的 56.8B 算约 105.8 GiB，精确总量和 MTP 是否计入未核实。9B 约 16.8 GiB，27B 约 50.3 GiB。DDP 复制不解决单卡装载，LoRA 只省训练状态。先试冻结表放主存只取行或分片装载，测跨设备读及通信 P95、峰值内存、有效吞吐与每 80 ms 超期率。训练还要激活、词表投影、优化器和缓存。即使大部分层有界，剩余 attention 与 MoE 路由仍有成本。不能按激活参数直接排序。
- B/train.py:77-85 默认匹配 q/k/v/o 和普通 MLP。[Transformers Qwen3.5](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)（访问 2026-12-11） 和 [Transformers Qwen4 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)（访问 2026-12-11） 线性注意力实际含 in_proj_qkv、in_proj_z、in_proj_b/a、out_proj，Qwen4 路由专家是打包 Parameter（web/q35.html:588-596，web/q4m.html:497-504,653-673,1410-1419）。**判断**：显式限定 text 子树，分别统计全注意力、线性层、共享 MLP 和专家实际可训数，先冻路由与专家。按实际 rank 和目标维度用 r×(in+out) 求和，FP32 参数、梯度、两份 Adam 矩每百万可训参数约 16 MB，另计激活。只看 r64/α32 无法报价。
- [Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)（访问 2026-12-11） 支持 reasoning_effort=off，默认 high（T/q-qwen4-card.txt:85-92）。**判断**：强制空 think 头、官方 off 模板、短确认后委派三者各测同一组中文口语槽位、参数修正和取消；报告首个可播字、首次完整可执行工具 JSON、参数准确率、重复执行、端到端成功。非思考模式达到哪个分数未核实。不能用默认榜单替代。先做小 S3 再挑唯一赢家，避免 S1/S2 的离线优胜者不满足并发。

### 5.4 数据、S2 与真实双轨

**事实**：[EmiliaDuplex-Compact](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex-Compact)（访问 2026-12-11） 是用户单声道，提供 timeline、训练掩码和过滤条件，卡建议在线增强（web/card.html:34-37,78-87）。[DuplexConv](https://huggingface.co/datasets/qualialabsAI/DuplexConv)（访问 2026-12-11） 和 [Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction)（访问 2026-12-11） 标 CC BY-NC 4.0，前者约 2,000 h、多方多通道，后者 4,000+ h 交互；[MagicData-RAMC](https://arxiv.org/abs/2203.16844)（访问 2026-12-11） 约 180 h（T/f-duplexconvhf.txt:3-14，T/f-seamhf.txt:2-45，T/f-ramc.txt:14）。[FSD50K](https://arxiv.org/abs/2010.00475)（访问 2026-12-11） 约 5.1 万片段、200 类、100 多小时；[MUSAN](https://arxiv.org/abs/1510.08484)（访问 2026-12-11） 含音乐、语音、噪声三类（web/fsd.txt:14，web/mus.txt:14）。

**判断**：S0 遵守不用 EmiliaDuplex 的约束。真实语音加真实事件的混录属于增强，指标与自然共现分开。PLAN.md:45 的比例和为 100%，没有实验说明为何音乐 6%、真实重叠却未单列。按 5k h 需要 RAMC 250 h、事件 600 h、音乐 300 h，RAMC 全量用完也要重复，不能按磁盘源时长承诺。DNS5 可用事件子集、MUSAN 音乐净时长、各源交集未核实。先按 70% 语音、20% 事件与场景、10% 真实源叠加做开发对照，语音中强制分层近讲、远场、同声、真实双轨；这是启动建议。用留出通话的错误分布修订，若音乐不在产品目标中降低比例。划分时锁定原会话、亲本及派生样本、说话人和源视频，核清授权后才纳入相应用途。

**判断，S2 起量与标签**：以下是成本可控的首轮预算，非文献给出的样本复杂度。先跑 10%、30%、全量学习曲线，对内容与声学联合选点。

|任务|可核实的来源|判断，首轮做法|
|---|---|---|
|同词不同情绪、声音属性|[DuplexJev](https://arxiv.org/abs/2610.02638)（2026-10-02） 用 ESD 中英和 CREMA-D 英文四类约 26k，性别来自 AISHELL-1、LibriSpeech 约 32k，每条等分转写、续写、问答，测试人隔离（T/d-duplexjev.txt:69-72）。|先复现 2–3 万级情绪条件。年龄用有显式授权标签的粗分档，性别仅作为表征诊断，拒绝从音色推断真实身份。允许不确定，分别评表演、自然、跨语种。|
|声音事件与非词发声|[FSD50K](https://arxiv.org/abs/2010.00475)（访问 2026-12-11） 的片段级标签、[AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08） 的门铃/笑/咳嗽混录（T/amphionlive.txt:385-387）。|起步 1–3 万独立片段，笑、咳嗽、叹气等人工核查类别和时段。多标签与无事件负例并列。无时间戳的片段不能直接标每帧，先标起止或仅做片级监督。测试事件在话中、停顿、背景三个位置。|
|风格、语气与动作|[Hear2Act](https://arxiv.org/abs/2608.19515)（访问 2026-12-11） 固定任务和需求，改变韵律线索；[ECHO](https://arxiv.org/abs/2609.17360)（2026-09-24） 用相同插话内容改变语境（T/c-hear2act.txt:15，web/echo.txt:25-35）。|另做 2–5 千对真人最小对，含急迫、犹豫、反讽、不便出声、语速与音量变化；每对包含是否应换动作的标注。先用独立训练素材，保留基准只作测试。|
|保内容与迁移|[DuplexJev](https://arxiv.org/abs/2610.02638)（2026-10-02） 表 3 情绪单训 ZJU-ML −6/−10，MIX-CE 为 −17、MIX-KD 为 −16，作者称损失主要在真实语音事实题（T/d-duplexjev.txt:222-250）。|首轮约 2/3 内容回放（真实事实 QA、ASR、工具与多轮），其余声学问答。先训连接器再比小 LoRA，内容可蒸馏、声学只用听过音频的标签。选项顺序和问法随机，另测自由回答与恰当行动。S3 保留 S2 回放。|

**判断，真实双轨生产流程**：

1. 先从经许可的中文和英文双轨各抽 10–20 h 做方法试验。每轨独立检测语音、词时间戳、对齐置信度，校正设备偏移、串音与回声，保留交叠，人工复核疑似打断前后。单轨分离可参照 [Kezek](https://arxiv.org/abs/2611.16933)（访问 2026-12-11），低置信片段只用于感知，不用作让话金标。
2. 对每个参与者轮换用户与助手角色，保留原始双方活动掩码。人类交谈只提供时机先验。共同笑、填充词、旁话、附和、争夺话轮、明确撤销、普通换人分开标。用户轨不可混入未来助手音频。真实停顿两侧的未完句、语义完成和意图不明分开统计。
3. 将时间戳向上量化到可观测 80 ms 边界。由词起止排文本槽，子词一帧一枚并记录排队溢出，prompt、工具、头仍为零时间。按实测首音合成延迟从助手起声反推决策帧，不允许早于证据可达时刻。对排不下的密集片段屏蔽冲突损失或只监督动作，不能整体平移用户轨。
4. 让话正例要求助手持有话轮、用户确有接管意图、助手可观察地停止或确认。设置最早可判断到最迟合理停止的区间。对模糊反应、自然结束与片段剪断使用忽略或删失标记。发声中不让、旁人、短附和、背景播放是困难负例。用两人独立标注、分歧仲裁和按事件类型的一致率验证。
5. [Moshi](https://arxiv.org/abs/2410.00037)（2024-10-02） 给出 Fisher 与模拟多轨混合的先例，[AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08） 的配方含专门负例与在线噪声（T/a-moshi.txt:100，T/amphionlive.txt:345-347,385-387）。**判断**：先保留 Compact 的工具/委派和可控反事实，真实数据只训时机与定向。比较纯 Compact、按事件数抽 10%/30% 真人、只做真人末段校准。新加服务回声、同声旁话、用户改口以及无回复需求事件。模型附和另设动作、期限、频率上限和让路规则，不开启正式 reply。以保留的真人、同域合成和新设备三组分别验收。

### 5.5 双工损失和决策

**事实及推算**：68 个抽样会话内受监督 PAD 54,167、start 583、end 584、其余 15,664（checks.txt:10）。按 B/configuration_duplex.py:41-45 的现配方分母约 41,712，开闭口两类合占 56.0%，PAD 约 6.5%。这只是权重质量，实际梯度还取决于预测误差，且样本只来自 delegation 的一个分区。两个 im 标记亦参与工具消息，不能解释为纯口语开闭。

**判断**：

- 二类近似下，真实开口概率 p 的加权 CE 最优输出为 20p/(20p+0.05(1−p))，相对 PAD 偏移 log(400)≈5.99，二者打平对应 p≈0.249%。这说明抢话风险，不等于真实系统抢话率。末尾 im_end 还可能压短内容。首选 PAD=0.05、start=end=1 做保守基线，再比较 start=5、20，单测 end=20，工具边界另报。对相同验证会话扫开口偏置，和及时接话、截断、漏答共同画曲线。不要同时改标签时机。
- 样本有效帧正例 24/29,940≈0.000802，未加权常数最优 logit≈−7.13，pos_weight=20 时为 log(20×24/29916)≈−4.13，差 log 20≈3。−6.65 的 sigmoid≈0.00129，是初始化假设，不能推出训练先验。只在可判定帧计算是合理方向，一旦 risk set 变化要重新估计。[AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08） 支持帧 0.3 与段 0.5 的隐状态丢弃、写作时读 null（T/amphionlive.txt:284-290），没有证据这些概率在新塔仍最优。
- R/engine.py:338-341 和 R/decode_presets.py:30-33 是三帧 1−∏(1−p)、阈值 0.005、最短发声及宽限，还设开口 PAD bias。三个相等分数只需约 0.00167 即达窗口阈值。若训练先验改变，照搬阈值极危险。相邻帧相关，窗口分数不应直接解释成事件概率。比较 pos_weight=1/5/20；减 log w 仅作校准起点，随后在独立真人集分别校准 writing/播放尾段。报告模型裸输出和全服务策略。
- 单帧正例适合精确定时的合成数据，真人相差一帧就会同时出现漏判和错罚。先保留单帧基线，再试容忍 ±1–2 帧的事件窗口。若定义条件停止概率 h，窗口 [a,b] 的似然可写为 ∏(t<a)(1−h_t) × [1−∏(a≤t≤b)(1−h_t)]，仅在 eligible 帧计算，无事件用存活项，命中后停止计分。比较误停/小时、停止 P50/P95、停后能否接住新意图；不要把多帧改成多个独立正事件。拒识要在用户说话和助手说话两种状态分别测。

### 5.6 Talker

[MOSS-TTS-Realtime 模型卡](https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_realtime_model_card.md)（访问 2026-12-11） 声称支持文本与声学历史，公开示例演示 reference_audio_path；这与“按用户上句话调整表达”不是同一实验证据（web/moss.html:3-7,136-155）。[Interactive TTS](https://arxiv.org/abs/2609.25707)（2026-09-22） 将上下文转为风格指令，[X2Streaming-TTS](https://arxiv.org/abs/2608.18661)（2026-08-19） 处理流式歧义数字和跨块语音状态（web/interactive.txt:55-57，web/x2.txt:41-43）。[MOSS-Live](https://huggingface.co/blog/OpenMOSS-Team/moss-live)（2026-11-07） 官方展示全双工、视觉和任务并发（web/live.txt:18-24），未核实可下载的同等 Talker 权重。

**判断**：不把标签能力和上下文能力串成必须顺序。以同一文本、固定助手音色做四臂，Dots 无控制、可执行标签、MOSS 同音色只换用户历史、上下文加小意图瓶颈。验证用户声道与音色参考是否分离，交换历史、移除历史、给相反情绪作负对照。标签先限笑、停顿、轻声等少数已验证动作，独立解析完整控制符，未支持时不读出，优先从旁路传递以免每个 token 耗一帧。对比首音、韵律匹配、词错、音色漂移、标签读出率、停止后的残音长度和再次开口连续性。代价是维护增量解析、上下文缓存以及取消队列。未核实有比 MOSS 更适合且能无改动替换的更新开源件。

### 5.7 评测与门槛

|PLAN 提法|核实与判断|
|---|---|
|FDB v1.0/v1.5 不退|1.00 s、97.5%、4.2%、88.0%、92.9% 与 1.0 一致（T/amphionlive.txt:471-486）。**判断**：保留行为回归，补 [FDB v2](https://arxiv.org/abs/2510.07838) 多轮和 v3 执行。用 [VoiceBench](https://arxiv.org/abs/2410.17196) 逐子项检查语义，用 [VocalBench](https://arxiv.org/abs/2505.15727) 的中文任务补对话听感，先核对具体 zh 版本与打分器（均访问 2026-12-11）。冻结计时起点与失败分母，漏答单列，报告用户结束→首字→首个可听 PCM、打断→最后可听 PCM、P50/P95 及超时。|
|旁话/背景 41/59、CANDOR 34.3|来源是同论文的 GPT-Live-1 行，接话 1.20 s、及时率 90.8%（T/amphionlive.txt:570-576,743-752）。**判断**：作为挑战目标，不能无条件合并不同系统最好点。固定正确响应率和最大延迟，再比旁人误响应与真人抢话，分层报告回声、同声、多人。|
|OpenBookQA 80、FLEURS 5%|71.9 与文本 88.35 的输入条件不同；FLEURS 7.0 为中间 ASR LoRA、300 条、中文提示，同子集换提示曾达 25.87（T/amphionlive.txt:815,1175-1211,2226）。**判断**：5% 只作同子集同模板目标，另列全测试与双工事实正确率。80 先作挑战值，加入真实语音、ASR→文字、金转写、直接音频四臂定位差距。|
|四情绪 70、人评偏好 60|[HumDial-EIBench](https://arxiv.org/abs/2604.11594)（访问 2026-12-11）、[Hear2Act](https://arxiv.org/abs/2608.19515)（访问 2026-12-11） 分别覆盖多轮情绪理解和韵律条件决定任务，均不能由封闭分类替代。**判断**：固定四类和人群，报 UAR、最差语言、相同文本反事实、无关事件不响应。加入 [HumDial 全双工赛道](https://arxiv.org/abs/2604.21406)（访问 2026-12-11）、[ECHO](https://arxiv.org/abs/2609.17360)（2026-09-24）、[MultiPartyTurnBench](https://arxiv.org/abs/2610.20172)（2026-10-14） 和真人对话。双盲交换 A/B 顺序、平局单列、按会话和评听者聚类。|
|FDB v3 52→60|52 是官方 GPT-4o 判的严格 Pass@1，文字对照另用 DeepSeek（T/amphionlive.txt:1023-1026,1207-1211）。[τ²-bench 仓库](https://github.com/sierra-research/tau2-bench)（访问 2026-12-11） 有 zh-airline 记录（T/c-tauv2gh.txt:94）。**判断**：锁定 judge、重试、工具集和后端。分报选择、参数、真实执行、撤销和任务完成，前端裸测与委派分栏。中文包覆盖范围未核实。|

**判断，统计与发布**：先用同一回放重测基线，用配对差而非独立榜单。预注册非劣界，例如及时率最多降 2 个百分点、抢话最多升 1 点、首音 P95 最多增 80 ms，均为建议须经产品成本确认。用按会话配对 bootstrap 95% 区间决定，二元差可用 McNemar。若仅 100 个独立任务，52/100 的 Wilson 95% 区间约 42–62%，60 不足以单独证明优效，配对功效需要不一致对数。独立无平局二项近似下，检出 50%→60%，双侧 α=0.05、80% 功效需约 [(1.96×0.5+0.84×√0.24)/0.10]²≈194 个有效判断，聚类与平局还需增加。先做 pilot 估相关性，按盲评会话计，不把同一通话每帧当独立样本。长测 5–10 分钟内存增长、并发掉帧、AEC 与重叠、工具执行中改口、附和后是否归还话轮。评测方案仅作审查，未来实际执行走 AmphionEval 的 ae。

## 6. 作者漏掉的工作

范围按 PLAN、第 7 节调研正文、六份分项和四份后续笔记的题名、编号与关键词检索。下表列未找到明确讨论的条目。日期采用所读版本页眉，最后一列是判断。

|原文与日期|核实到的内容|判断，为什么值得补|
|---|---|---|
|[Known in Latent, Lost in Decoding](https://arxiv.org/abs/2612.07578)（2026-12-04）|四种体系的冻结状态双门控制。|先验证无需换塔能解决多少旁话和打断。|
|[An LLM Is All You Need](https://arxiv.org/abs/2611.14774)（2026-11-10）|冻结多模态底座、词级双工、显式状态约束。|可与大范围 LoRA 比较成本和工具格式稳定性。|
|[How Much Prosody Does Your ASR Encoder Already Know](https://arxiv.org/abs/2611.02602)（2026-11-02）|中层到末层出现可测的韵律信息损失。|直接反驳把“只缺监督”当普适结论。|
|[Quieter Than the Room](https://arxiv.org/abs/2609.27195)（2026-09-23）|干扰放在停顿中更易造成表示变化，却未必更伤任务（web/drift.txt:29-39）。|把噪声位置和噪声强度分开，避免只优化余弦。|
|[ECHO](https://arxiv.org/abs/2609.17360)（2026-09-24）|中文同插话文本配对 Yield/Keep，另设 off-talk。|可识别“总是停”或“总是继续”的伪进步。|
|[Neither Silence nor Overlap Is Failure](https://arxiv.org/abs/2609.27372)（2026-09-23）|五个双人语料、9,728 个片段，按意图评价时间分布（web/intent.txt:25）。|避免把人类所有重叠都标为错。|
|[MultiPartyTurnBench](https://arxiv.org/abs/2610.20172)（2026-10-14）|多人真实交接与易混淆非交接事件（web/multi.txt:26）。|压力测试多方抢话，另测是否在对助手说话。|
|[FD-VAD](https://arxiv.org/abs/2609.35791)（2026-09-16）|因果末块 Continue/Stop 监督与置信提交（web/fdvad.txt:24）。|可比独立开口门和语言模型开口词。|
|[Interactive TTS](https://arxiv.org/abs/2609.25707)（2026-09-22）|从对话上下文推导风格指令。|给标签路线加“标签从哪里来”的对照。|
|[X2Streaming-TTS](https://arxiv.org/abs/2608.18661)（2026-08-19）|处理流式数字发音承诺与跨块状态。|适用于工具结果朗读和首音与连贯性的取舍。|
|[MOSS-Live](https://huggingface.co/blog/OpenMOSS-Team/moss-live)（2026-11-07）|官方描述语音、视觉和后台任务并发。|用于补委派交互案例，不能直接当开源模型成绩。|

## 7. 核实情况

**亲读原文或直接检查**：1.0 论文的训练描述、指标与消融，公开单路和批量推理关键分支、默认预设和当前训练代码，Compact 少量真实文件的标签结构，Transformers 4.57.6 AuT 及新版 Qwen4 MoE 源码。D2、BayLing、DuplexJev、Spark 的关键表格，Voxtral、Qwen3-ASR、Step 系、VoiceChat、SASLM 的相关方法段，新增论文的原文或摘要，公开卡与 README。原文陈述不等于独立复现实验。[HumDial 全双工赛道](https://arxiv.org/abs/2604.21406)（访问 2026-12-11）、[HumDial-EIBench](https://arxiv.org/abs/2604.11594)（访问 2026-12-11）、[Hear2Act](https://arxiv.org/abs/2608.19515)（访问 2026-12-11）、[Kezek](https://arxiv.org/abs/2611.16933)（访问 2026-12-11）、[MagicData-RAMC](https://arxiv.org/abs/2203.16844)（访问 2026-12-11）、[FSD50K](https://arxiv.org/abs/2010.00475)（访问 2026-12-11） 等只以作者摘要支持研究范围或规模，未审核完整数据。

**只有二手线索**：−6.65 来自未用控制槽的回读推断（N/amphionlive-1.0-arch-spec.md:5,85），未独立读 1.0 大权重。作者四段音频余弦（PLAN.md:47-54）、原调研列出的本地数据存量和预计卡时（S.md:288-315）未按其方法复跑。对这些数字未采用为验收依据。

**未核实**：Nemotron 3.5 对本任务情绪与事件的实际可恢复性、AuT 严格因果后的任务保持率、几千小时是否饱和、合成到真人校准的净收益、独立 BCE 正权 20 的同构先例、完整 1.0 私有训练掩码、D2 全套可运行权重、Spark 最小流式块与独立权重、Qwen4 off 模式工具分数与真实显存、MOSS 读入用户历史后的真实偏好、所有模型并发及排期。没有 GPU、训练、模型推理或基准打分。本次审查没有改动外部仓库、数据、模型或项目系统。

## 8. 来源清单

外部页面核对日为 2026-12-11。论文标页眉版本日期，缺少版本日的页面标访问日。缓存按实际标题、编号和正文引用，GitHub main 会变，关键新版文件在本目录 web 下保存原始响应（.html，代码或 JSON 仍为纯文本）。本地路径如下。

|简写|路径|
|---|---|
|O|/workspace/workspace/mingdong/repo/oal-live-next|
|A、B|O/src/open_audio_llm 与其 duplex 子目录|
|R|/workspace/workspace/mingdong/scratch/fd-impl/ref/AmphionLive/model_serving/amphionlive1|
|H|/workspace/workspace/mingdong/repo/open-audio-llm/.venv/lib/python3.12/site-packages/transformers|
|T|/workspace/workspace/mingdong/scratch/fd-survey/txt|
|N|/workspace/workspace/mingdong/scratch/fd-impl/notes|
|S|/workspace/workspace/mingdong/repo/oal-fd-survey/docs/research/2026-12-11-fullduplex-next-gen-survey|
|复现|本目录 checks.py、checks.txt，抽样路径见 checks.py:36-40|

- [AmphionLive](https://arxiv.org/abs/2612.13684)（2026-12-08）
- [Dialogue-to-Duplex](https://arxiv.org/abs/2610.17124)（2026-10-12）
- [DuplexJev](https://arxiv.org/abs/2610.02638)（2026-10-02）
- [Spark-Audio 1.0](https://arxiv.org/abs/2610.31292)（2026-10-22）
- [BayLing-Duplex](https://arxiv.org/abs/2606.14528)（2026-06-12）
- [NemotronLabs VoiceChat](https://arxiv.org/abs/2609.21967)（2026-10-01）
- [VoiceChat 模型卡](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)（访问 2026-12-11）
- [DuplexConv](https://huggingface.co/datasets/qualialabsAI/DuplexConv)（访问 2026-12-11）
- [Seamless Interaction](https://huggingface.co/datasets/facebook/seamless-interaction)（访问 2026-12-11）
- [MagicData-RAMC](https://arxiv.org/abs/2203.16844)（访问 2026-12-11）
- [MOSS-TTS-Realtime 模型卡](https://github.com/OpenMOSS/MOSS-TTS/blob/main/docs/moss_tts_realtime_model_card.md)（访问 2026-12-11）
- [SASLM](https://arxiv.org/abs/2604.11424)（2026-06-01）
- [Qwen3-Omni](https://arxiv.org/abs/2509.17765)（2025-09-22）
- [Known in Latent, Lost in Decoding](https://arxiv.org/abs/2612.07578)（2026-12-04）
- [An LLM Is All You Need](https://arxiv.org/abs/2611.14774)（2026-11-10）
- [Speak Early, Commit Late](https://arxiv.org/abs/2612.12517)（2026-12-08）
- [Qwen3-ASR](https://arxiv.org/abs/2601.21337)（2026-01-30）
- [Voxtral Realtime](https://arxiv.org/abs/2602.11298)（2026-04-06）
- [Step-Audio 2](https://arxiv.org/abs/2507.16632)（2025-08-27）
- [StepAudio 3 Realtime](https://arxiv.org/abs/2609.14005)（2026-09-12）
- [Moshi](https://arxiv.org/abs/2410.00037)（2024-10-02）
- [WhisperRT](https://arxiv.org/abs/2508.12301)（2026-04-05）
- [Heard but Not Heeded](https://arxiv.org/abs/2609.00727)（2026-09-01）
- [Where Does the Sound Go?](https://arxiv.org/abs/2609.05871)（2026-09-05）
- [Quieter Than the Room](https://arxiv.org/abs/2609.27195)（2026-09-23）
- [How Much Prosody Does Your ASR Encoder Already Know](https://arxiv.org/abs/2611.02602)（2026-11-02）
- [ECHO](https://arxiv.org/abs/2609.17360)（2026-09-24）
- [MultiPartyTurnBench](https://arxiv.org/abs/2610.20172)（2026-10-14）
- [Neither Silence nor Overlap Is Failure](https://arxiv.org/abs/2609.27372)（2026-09-23）
- [FD-VAD](https://arxiv.org/abs/2609.35791)（2026-09-16）
- [Interactive TTS](https://arxiv.org/abs/2609.25707)（2026-09-22）
- [X2Streaming-TTS](https://arxiv.org/abs/2608.18661)（2026-08-19）
- [MOSS-Live](https://huggingface.co/blog/OpenMOSS-Team/moss-live)（2026-11-07）
- [Audio Interaction Model](https://arxiv.org/abs/2606.05121)（2026-08-21）
- [Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)（访问 2026-12-11）
- [Hugging Face Qwen4 技术说明](https://github.com/huggingface/blog/blob/main/qwen4.md)（访问 2026-12-11）
- [Qwen4 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)（访问 2026-12-11）
- [Transformers Qwen4 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)（访问 2026-12-11）
- [Transformers Qwen3.5](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)（访问 2026-12-11）
- [MiMo 9B 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/blob/main/config.json)（访问 2026-12-11）
- [EmiliaDuplex-Compact](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex-Compact)（访问 2026-12-11）
- [FSD50K](https://arxiv.org/abs/2010.00475)（访问 2026-12-11）
- [MUSAN](https://arxiv.org/abs/1510.08484)（访问 2026-12-11）
- [Kezek](https://arxiv.org/abs/2611.16933)（访问 2026-12-11）
- [HumDial 全双工赛道](https://arxiv.org/abs/2604.21406)（访问 2026-12-11）
- [HumDial-EIBench](https://arxiv.org/abs/2604.11594)（访问 2026-12-11）
- [Hear2Act](https://arxiv.org/abs/2608.19515)（访问 2026-12-11）
- [τ²-bench 仓库](https://github.com/sierra-research/tau2-bench)（访问 2026-12-11）
- [FDB v2](https://arxiv.org/abs/2510.07838)、[VoiceBench](https://arxiv.org/abs/2410.17196)、[VocalBench](https://arxiv.org/abs/2505.15727)（均访问 2026-12-11）

