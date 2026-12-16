# 在线训练数据

训练直接消费 `audio-data-contract` 的 Catalog。数据配置使用 YAML，优先使用
适用的 clean 版本，不需要生成 ShareGPT、增强音频或预编码特征。

## 后训练清洗要求

有适用于同一训练任务和划分的 clean 版本时，配方显式选择该固定版本并设置
`require_clean_pass: true`。Lhotse 按 `custom.clean.pass` 为布尔 `true` 且时间范围
有效过滤；AudioRecord 按 `metadata.clean.pass` 为布尔 `true` 过滤。失败、缺少标记
或伪布尔值不通过；整个所选 clean 来源没有合格记录则报错，不偷偷混入失败样本。
Lance 记录索引不保存清洗标记，`record_index: lance` 下设置 `require_clean_pass` 的来源默认走
JSONL 缓存；只有 Catalog `recipe_parameters.clean_pass_only: true`（版本内每行都已按上游标记通过，
如 `wenetspeech_clean@clean-v3-pass-20261027`）的版本才直接读索引。

没有适用 clean 版本时允许使用原训练集，省略 `require_clean_pass` 或设为 `false`。
不会因缺少标记、包含多路音频或 Catalog 标记未重新审核而阻断这些来源。
只有 clean 测试集不代表存在 clean 训练版本，不能把测试集拿来训练。当前配方固定
引用版本，不在运行时按名字猜测或自动切换版本，避免改变数据和采样恢复语义。

清洗通过和数据格式/文件完整性校验是不同事实，不把未审核数据描述为已清洗。
显式 clean 过滤不会复用旧的未过滤 AudioRecord 缓存。此策略同样适用于 SFT 和 GRPO。
固定开发/测试集保留原样用于能力对照，缓存预构建区分训练和验证模式。

## 评测留出

评测集从训练语料里切出来时（如 `ts_asr_real@v2` 用了 260 段 Emilia2 对话录音），训练不能再看到这些录音。
Catalog 声明了两边：评测数据集的 `provenance.holdout` 列出留出的来源键，训练数据集的
`provenance.source_keys` 说明记录的来源键在哪些字段（格式见 audio-data-contract `catalog/README.md`
“评测留出与来源键”）。声明了来源键的训练、验证来源在读取时自动去掉与任一留出键重叠的记录，
日志打印每个来源去掉了多少条，`data-preflight.json` 的 `holdouts` 记录用到的留出声明和被检查的来源。
不需要再在每份配置里写 `exclude_records`。

数据配置的 `catalog` 常常只指向一个 YAML 或 prepare 生成的子集，里面不一定有评测数据集。这时用
`holdouts` 指定从哪里读留出声明（相对路径以数据配置为基准）：

```yaml
holdouts:
  catalog: /workspace/data/registry/catalog
  roots: /workspace/data/registry/roots.json
```

来源声明了来源键、却一条留出声明都没读到时直接报错，不当作检查通过。留出清单变化会改变记录缓存的键，
相关来源的缓存会重建。

```text
Catalog + roots → Lhotse cut / AudioRecord 元数据
→ 按来源限量、重复、epoch 分片轮换 → 加权交织
→ 按时长和音频槽位数组 batch → DDP 各 rank 分配完整 batch
→ 按需加载波形、增强、渲染 messages
→ 内存 WAV → 模板提特征 / SpecAugment → collator → model
```

## 配置和启动

```bash
pip install -e '.[swift,data,hf]'

open-audio-llm train --config examples/configs/train/sft.yaml --dry-run
open-audio-llm train --config examples/configs/train/sft.yaml
```

先在运行 YAML 填写模型、解释器和设备，在数据 YAML 填写 `catalog`、`roots` 和 `metadata_cache`。
相对路径以所属 YAML 所在目录为基准，环境变量不覆盖配置。
Catalog 和数据注册继续由契约仓库维护。

`examples/configs/data/catalog_smoke.yaml` 是少量样本的快速验证配置；
`examples/configs/data/catalog_mixed.yaml` 是完整的 SFT 混合示例：

```yaml
seed: 42
sampling_rate: 16000
train:
  - dataset_id: librispeech
    version: icefall-20260908
    split: train
    min_duration: 0.5
    max_duration: 25
    samples: 10000
    reps: 1
    shard_rotation: true
  - dataset_id: aishell
    version: icefall-20260908
    split: train
    min_duration: 0.5
    max_duration: 25
    samples: 10000
    reps: 2
    shard_rotation: true
validation:
  - dataset_id: librispeech
    version: icefall-20260908
    split: dev
    max_duration: 25
    max_samples: 64
batching:
  max_duration: 60
  max_samples: 8
  num_buckets: 30
  buffer_size: 10000
  drop_last: false
augmentation:
  speed_prob: 0.9
  speed_factors: [0.9, 1.0, 1.1]
  spec_aug_prob: 0.5
  time_mask_width: 30
  frequency_mask_width: 16
```

数据源支持 `cuts_artifact(s)`、`recordings_artifact(s)` +
`supervisions_artifact(s)`、`manifest_dir_artifact`，以及
`records_artifact`（`audio-record/1.0`）。录音按 supervision 切段，
音频槽位按照契约渲染顺序传入。来源可配置 `task`；在线热词参数放在顶层
`hotwords`，例如 `max_hotwords`、`hotword_prompt_prob`。

- 按记录筛选：
  - `exclude_records` 写一个记录 ID 文件（每行一个），去掉其中的记录；
  - `include_records` 写法相同，只保留其中的记录。
- `include_records` 的典型用法：同一个版本再写一个来源，只含少数记录，用自己的 `weight` 提高这些记录的采样比例，例如说字写法 think 的说明记录。
- ID 写法与加载器一致：Lhotse 分段写 `<数据集>@<版本>:<划分>:<分段 ID>`，audio-record 写记录自己的 `id`。
- 两个文件都计入 `metadata_cache` 和 Lance 扫描缓存的身份，改了内容会重新读取；筛完一条不剩时报 `Empty source`。
- `hotword_negative: true`：把空目标的普通识别记录按 `asr_hotwords` 渲染。热词表里只有从热词池抽出的干扰词（可能一个都不抽，此时不带提示），答案仍是 `language None`，用来教模型"有热词提示也可能没人说话"（[empty-audio.md](empty-audio.md)）。来源里如果有非空目标的记录或其他任务的记录，会报错。只用于 CE 来源。
- `hotword_distractors: true`：`hotword_negative` 在有说话一侧的对应项。把有文字、自身不带热词的普通识别记录按 `asr_hotwords` 渲染：热词表里只有干扰词，原文里出现的词（不分大小写、按子串）抽到后会被去掉（可能一个都不剩，此时不带提示），答案仍是原文，用来教模型"给了热词、说的却是别的话，照常转写"。典型用法是给远场、低电平但听得清的说话（如 `asr_distant_talk_pool` 的 `text_*`、真实会议的全说话人识别行）各加一份，和 `hotword_negative` 的空目标行配平；否则热词模式下的远场说话只见过答案为空的一种，真实会议的远场讲话给了热词表会整段输出 `language None`（任务 39，Fourhz 会议 12-15）。来源里有空目标、带热词或其他任务的记录会报错，选项写成 true 以外的值（含 null）也报错。只用于 CE 来源。

### Lance 来源

Catalog 中 `tts-lance-release` 产物（split 角色 `samples`，如 DATA-TTS-UNIFIED 的
`<dataset_id>@tts-unified-v0.1`）可以直接作为训练来源，写法与其他来源相同：

```yaml
train:
  - dataset_id: aishell3
    version: tts-unified-v0.1
    split: train
    samples: 20000
```

- 元数据：按契约的读取规则 `tts-asr-rules/v1` 过滤（排除原始 dev/test、标记和语言不一致、
  超过 30 秒的行），只读标量列，不读音频；记录 ID 为 `<数据集>@<版本>:train:<sample_id>`。
- 音频：采样时按 `sample_id` 索引从表内取编码字节，解码、下混、重采样后与其他来源一样增强；
  不落盘。发布 manifest 的 sha256 和 Lance 快照版本由契约逐项核对。
- 需要 `pip install -e '.[lance]'`（`pylance`、`pyarrow`）。
- 元数据同样驻留内存或进入 `metadata_cache`；未配置 `samples` 或启用 `shard_rotation` 时会扫描整张表，
  大表建议限定 `samples`。
- `lance_filter`：Lance SQL 谓词，在扫描时下推到表（如 `language = 'zh'`），只对 Lance 来源有效；
  它是来源配置的一部分，会改变 `metadata_cache` 身份。
- 无 clean 标记，`require_clean_pass: true` 会得到空来源并报错。

## 与 icefall 一致的混合语义

- `samples`：过滤后每轮选取的数量上限；未配置则使用整个来源。
- `reps`：选中部分在每轮重复的次数，默认 1。数量不足 samples 时按实际条数计算。
- 默认 mux 权重为 `实际选中数量 × reps`。以上例子每轮基础配额为 10000:20000。
- `shard_rotation: true`：按 samples 大小切逻辑分片，每个 epoch 轮换一片。
  最后一片不足时从头补齐，使每轮配额稳定；多轮覆盖整个来源。
  不需要离线切分清单，但当前仍会将该来源的全部元数据载入内存。
- 不启用轮换时 samples 固定取前 N 条。旧 `max_samples` 仍可用于快速截取，
  不能与 samples 同时配置。
- 或者给**每个**来源指定正数 `weight`；不能与 samples/reps 混用。
  与 icefall 的有限 `CutSet.mux` 一样，weight 控制来源交织的概率，各来源耗尽后退出，
  最终遍历全部选中数据。提高 weight 不等于增加该来源总样本数；增加总量使用 reps。

分桶会在 buffer 内调整交织顺序，不保证每个 batch 的来源比例完全相同。
未实现随 step 自动变化的权重调度。

## 动态 batch

`batching.max_duration` 是每个 rank 的音频时长预算：所有槽位时长相加，并按最慢
变速因子预留长度。超预算的单条样本会报错，需要调整来源过滤或 batch 预算。
`batching.max_samples` 可同时限制条数；设置时长预算后，不再用
`per_device_train_batch_size` 决定每批条数。该预算不包含文本 token 或输出生成长度，
实际显存仍受文本长度和模型影响。

`num_buckets` 控制时长桶数量；`buffer_size` 控制交织流的分桶窗口。

默认 `packing: buckets` 用固定宽度的时长桶。`packing: sorted` 改为：每个窗口内按时长排序，
再切批，切批条件是「条数 × 最长一条」不超过 `max_duration`（补齐后的大小，而不是时长之和）。
同时让同一次优化更新里各 rank 的批次大小相近：按补齐后的大小排序，每 `world_size ×
accumulation` 个批次成一组，奇数个微批倒序分给各 rank，各 rank 一次更新的总量接近，
再打乱各组的顺序。`accumulation` 必须等于 `gradient_accumulation_steps`，否则报错。
各 rank 更新总量差得多时，快的 rank 要在同步处等最慢的一个，GPU 利用率会随之起伏。
`packing` 和 `accumulation` 会进入采样器签名，换了就不能接着旧的位置续训，需要
`--reset_catalog_sampler true`。
`sorted` 的全局批次顺序还取决于 `world_size`。已有非零采样游标时，即使配置了
`catalog_sampler_migration` 也不能直接换卡续训；需保持原卡数，或明确重置采样计划。

对使用紧凑序列训练、不同来源文本长度差异大的配方，可选用 `batching.rank_balance`。
按本配方的训练记录估算每秒音频 token 数和每个 `dataset_id` 的非音频 token 中位数，
下方数值仅作示例。未列出的来源按零个文本 token 估计。

```yaml
batching:
  packing: sorted
  accumulation: 2
  max_samples: 12
  max_duration: 480
  rank_balance:
    audio_tokens_per_second: 13.05
    text_tokens:
      example-asr: 35
      example-hotword: 164
```

每步保留第一轮分配，之后每轮把预计 token 较多的完整微批分给累计负载较低的 rank。
只有预计最重 rank 的总负载下降时才采用新分配。每轮的全局样本、批次内容和增强种子保持不变。
要求 `accumulation >= 2`，`batch_merge` 和 `merge_window` 均为 1。此项默认关闭，
开启或调整参数会改变采样器签名。估计值有误差，推广前需用同配方对比实际吞吐和显存峰值。

同一训练 batch 始终保持相同音频槽位数，collator 补齐时间轴。
不设置时长预算时，使用固定条数上限，仍按槽位分组。

所有 rank 使用同一个确定性计划，再分配完整 batch，避免二次分片。
末尾 batch 数不能整除 world size 时，默认重复开头的完整 batch 补齐；
`batching.drop_last: true` 则丢弃不足一组 rank 的尾部 batch。因此实际出现次数可能
比基础配额略多或略少。它不表示丢弃所有不足 max_samples 的 batch。

SFT 必须显式设置正数 `MAX_STEPS`，因为每轮 batch 数可以随时长和轮换变化。
固定条数推算出的 Trainer samples/s 不适合作为动态 batch 的真实音频吞吐量。
验证集仍使用 Trainer 的固定条数组批，关闭增强与随机热词；验证混用不同槽位数时
使用 `per_device_eval_batch_size=1`，或分开验证。

## 在线增强

所有增强默认关闭。波形依次进行变速、一次 RIR 卷积和按 SNR 混噪；SpecAugment 在
提取 mel 特征后执行，不改变有效长度。`rir_prob` 抽普通混响，`far_rir_prob` 改抽远场冲激响应，两条概率互斥，每条语音只卷积一次。开启噪声、混响的配置例如：

```yaml
augmentation:
  noise_prob: 0.5
  noise_snr_db: [5, 20]
  rir_prob: 0.25
  far_rir_prob: 0.25
```

启用时必须同时配置顶层 `noise_sources` / `rir_sources`，每项同样引用 Catalog 的
`dataset_id`、`version`、`split`。资源支持 cuts、recordings，或带 audio-index 的
audio-record。多个来源默认等概率；写出正数 `weight` 时按权重抽取，且每个来源都要写。远场支使用各混响源里的远场子集；噪声仍在卷积之后相加，环境噪声保持干声。


RIR 从直达声开始卷积，输出时间与原音频一致，因此带时间戳的 SOT 样本也会加混响。
带时间戳的多人转写（`aligned_utterance_timestamps_v1`）也会变速：每条样本单独抽变速倍数，目标里每行的起止时间按同一比例换算，和变速后的音频对齐。
批次时长预算按最慢的倍数计算。2026-10-30 之前，这类数据会被悄悄关掉变速，配置里写的变速对它们完全不起作用。
目标说话人格式（`target_speaker_timestamps_v1`）仍不变速。多通道 RIR（麦克风阵列）每次随机取一个麦克风，不做通道平均。
`reverb_noise: true` 时，本条已加混响则噪声经同一 RIR 50 ms 之后的晚期混响再混入，
像房间里的扩散底噪；它只用于干噪声（如 MUSAN），已在房间里录制的噪声不要再加。

`rir_drr_db` 只保留直达声/混响能量比（DRR，直达声取峰值后 2.5 ms）在该范围内的
RIR 麦克风，训练启动时逐通道计算一次。`[-6, -1]` 是 2026-10-14 对照 AliMeeting 真实
阵列远场试听确定的范围（DRR -2 dB / SNR 10 dB 与 -5.6 dB / SNR 5 dB 均判为接近）；
`real_rir_slr28` 中约 887 个麦克风、11 个房间落在该范围，DRR 更高的 RIR 听感接近近讲。

模型输入的 log-mel 特征不做音量归一化，所以远场音量也要与真实场景一致。
`far_level_dbfs` 只作用于已加混响的样本：混噪后把整段 RMS 设为该范围内的随机值。

`level_prob` 与 `level_dbfs` 用来给其余样本随机电平：没有按 `far_level_dbfs` 定过电平的样本，
以 `level_prob` 的概率在混噪后把整段 RMS 设为 `level_dbfs` 范围内的随机值，峰值不超过 0.99。
已有自己电平的槽位不受影响：在线混音（`online_mix`）、非人声窗口（`nonspeech`）和 TS 注册音。
需要它的原因是：空目标来源都按随机电平混入，有文字的样本却保持录音原电平，模型会学到"声音小就是没人说话"。
2026-11-03 的 CHiME-4 探针（et05_real 1320 句）在原电平、+6 dB、+12 dB 下的空输出条数：
10.28 版本为 27 / 11 / 2，GRPO 第四轮为 95 / 30 / 11。
`level_dbfs` 宜与本配方空目标来源的电平范围一致。默认关闭；关闭时不额外抽随机数，已有配方的随机序列不变。

训练音频写成 FLOAT WAV 之前，峰值超过满幅（1.0）的整段按比例缩回满幅，未超过的不变。
FLOAT WAV 能保存超过满幅的值，但部署和评测输入都是 PCM16，不会超过满幅。
这一项总是生效，不需要配置。2026-11-03 按 v4 配方的增强设置（加噪 0.5、SNR 5–20 dB，普通与远场混响各 0.25）
每个语料抽 300 条实测，越过满幅的比例为：Emilia2 中文 24%（最高 3.5 倍）、KeSpeech 9.7%、AISHELL-2 0.3%。
按旧代码挖掘的 GRPO 计划（按 epoch、记录和重复位置复现抽样），索引仍然有效，但这些样本的音频会被缩小，与当时不再逐字节一致，复用前需要重新挖掘。

噪声使用真实会议室底噪 `meeting_room_noise`：AliMeeting Train 与 AISHELL-4 train 远场
阵列中无人说话的片段（标注空隙，再逐 4 s 用 Qwen3-ASR 剔除识别出文字的片段），
共 2.48 h、209 条（registry `catalog/meeting_room_noise.yaml`，生产见 amphiondata
`docs/meeting-room-noise.md`）。它已带房间混响，因此 `reverb_noise: false`。

2026-10-14 用同一口径（前后无人说话的独立语句；语句前 0.5 s 为底噪）对比真实阵列远场
（第 0 通道）与同一语句近讲按下面配置模拟的结果，p10 / p50 / p90：

| AliMeeting | 语音电平 dBFS | SNR dB | 噪声 4–8k 相对 0.3–1k dB |
| --- | --- | --- | --- |
| Train 真实 | -49.2 / -39.0 / -30.1 | 2.7 / 16.8 / 28.0 | -26.6 / -15.2 / -7.8 |
| Train 模拟 | -46.7 / -38.9 / -31.7 | 6.4 / 15.6 / 25.4 | -27.7 / -20.4 / -13.2 |
| Eval 真实（未参与调参） | -50.0 / -44.4 / -36.1 | 4.7 / 16.4 / 24.4 | -25.7 / -19.4 / -9.6 |
| Eval 模拟 | -47.6 / -39.9 / -30.5 | 6.5 / 14.5 / 24.6 | -28.1 / -21.1 / -13.7 |

同条件下 MUSAN 噪声为 -43.2 / -25.5 / -8.0 dB，明显偏低频。模拟语音的高频倾斜比真实暗
约 5 dB，来自校准输入为贴嘴耳麦（近讲效应）；AISHELL-1 训练语音本身为 -25 dB，不需补偿。

```yaml
augmentation:
  rir_prob: 0.5
  noise_prob: 0.5
  noise_snr_db: [3, 28]
  reverb_noise: false
  rir_drr_db: [-6, -1]
  far_level_dbfs: [-50, -30]
rir_sources:
- {dataset_id: real_rir_slr28, version: prepared-20260908, split: all}
noise_sources:
- {dataset_id: meeting_room_noise, version: v2-20261014, split: train}
```

SpecAugment 默认每条样本只遮 1 段时间、1 段频带，不随长度变化，120–600 秒的长窗口几乎不受影响。
`time_masks_per_second` 设为正数时，时间遮挡的段数按音频秒数增加（至少 1 段，mel 帧率为每秒 100 帧）；`frequency_masks` 控制频带遮挡的段数。

数据预检报告（`data-preflight.json`）的每个来源都带 `augmentation`，列出该来源扣除逐条规则（时间戳格式、`noise_exclude_datasets`、自带电平的非人声窗口）之后实际生效的变速、加噪、混响、随机电平和 SpecAugment 概率；在线混音来源只标 `online_mix`。
启动训练前要核对：配置里写了某项增强，不等于它对每个来源都生效。

预检报告的 `levels` 是输入电平报告：按各来源在一轮里的占比，共抽 1000 条训练样本，按训练时的方式渲染
（含增强、在线混音和随机电平），按"任务 × 目标有无文字"汇总电平分位数。TS 样本量混合音，其余量最后一个音频槽位。
- `loud_dbfs`：25 ms 帧能量的第 95 百分位，接近听感；`rms_dbfs`：整段 RMS，也就是 `level_dbfs` 和非人声 `level_dbfs` 设定的量。
  两者的差距取决于内容：有停顿的语音差得多，平稳噪声差得少。比较两类样本以 `loud_dbfs` 为准。
- `empty_below_text_p10`：空目标样本中，比有文字样本 p10 还轻（按 `loud_dbfs`）的比例。比例越高，"声音小"越像"没人说话"的信号。
- `by_source` 列出每个来源的抽样数和两类样本的 `loud_dbfs` 中位数，用来找出偏差来自哪个来源。

报告只列数据，不设通过线，怎么调整由配方负责人决定。预检模块 `open_audio_llm.data.catalog_cache` 的 `--level-samples` 可改抽样数，设为 0 跳过。

训练随机性包含 seed、epoch、样本索引及重复位置，同样的采样位置可复现，不同
reps 可以获得不同增强。索引自带 epoch，不受 persistent workers 预取跨 epoch 影响。

变速后的单条音频仍受模型窗口限制，应根据最慢速度因子设置来源的 max_duration，
避免音频截断而标签未截断。

## 断点恢复

每个 SFT checkpoint 写入 `catalog_sampler.json`，保存实际数据 epoch、已经完成训练的
batch 游标和配置签名。预取到但尚未训练的 batch 不计入游标。
恢复时确定性重建采样计划，从下一条未训练 batch 继续；同时由 Trainer 恢复模型、
优化器、调度器及 RNG。不要仅用 global_step 推算数据位置。

```bash
# 在 YAML 的 task.arguments 设置 --resume_from_checkpoint；保留数据、batch 和 GPU 配置。
open-audio-llm train --config examples/configs/train/sft.yaml
```

数据配方、记录顺序、batch 参数或 world size 改变会拒绝恢复。旧 checkpoint 没有
采样器状态时，应作为新训练的模型初始化，不宣称恢复了原数据位置。

## 适用范围

上述混合 / 动态 batch 接入的是 **SFT 数据并行训练**。GRPO 继续支持 YAML 数据源和
在线波形增强，保留其原生 generation-group 采样器；配置混合参数或动态 batch 会明确
报错，避免破坏同一 prompt 的多次生成分组。SpecAugment 仍仅限 SFT。
Sequence parallel / tensor parallel 未接入这一 batch sampler。

目前 cut 元数据、样本事实和本轮索引计划仍在内存中，波形按需读取；不具备 icefall
预切物理 shard 的按片懒加载能力。入口不使用 HF dataset.map 预编码、packing 或
padding_free。旧离线转换和索引生成脚本已移除。

## TTS 注册（跨语言）

数据配置顶层写 `tts_enrollments: {list: <utterances.jsonl.gz>, prob: 0.3}` 后，在线混音样本会以 `prob` 的概率，把注册换成同一说话人的 TTS 克隆片段。这份片段可能是另一种语言，也可能是本语言。

- **用法**：
  - 片段清单由 `audio-data-contract` 的 `scripts/ts_benchmark/tts_training_enrollments.py` 生成，数据集为 `tts_crosslingual_enroll`。
  - 说话人键是 `<注册所在数据集>:<source_record_id 的前缀>`，例如 `aishellmix:C0001`。
  - 换上的片段照常经过注册的裁剪、污染和降质。
  - 目标在场与缺席的样本都会换，所以"注册是合成音"不能用来判断目标在不在场。
  - 抽签用独立的随机数流，换不换注册不影响样本的其余部分。
- **原因**：训练数据里注册与混合段始终是同一语言。在 `ts-asr-crosslingual` 上，换成跨语言注册后，真人说话人的整句漏识从 1–11% 升到 18–39%（`docs/experiments/2026-11-09-crosslingual-enrollment`）。
