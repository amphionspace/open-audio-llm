# 训练性能日志

Catalog SFT 默认开启 `--performance_logging true`。计数来自真正进入 `training_step` 的 batch，不包含 worker 预取但尚未训练的数据。日志不保存音频内容或转写文本。

每个训练输出版本目录增加：

| 文件 | 内容 |
| --- | --- |
| `performance-rank0.jsonl`、`performance-rank1.jsonl` | 每个 rank 的真实吞吐和阶段耗时，频率跟随 `logging_steps` |
| `gpu.csv`、`gpu-rankN.csv` | 各节点的本地 rank 0 每秒采样可见 GPU 的利用率、显存、功耗、时钟和设备 UUID。首节点沿用 `gpu.csv`，其他节点的 N 为采样进程的全局 rank |
| `logging.jsonl` | ms-swift 原有的 loss、梯度范数、学习率、验证指标 |

控制台也会输出 rank 0 的 `Training performance` 行。启动时额外记录 Catalog 元数据加载耗时和训练／验证样本数。GPU 监控使用系统已有的 `nvidia-smi`，训练结束或抛出异常后由训练入口停止监控进程；没有 CUDA 或 `nvidia-smi` 时保留 CPU 和数据统计。

原生 Qwen3-ASR 脚本可以用 `PERFORMANCE_LOGGING=false` 关闭性能日志。直接调用 Catalog SFT 入口时使用 `--performance_logging false`。

## 缩短四卡训练的启动时间

这些开关默认关闭，可独立使用。先按正常流程完成数据、模型来源和配置检查。以下示例适用于 Linux 单机、同一套 Python 和 CUDA 依赖、不可变的本地目录式 checkpoint。多机运行时，每台机器都需要自己的临时目录和启动进程。

**在 CPU 上准备**。用训练所用的 Conda 环境和代码版本打包。环境包包含 Python、动态库和包文件，需要 GNU tar、zstd 和 sha256sum。它不会包含驱动、系统工具或仓库源码。运行时照常设置 `PYTHONPATH`，另行提供外部工具。每次更新依赖或模型后重建对应产物。

```bash
bash scripts/stage_training_env.sh pack "$CONDA_PREFIX" "$ENV_ARCHIVE"
bash scripts/stage_training_env.sh manifest "$MODEL" > model.sha256
python -m open_audio_llm.data.prepared_streams --config "$REPLAY_CONFIG" \
  --directory "$STREAMS" --world-size 4 > streams.json
```

`ENV_ARCHIVE` 和 `STREAMS` 都应指向新目录。最后一个命令仅用于 CE + KL，按 `parameters.ce_data` 和 `parameters.replay_data` 构建数据集，按原顺序将第一个 epoch 的全局批次计划拆给各 rank。后续 epoch 仍由采样器生成。训练时仍需要访问原始音频、索引和配置。准备和训练之间不要更换代码、数据或依赖。重新生成快照时同步更新摘要。

环境包包含可执行代码，数据快照使用 pickle。只使用本人或可信构建任务生成的产物。将 `model.sha256`、环境包的 `SHA256SUMS` 和 `streams.json` 通过可信渠道固定在提交清单中，启动前核验。不可从未知快照目录读取摘要后直接信任。训练端在反序列化前核对各文件摘要，并检查配置、声明、清单大小和修改时间、world size 及采样签名。准备和加载时都会重新读取评测隔离名单，名单内容变化后必须重建快照。

**CE + KL 回放**。在配置 `parameters` 下设置 `parallel_startup: true`，让两路数据与模型加载并行。未配置对话流时，提前启动加载器预取数据，与冻结音频塔 CUDA Graph 预热重叠。学生和教师各自加载，`MODEL` 指向 `parameters.init_model`。无需快照时同时省略最后两个参数。

```bash
bash scripts/stage_training_env.sh run "$ENV_ARCHIVE" "$MODEL" model.sha256 \
  -m torch.distributed.run --standalone --nproc_per_node=4 \
  runs/ts-overlap-20261119/scripts/ctx_kl_train.py \
  --config "$REPLAY_CONFIG" --output_dir "$OUTPUT" \
  --prepared-streams "$STREAMS" --stream-digests "$(cat streams.json)"
```

**Catalog GRPO**。沿用原有参数、插件和 `--model` 路径，设置 `OAL_PARALLEL_STARTUP=1`。后台线程加载元数据，主线程加载模型。日志中 `remaining_catalog_wait_seconds` 是模型就绪后还需要等待数据的时间。启动器将权重校验和环境展开并行，使用节点本地 `TMPDIR`，完整校验通过后各 rank 才能加载该模型。输出和保存路径应指向持久存储。

```bash
OAL_PARALLEL_STARTUP=1 bash scripts/stage_training_env.sh run "$ENV_ARCHIVE" "$MODEL" model.sha256 \
  -m torch.distributed.run --standalone --nproc_per_node=4 \
  --module open_audio_llm.integrations.ms_swift.train grpo --model "$MODEL" "${GRPO_ARGS[@]}"
```

在 legacy 1.7B SEP、单束 Transformers 生成、SDPA 和 ZeRO-1 下，可额外尝试 `GRPO_HF_KV_CACHE=1 GRPO_DECODE_GRAPH_CAPACITY=320`。容量按填充后的提示长度加生成上限计，超出容量的批次继续使用动态缓存。该实验开关为单 token 解码保留显存，首次捕获会增加延迟。启用前用实际批长检查显存、生成序列和训练数值，关闭时去掉 `GRPO_DECODE_GRAPH_CAPACITY`。

## 用空闲显存减少 GRPO 重算

在 legacy 1.7B SEP 上，保持 `--gradient_checkpointing true`、每卡批量和梯度累积不变。需要启用回答投影，适用于本地单次更新的 on-policy 训练。先用原始配置测峰值，再从小预算试起。

```bash
export GRPO_EFFICIENT_LOGPS=1 GRPO_COMPLETION_LOGITS=1
export GRPO_ACTIVATION_TOKEN_LAYERS=160000
```

每次有梯度的策略前向按 `预算 // input_ids.numel()` 计算可以保留激活的末尾文本层数，上限为全部文本层。`input_ids` 包括 padding。例如每卡 96 行、填充到 200 个 token 时，160000 可保留 8 层。长批次自动减少保留层数。生成、参考模型和已关闭重算的层沿用原设置。日志 `efficient_logps/retained_layers` 记录实际跳过重算的层数。设置为 `0` 或移除该变量即可关闭。

预算的单位是填充后 token 数乘层数。显存占用还受上下文长度、模型结构、并行方式和优化器影响。换数据或分布式配置后要重新测，尤其要覆盖长音频和长回答。核对每秒完成训练的回答数、生成 token 数、各卡峰值和分配重试，再决定是否增加预算。

启用 `AUDIO_ENCODER_BATCHING=1` 时，可单独试 `AUDIO_SKIP_FROZEN_BACKWARD=1` 并传 `--vit_gradient_checkpointing false`，避免框架强制给冻结卷积的输出加梯度。只有音频 Transformer 层全部冻结、`proj1` 权重可训练且进入音频层的张量无梯度时，才省去人为添加的输入梯度。音频投影照常训练。批次里有需要梯度的 SEP、卷积或音频层时保留反向传播。回退时移除该环境变量并恢复原来的 `vit_gradient_checkpointing` 设置。

**验证收益**。从 worker 入口开始采样到清理退出，按每卡采样间隔加权后对设备取均值。另列 CPU 预处理、排队、启动、训练和退出耗时。比较吞吐时按实际处理量除以对应窗口的墙钟时间。旧版对照可独立运行或复用留存的同配置结果。核对代码、输入、权重、卡型、卡数、种子和步号，单独标出异机、缓存差异、短对照和数值偏差。启动前的校验仍然执行，训练任务无需等待旧版跑完。

## 统计口径

所有计数和计时默认属于**当前 rank、当前日志区间**，不是累计到当前 step 的值。

| 字段 | 含义 |
| --- | --- |
| `timestamp` / `rank` / `step` / `updates` | Unix 时间戳、rank、当前优化器步数、本区间更新次数 |
| `samples` / `microbatches` / `sources` | 实际训练的样本数、微批次数、各数据来源的样本数 |
| `audio_seconds` | 所有音频槽位经过波形增强后的实际音频秒数 |
| `interval_wall_s` | 两次性能日志之间的墙钟时间；如期间执行验证或保存，也会计入 |
| `samples_per_s` / `audio_seconds_per_s` | 当前 rank 的真实样本／音频秒吞吐 |
| `batch_fetch_s` / `batch_fetch_fraction` | Trainer 获取本次梯度累积所需 batch 的时间及占区间比例；包含等待预取、CPU→GPU 传输及 batch token 计数，不是纯磁盘 I/O 时间 |
| `decode_s` / `wave_augment_s` | 本区间已训练样本的解码重采样／波形增强累计耗时 |
| `encode_s` | tokenizer、音频特征提取及 SpecAugment 的累计耗时 |
| `prepare_s` / `prepare_cpu_s` | worker 处理已训练样本的累计墙钟／进程 CPU 时间；多个 worker 并行，不能直接与训练墙钟相加 |
| `prepare_max_s` | 当前区间最慢单条样本的准备耗时 |
| `collate_s` | 已训练 batch 的 collator 累计耗时 |
| `forward_backward_host_s` | 包装 `training_step` 测得的主线程累计耗时，包含前向、反向及内部同步，不含外层 optimizer.step |
| `forward_backward_cuda_span_s` | CUDA event 测得的前向／反向流时间跨度，包含 kernel 间的空隙和通信等待，不能当作 GPU 忙碌时间 |
| `update_wall_s` | step begin 到 step end 累计耗时，包含梯度累积和优化器更新；取 batch 通常在 step begin 之前 |
| `tokens` / `tokens_capacity` | attention mask 中有效位置数／组批后的总位置数，包含音频占位 token |
| `supervised_tokens` | labels 中不为 `-100` 的 token 数 |
| `audio_frames` / `audio_frames_capacity` | 提供 feature attention mask 的模板中，有效音频帧数／组批总帧数 |
| `*_padding_fraction` | padding 占比，用 `1 - 有效数 / 总容量` 计算 |
| `tokens_max_length` / `audio_frames_max_length` | 区间内最大组批序列／音频特征长度 |
| `cuda_allocated_gib` / `cuda_reserved_gib` | 当前实际分配／缓存保留显存，GiB |
| `cuda_peak_allocated_gib` | 当前进程启动以来的峰值实际分配显存，GiB |
| `loss` / `grad_norm` / `learning_rate` | 对齐同一 step 的 ms-swift 训练指标 |

CUDA event 只在日志区间结束时同步，不在每个微批次强制同步。GPU CSV 是设备级采样；如同卡另有任务，利用率和显存会混入其他任务，因此性能对照必须独占 GPU。

比较多卡吞吐时，先对齐各 rank 的 step 区间，用总样本数或总音频秒数除以最慢 rank 的区间墙钟时间。不要把某个 rank 的音频吞吐直接乘 world size，也不要拿 Trainer 按静态 batch 推算的 `train_samples_per_second` 代替真实计数。

通过启动器训练时，W&B 保留 `perf/rank0/*`，并在各 rank 的执行标识 `session`、进程数、步数及更新区间一致后写入 `perf/global/*`。缺少 rank 时等待下一轮采集。旧日志没有执行标识时只保留原指标。`audio_hours_per_gpu_hour` 为全局音频秒吞吐除以训练进程数，适用于每卡一个进程。补零率按所有 rank 的有效帧和容量求和后计算。`slowest_rank`、`interval_skew_s` 和 `max_batch_fetch_fraction` 分别表示区间墙钟耗时最大的 rank、最长与最短耗时之差、最高取数时间占比。排查慢卡时还要结合各节点 GPU 记录和通信时间线。

在线记录器只读取 `logging.jsonl`、`performance-rank*.jsonl` 和自定义 JSONL 新增的完整行。自定义事件保留原文件行号。原生 Trainer 和并行训练子目录的历史文件未变化时跳过解析。读取位置只保存在记录器进程内。发现文件被替换或缩短时会重新读取。记录器重启、训练结束核对和手动补录都会读取完整日志，已上传的事件按内容去重。

注册音增强的统计只计实际训练的主 `enrollment` 槽，同一槽多次限幅只记一次。`perf/global/enrollment_guard_rate` 和 `enrollment_zero_speech_rate` 以主注册音数为分母，`enrollment_sir_clamp_rate` 以混入串音次数为分母，`enrollment_crop_fallback_rate` 以裁剪次数为分母。分母为零时不报比例。`enrollment_source/<dataset_id>/guard_rate` 给出各来源保护比例。`enrollment_snr_*` 按保护后语音强帧电平与新增内容最响 100 ms 的比值分桶计数，分别为低于 10 dB、10 至 20 dB、至少 20 dB 和未添加干扰。零参考语音另计。原始背景包含在参考里，统计无法判断原始注册人身份。

## 本次 Qwen3-ASR 配方调整

在双 A800 80GB、相同模型和在线增强下，排除前 10 步启动阶段的 80 步对照结果：

| 设置 | 实际样本/秒 | 音频秒/秒 | GPU 2 / 3 平均利用率 |
| --- | ---: | ---: | ---: |
| 每卡 4，累积 2，开启 checkpointing 和 unused 参数扫描 | 18.91 | 97.73 | 43.6% / 33.2% |
| 每卡 4，累积 2，关闭上述两项 | 31.73 | 164.01 | 43.7% / 60.3% |
| 每卡 8，累积 1，关闭上述两项 | 50.09 | 258.17 | 59.5% / 64.2% |

数据等待占比仅 0.1%–0.3%，没有通过增加 worker、缓存音频或关闭在线增强来换取吞吐。第一组与第二组所有已记录 loss 完全一致。第三组改变了动态组批边界，实际样本数稍有差异，因此同时报告按实际音频秒数归一的吞吐。

[原生配方](../../examples/train/qwen3-asr/README.md)采用第三组设置。通用模型的 checkpointing 和 batch 默认值不因此改变。显存较小的设备可降低 YAML 的 `batching.max_samples`、相应修改 `per_device_train_batch_size`，并按需要开启语言模型 checkpointing；冻结的音频塔保留 `vit_gradient_checkpointing=false`。

## 定位瓶颈

起训前先写清三个问题。要验证什么假设？什么结果算通过？到哪一步或出现什么结果就提前停？拿到足以回答问题的结论后及时收卡。

`open-audio-llm train diagnose --attempt <执行目录> [--after-step 1000]` 只读本地记录，输出 JSON。吞吐按完整区间的总音频秒数除以各区间最慢 rank 墙钟的总和。`--after-step` 只保留起点不早于指定步数的区间。缺卡和区间不匹配不计入吞吐。没有会话标记的旧日志仅在没有此前训练会话且 `args.json` 记录了总进程数时汇总。

`gpu_session` 按 `status.json` 的 `started` 切分本轮，运行中截至当前，结束后截至 `ended`。`nvidia-smi` 时间通常没有时区。若 `effective.yaml` 未记录节点的 `TZ`，请确认训练节点时区后加 `--gpu-timezone UTC` 或 `--gpu-timezone Asia/Shanghai`。诊断机时区不参与推断。`--after-step` 仅筛选性能区间。

- `requested` 列出申请的 `worker_spec` 和节点数。`visible_per_node` 来自 `runtime.gpus`，`processes_per_node` 来自 `runtime.distributed.processes`，ACP 启动时核对每卡一个进程。`sampled_devices` 是最近一小时采到的不同设备 UUID 数。按节点核对文件名、设备编号和 UUID，减少可见设备不会改变申请规格。ACP 申请或运行布局缺失、本轮心跳或性能日志中的 `world_size` 与布局冲突时返回未知。
- `samples` 和 `mean_utilization_pct` 汇总本轮可识别的采样。`minute_means_pct` 按时间列出最近 60 个已结束的自然分钟，每个设备每秒都要有一次有效读数。缺样分钟显示 `null`。`complete_minutes` 是完整分钟数。只有 60 个分钟的作业均值都严格低于 30% 时才提示 `gpu_below_30_pct_for_60_minutes`。中途有一分钟达到 30% 就中断连续计数。
- `state: unknown` 时看 `reason`。运行时间不足、时区或设备数不明、采样中断、重复和日志过期都无法确认连续低利用率。采样定时漂移跨过整秒也会导致缺样。先核对日志、心跳、取数和保存进度，再由作业负责人决定缩卡或撤下空等作业。诊断命令不会操作作业。

`findings` 用于排查。最慢取数占比中位数达到 20%、最大与平均 token 量之比中位数达到 1.15、填充达到 20%、含保存后开销的区间每步中位耗时达到其他区间的 1.5 倍都会提示。运行中的心跳超过 180 秒时还要核对保存和验证。GPU CSV 统计全部设备采样，包含续训前和其他共用进程的活动，平均利用率低于 70% 时建议检查 CUDA 时间线。这些提示不改变任务状态。

先分清每步的时间是花在 GPU 计算、等数据，还是 GPU 空等上，再决定优化什么。只看某一侧会误判：

- **不要把 rank 主进程 CPU 接近 100% 当成 CPU 瓶颈。** CUDA 同步是在 CPU 上原地空转等待，同样会把 CPU 占满。`forward_backward_host_s` 也包含这些等待。
- **每一步开头有一次跨卡对齐。** transformers 每步会 `gather` 一次监督 token 数，DeepSpeed 吞吐计时器又会在 forward 开头同步，所以最慢 rank 取数据的耗时会落到所有 rank 头上。要看的是每个日志区间里**最慢 rank** 的 `batch_fetch_s`，不是平均值。
- **按训练阶段分开比较。** 数据 worker 的缓存要经过一段时间才能热起来，开头几百步和稳态的耗时差别很大。对照时分开比较第 1–100 步、热身阶段和稳态，不要只看前几百步。
- **单卡计时不能推算整步提速。** GPU 计算省下的时间，可能被等数据、通信或空泡吃掉。

| 现象 | 说明 | 手段 |
| --- | --- | --- |
| 每步耗时明显大于 `forward_backward_cuda_span_s`，最慢 rank 的 `batch_fetch_s` 大 | 等数据 | 用 py-spy `record --idle` 同时采样所有 rank 和数据 worker |
| 每步耗时约等于 `forward_backward_cuda_span_s` | GPU 侧（计算、通信或空泡） | `--torch_profile_steps` 采时间线 |

`--torch_profile_steps 第一步 最后一步` 会在这几次参数更新期间，为每个 rank 写一份只含 CUDA 活动的时间线（训练输出目录下的 `torch-profile-rankN.json.gz`）。不记录 CPU 算子，避免拖慢主机、放大 kernel 间隙。用下面的命令汇总：

```bash
python scripts/analyze_cuda_trace.py <输出目录>/torch-profile-rank0.json.gz --updates <采样的更新次数>
```

它会给出：每步 GPU 忙碌时间（所有 stream 的并集）、NCCL 时间及其中没有与计算重叠的部分、各类 kernel 的耗时，以及最长的空闲间隙和它们前后的 kernel。NCCL kernel 的耗时包含等待其他 rank 到齐的时间。看各 rank 中 NCCL 时间最少的那个，才更接近纯通信时间。

## Qwen3-ASR 推荐的提速设置（2026-10）

ACP 单节点 8×A800，ts-robust v7set4c 配方，每卡 batch 12、梯度累积 2，与 029 使用同一批次序列：

| 项 | 029（原设置） | 新设置 |
| --- | ---: | ---: |
| 第 1–100 步 | 11.7 分钟 | 1.7 分钟 |
| 第 1–1000 步合计 | 31.3 分钟 | 12.5 分钟 |
| 第 1001–1500 步每步 | 1.176 s | 0.746 s（1.56×） |
| 显存峰值 | 41.9 GB | 29.9 GB |

第 1–500 步 loss 与 029 的平均相对差为 0.014%，最大 0.69%。

新设置（在已有的 `--audio_encoder_batching true`、`--supervised_head_loss true`、关闭 gradient checkpointing 基础上）：

- `--use_liger_kernel true`：文本解码器换成 Liger 的 RMSNorm、SwiGLU、RoPE kernel（#69）。
- `--packed_text true`：每个 microbatch 拼成一行，不再填充，文本解码器走 FlashAttention-2 varlen（#69）。需要 flash-attn 2.8.3。
- `--dataloader_num_workers 20`：稳态下每条样本准备约 0.1 s，主要在等 I/O，20 个 worker 留有余量。worker 数不改变训练数据。
- 代码层面已默认生效：按样本读音频时不再列整个目录（#70），音频编码器和监督头不再强制 CPU 等 GPU（#72）。

`--use_liger_kernel` 和 `--packed_text` 会改变 BF16 数值舍入。新实验只和同样开着这两项的实验比较，在开始一个新系列时一起打开。

剩余可优化空间（第 1201–1203 步的 CUDA 时间线）：

- 每步 GPU 空闲约 19%。
- 梯度 AllReduce 与计算完全串行，纯通信约 56 ms/步，另有 35–60 ms 是等其他 rank 到齐。
- 小 microbatch 的文本解码器前向受 CPU 下发速度限制，约 44 ms/步。

证据和后续对照记录在 `runs/train-speed-20261019`（08、10）。
