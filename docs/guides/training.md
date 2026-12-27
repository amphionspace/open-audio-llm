# 训练入口与复现

训练直接从 Catalog 在线构造数据，运行参数集中在 [YAML 配置](../../examples/configs/README.md)。先填写模型、Python、GPU 和数据路径，预览确认后启动：

```bash
open-audio-llm train --config examples/configs/train/sft.yaml --dry-run
open-audio-llm train --config examples/configs/train/sft.yaml
open-audio-llm train --config examples/configs/train/grpo.yaml
```

SFT 的冻结范围通过 `task.arguments` 中的 `--freeze_vit`、`--freeze_aligner`、`--freeze_llm` 配置。阶段切换先按 [模型配置](../../examples/configs/model/merge-lora.yaml) 合并 adapter，再将下一阶段模型路径写入配置。

Qwen3-ASR 的 SFT 在读取样本时提取音频特征。多进程加载时使用默认的 CPU 提取。要在 GPU 上提取，请在 `runtime.environment` 显式设置 `AUDIO_FEATURE_DEVICE: cuda`，同时设置 `--dataloader_num_workers: 0`。按相同方式编码验证集时，`--dataloader_eval_num_workers` 也须为 0 或留空。GRPO 在训练进程中编码，可以配合多进程读取使用 CUDA。

GRPO 使用普通 Catalog 配方，不支持 SFT 的 samples/reps、动态 batch 或 SpecAugment；示例显式使用 vLLM server。先启动 [rollout 配置](../../examples/configs/rollout/vllm.yaml)，两者使用不同 GPU。验证全局 batch 必须能被 `--num_generations` 整除。

ACP 提交 SFT 或 GRPO 前会静态检查训练器能否在 Swift 解析参数后复查权重来源。若工作目录和包搜索路径中找不到训练器，请把 `runtime.pythonpath` 指向节点可读的源码根目录（通常为仓库的 `src`）。设置 `PYTHONSAFEPATH` 时，须保证包含和排除工作目录都能找到同一份代码，避免不同 Python 版本选中不同的包。用 `--dry-run` 查看 `--checked-package`，节点会在启动前核对实际加载目录。遇到 `Swift trainer lacks the weight source check` 或节点不识别 `--checked-package`，请为新任务同步训练器和启动器，保留旧任务的冻结目录。

独立 server 和训练端使用[统一的 vLLM 0.32 环境](../get-started/installation.md#vllm-serving-环境)和 `ms-swift==4.6.2`。按安装指南从仓库根目录安装项目后，示例配置通过 `OPEN_AUDIO_LLM_ENABLE_EXPERIMENTAL_VLLM_REGISTRY=1` 启用 `AudioLLMForConditionalGeneration`，按 checkpoint 的音频塔和连接层展开每个音频占位符。服务默认仅监听 `127.0.0.1`。

使用项目内置的 GRPO rollout 时，数据配置中的 `rollout.engine` 设为 `vllm`，训练参数 `--use_vllm` 保持 `false`，避免同时启动 ms-swift 自带的 rollout。两种模式都会在启动训练前检查 `runtime.python` 中的 vLLM 版本，即使配方省略了 `task.backend`。

使用 `grpo` 采样计划时，DataLoader 在一批内只渲染一次重复的采样位置，每条回答仍有独立的消息和标签。内置 vLLM 对消息和单段内嵌 WAV 都相同、没有额外参数的普通 ASR 请求只编码一次模板，按原顺序分配独立采样结果。训练时仍逐条编码回答。Qwen3-ASR 模板在同一轮生成与训练编码之间复用内嵌 WAV 的解码结果和相同波形的 Mel 特征。启用 `dither` 时逐条编码并重新提取 Mel。缓存随本轮编码结束而释放。

原生 Transformers 5 Qwen3-ASR 在 `GRPO_EFFICIENT_LOGPS=1` 下，如果策略和参考模型的音频塔与连接层参数完全相同、冻结且没有 dropout，策略前向可以复用同一微批的参考音频投影，命中时记录 `efficient_logps/shared_audio`。输入变化、权重更新或解冻时重新计算。动态采样数、序列并行、DeepSpeed 和 FSDP 不使用此优化。

原生 Qwen3-ASR 和旧版 `qwen-asr` 都可显式设置 `GRPO_COMPLETION_LOGITS=1`。批内提示长度差距大时，按 `completion_mask` 选取预测回答的隐藏状态，再计算词表分数，降低显存峰值。命中时记录 `efficient_logps/completion_logits`。需同时开启 `GRPO_EFFICIENT_LOGPS=1`，使用带 padding 的单次策略更新。DeepSpeed 仅支持旧版 `qwen-asr` 的 ZeRO-1。动态采样数、序列并行和 FSDP 沿用原路径。投影矩阵形状变化可能影响 BF16 舍入和后续随机采样。

调优短音频 GRPO 时，先固定卡数、`--num_generations` 和每次更新的回答总数。显存充足时，可将 `--per_device_train_batch_size` 从 8 提到 16，同时将 `--gradient_accumulation_steps` 从 2 降到 1。也可试用 `--gradient_checkpointing false` 和 `--vit_gradient_checkpointing false` 减少反向传播时的重算。用长音频和最长回答检查显存峰值，再比较预热后的端到端回答数/秒。微批变化可能影响浮点舍入和后续采样。

两端使用同一份模型、`--model_type audio_llm` 和 `--truncation_strategy delete`。调大上下文时，同时修改两端的 `--max_length` 和服务端的 `--vllm_max_model_len`，为展开后的音频和生成内容预留空间。

通用 Audio-LLM 的 `qwen3asr` 音频塔在上述环境中使用 Transformers 原生编码器，无需安装 `qwen-asr`。添加独立连接层时，Qwen3-ASR 和 Qwen3-Omni 音频塔都输出原始 `d_model` 维特征，连接层的 `input_dim` 应与它一致。

已将单层 Qwen3 解码器分别接到 `identity` 和 Qwen3-ASR-0.6B 音频塔，用合成 WAV 验证单段、双段 `/infer/` 请求，以及一张卡训练、另一张卡运行独立 server 的一步 LoRA GRPO 训练。该验证未覆盖多卡训练或 Omni 独立服务。

```bash
open-audio-llm rollout --config examples/configs/rollout/vllm.yaml
open-audio-llm model --config examples/configs/model/merge-lora.yaml
```

### TS-ASR 提示

TS-ASR 样本的 system 来自 `tsasr/ts_prompt.py` 的 `TS_SYSTEM`（"Transcribe only the enrolled speaker. Output nothing if they do not speak."，2026-11-06 起），有热词时另起一行 `Hotwords: ...`。注册长度不写进提示，由请求的 `enroll_seconds` 决定。

### 说字写法 think（SFT）

数据配置写 `think: {files: [...], explained_prob: 0.5, ordinary_prob: ..., empty_prob: ..., uncovered_prob: ...}` 后，Qwen3-ASR SFT 的部分样本在答案前带一段 think（`data/think.py`）。

- **数据来源**：`files` 列出 `context_correction_clean_zh@think-v1-20261112` 中各来源的 `think.jsonl.gz`。
  - 每行按 `(dataset, record_id)` 对应一条训练记录，`dataset` 必须是某个训练来源的 `<dataset>@<version>`（清洗后的派生版本）。名字对不上时直接报错，以免指错版本。
  - 有 think 文本的记录以 `explained_prob` 的概率开 think，例如 `zha 这个音，说话人说是「这是山楂的楂」，写作「楂」。`。
  - `think_on: false` 的记录只按 think 关训练：说明不确定，或扫描标出、可能仍在讲写法的。
  - 这些来源里文件没列出的中文 ASR / TS-ASR 记录，以 `ordinary_prob` 的概率开 think，内容是固定句 `这段没有说明字怎么写。`。
  - 扫描没覆盖的 ASR / TS-ASR 记录（没有 think 文件的来源，以及中文以外的语种）以 `uncovered_prob` 的概率开 think，内容同样是固定句，答案照常转写。
    默认 0。不开的话，think 开时模型只见过扫描过的中文来源：think 开检查里英文把转写写进 think、答案留空，Common Voice 中文 11% 答案为空。
    只在没有 think 文件的中文来源不会讲字怎么写时使用（扫描没覆盖朗读类就是这个原因），否则会教模型对真有说明的录音写"没有说明"。
  - 例外是答案为空的 ASR / TS-ASR 样本（在线混音的目标缺席和纯噪声，以及无语音数据池）：任何来源、任何语种都以 `empty_prob` 的概率开 think，内容是同一固定句，答案仍为空。
    默认 0。不开的话，think 开时模型从没见过"想完以后不输出"，遇到静音和目标缺席会更倾向于写出文字。
- **格式**：think 关的样本与原来完全相同，答案是 `language X<asr_text>文本`；think 开时答案前加 `<think>\n…\n</think>\n\n`。
  开头的 `<think>\n` 不计 loss，相当于预填在提示里。所以模型只在提示以 `<think>\n` 结尾时才写 think，不预填时照旧直接转写，现有服务和评测不受影响。
- **取值**：`ordinary_prob` 按"普通 think 开样本数 ≈ 说明样本数的几倍"来定，不要和 `explained_prob` 取一样的值。
  有说明的记录只有约 2,200 条，普通中文记录有上千万条；概率相同时，think 开的几乎全是固定句，模型会学成一律写固定句。
  这样定也让"开 think"本身不等于"有说明"。
- **训练目标**：用 sample-mean 目标（`objective.sample_mean`）时：
  - 带 think 的样本不做 replay KL，因为冻结的基座没见过 think；
  - `separate_prefix` 的前缀只含 `language X<asr_text>`，think 与转写一起平均；
  - 日志多一项 `ce_think`。
- **适用范围**：只用于 SFT 训练集，验证集和 GRPO 不加 think。

### 成对相似嗓音损失（SFT）

数据配置写 `objective.paired_lookalike: {weight, prob, top: 4, margin: 2.0, gap: 20.0}` 后：
- **生成孪生题**：在线混音的目标在场样本以 `prob` 的概率得到一条"孪生注册"。它取自相似嗓音表里与原注册最近的前 `top` 个同语料说话人，按原注册的方式处理，并截成与原注册相同的长度。
- **计算成对损失**：训练时把这些样本的注册 Mel 换成孪生注册，再前向一次，只读决定出不出字的那个 token。损失要求同一混合段在孪生注册下输出 ` None`、在真注册下出字（两边各留 `margin` 的余量），并且孪生的 None 领先量比真注册高出 `gap`。达到后不再继续推开，避免把真注册的 logit 推到失控（`integrations/ms_swift/paired_lookalike.py`）。

损失按监督 token 数归一，`weight` 为 1 时，每对相当于两边各多一个监督 token。

前提条件：
- 要求 SFT 开启 `--supervised_head_loss`，不能开 `packed_text`。可以与联合 MTP 同时使用，从带 MTP 的 checkpoint 继续训练时用 `--joint_mtp_init` 加载它的 `mtp/`。
- 干扰源里要登记同语料的相似嗓音表，例如 `/workspace/data/lookalike/v2-samecorpus-20261108/`，做法见 `runs/whitebox-20261107/tasks/11-lookalike`。

训练日志里的 `pair_twin_none` 和 `pair_present_speaks`，分别是孪生题输出 None、真注册出字的比例。依据见白盒 task 12。

### Qwen3-ASR GRPO

Qwen3-ASR（`--model_type amphion_asr_1.7b`）用 `--reward_funcs qwen3_asr_accuracy qwen3_asr_presence qwen3_asr_hotword qwen3_asr_format`，奖励按模型原生输出 `language X<asr_text>文本` 计算。数据配置里有三项相关设置：

- `grpo` 一节：按 SFT 回放配方的来源比例抽 `prompts` 条 prompt。
  - `mined` 列出挖掘计划，格式为 `{plan, share}`，由 `python -m open_audio_llm.scripts.grpo_mining` 生成，按 `share` 混入。
  - `mined_only` 中的来源只经挖掘计划进入训练。
  - `context_targets`（可选）是一组 JSONL 文件，每行 `{source, record_id, targets}`，给出这条记录的上下文纠偏目标。每个目标写成 `{start, text, alt}`：`text` 在参考转写第 `start` 个字符处，`alt` 是上下文排除的易混写法，不知道时写 null。
    - 列出的记录在 `grpo_meta` 里多一项 `context_targets`。
    - 奖励 `qwen3_asr_context` 只给这些 prompt 计分：先把输出和参考答案按单位对齐，再到每个目标所在的位置读输出。写对记 +1，写成 `alt` 记 −1，其他记 0，最后按目标取平均。
    - 其余 prompt 返回 None，不计分。
    - 只在目标所在的位置读，是因为说明原话会重复这个字（“织是纺织的织”）；只查“输出里有没有这个字”，转写说明本身就会被算成改对。
  - 关闭 `--log_completions` 时跳过日志专用的提示重编码与跨卡文本收集。开启时，`completions.jsonl` 和 W&B 表多一列 `grpo_meta`（JSON 字符串），记录每条 prompt 的来历，供事后按计划、来源或混音方式切分 rollout。
    - `origin`：`replay` 或挖掘计划（`<任务目录>/<计划名>`）；
    - `source`、`record_id`、`draw`：来源、记录和抽样三元组，可用 `draw` 复现同一段音频；
    - `task`、`target_empty`：任务和参考是否为空；
    - 在线混音时另有 `enrollment`（时长、污染用的片段）和 `mixture`。`mixture` 包括类型（`absent`/`present`/`nonspeech`/`scene-*`）、时长、前后留白、干扰片段及其是否取自相似说话人表（`lookalike`）、其他人说话总时长。
- `objective.presence_contrast: true`：一组采样全部判错“该不该出字”时，组内最后一条换成参考答案。否则这组优势全为 0，得不到梯度。
  - 如果每卡一次生成的样本数（`per_device_train_batch_size × steps_per_generation`）不能被 `num_generations` 整除，同一组会跨卡。各卡按 rank 顺序汇总输出文本、参考答案和结束 token，仅最后一条样本所在的卡执行替换。组内没有正常结束的样本时不替换。每卡持有完整组时不额外通信。
- `rollout: {engine: vllm, gpu_memory_utilization: 0.25, max_model_len: 4096}`：rollout 改由训练进程内的 vLLM 解码。
  - 策略模型自己的音频塔按训练模板算出音频 embedding，vLLM（`Qwen3ASRTargetSOTForVLLM`）只解码文本；每次优化器步后同步文本权重。
  - 普通 ASR 全参策略可使用 vLLM 0.32.0、Transformers 5.19 和 ms-swift 4.6.2。按[安装说明](../get-started/installation.md#qwen3-asr-普通语音训练)转换旧 checkpoint，将 `--model` 指向新目录，保留 `--model_type amphion_asr_1.7b` 和 `register_qwen3_asr.py`。使用原生音频塔，不开启旧版音频并行、批处理、Liger 或联合 MTP 扩展。
  - TS-ASR、Target SOT 的 SEP 路径仍依赖 `qwen-asr==0.0.6` 和 Transformers 4.57.6，不能在该旧训练栈启用进程内 vLLM。独立 server 示例使用通用 Audio-LLM 后端，不等同于此处的策略音频塔路径。
  - `--use_vllm` 保持 `false`。
  - 进程内 vLLM 使用 `--seed` 加全局 rank 作为随机种子。`--temperature` 取值为 `0.01` 到 `2.0`（含边界）；温度为零时无法成组随机采样，更小的正温度会被 vLLM 0.32 调高，与训练计算概率时的温度不一致。
  - 建议加 `--log_rollout_offpolicy_metrics true`，记录 rollout 与策略的偏离。
  - 旧版 `qwen-asr` 的 Transformers rollout 默认沿用模型配置。若 `text_config.use_cache=false`，生成每个 token 都会重算前缀。省略 `rollout` 且 `--use_vllm false` 时可设 `GRPO_HF_KV_CACHE=1`，仅在本地生成时启用 KV cache、只投影最后一个位置。训练和参考前向保持原有缓存设置。BF16 随机采样可能与关闭缓存时不同，复现实验时固定该开关。多卡、长音频和长回答需单独检查 KV cache 的显存占用。
  - 开启该开关后，本轮生成和训练编码共享音频预处理和确定性的提示分词。配合 `AUDIO_FEATURE_DEVICE=cuda` 时，Mel 缓存在当前 rank 的 GPU 上，减少重复传输，会额外占用显存。严格模式下，完全相同的普通单段 WAV 请求只渲染一次，再按原顺序恢复每条回答的独立输入。默认 `Qwen2TokenizerFast` 批量解码未结束回答的末尾 20 个生成 token，按原规则匹配停止字符串。自定义停止条件、按 token ID 停止或启用文本清理时沿用原实现。
  - 2026-11-02 的检查：
    - 同一权重下贪心输出 77/80 条与 transformers 逐 token 相同，不同的 3 条都是 TS 长输出。
    - 采样 token 的 logprob 与策略 teacher forcing 平均绝对差 0.003。
    - 4 卡训练每步从约 75 s 降到 7–10 s。

### 联合训练 MTP 的投机解码

- 2026-11-15 起，MTP 是本项目训练和交付的必选配置，不再作为可选项或实验变量。
- 训练：SFT 和 GRPO 都开联合 MTP，产出的 checkpoint 带 `mtp/`。参数沿用已验证的配方：
  - SFT 用 `--joint_mtp_weight 0.1`、`--joint_mtp_steps 3`、`--joint_mtp_step_decay 0.8`、`--joint_mtp_lr 1e-4`（v61 起），需要 `--supervised_head_loss`；
  - GRPO 同样的权重、步数和衰减，`--joint_mtp_lr 1e-5`（v16），不能开 Liger。
- 起点带 `mtp/` 时用 `--joint_mtp_init` 接上；起点没有时，从最近的带 MTP 的 checkpoint 借 `mtp/` 初始化。
- 交付包带 `model/mtp/`，服务默认开投机解码（EAGLE 提议器，`num_speculative_tokens` 2）。部署 checkpoint 的评测用同一服务配置。
- 校验是贪心的，分数不应改变。交付前要实测接受长度，明显低于来源模型时补训 MTP。

`--joint_mtp_weight` 训出的 checkpoint 带 `mtp/`，它本身就是 vLLM 0.32 服务的草稿目录（`save_mtp` 写入一层 Qwen3 的配置，架构 `EagleQwen3ASRMTP`，类在 `src/open_audio_llm/tsasr/vllm_mtp.py`，插件注册）。旧 checkpoint 先用 `write_vllm_config` 补配置。服务加：

```
--speculative-config '{"method": "eagle", "model": "<checkpoint>/mtp", "num_speculative_tokens": 2}'
```

用 `open-audio-llm serve` 起普通识别服务（`AMPHION_TSASR_INSERT_SEP` 关）时，还要设 `OPEN_AUDIO_LLM_ENABLE_MTP_DRAFT=1`：插件注册草稿，并把目标换成仓库里的 Qwen3-ASR 类（带 EAGLE 提议器需要的接口，SEP 关时就是普通识别，与交付包的运行时相同）。TS 服务（SEP 开）已经会注册，不用另设。

走 EAGLE 提议器而不是 vLLM 的 `mtp` 方法：后者只认 `MTPModelTypes` 和 Qwen3-Next 的层。embed_tokens 与 lm_head 共享目标模型的，草稿只用文本 embedding，与训练一致。v16 avg3 实测（`runs/joint-mtp-spec-20261107/`）：k3 每次校验接受 3.62 个 token，单路普通 ASR 均值 103→63 ms，推荐 k2。

### 投机解码草稿头（MTP）

`--draft_head_steps N`（N>0）冻结 Qwen3-ASR，只训一层 EAGLE 草稿头，供 vLLM 投机解码使用。草稿头按 N 步展开，第 k 步的损失权重为 `--draft_head_step_decay` 的 k−1 次方（默认 0.8）。只支持 SFT 数据配置，不能与 `supervised_head_loss` 或数据 objective 同用。

- 架构 `--draft_head_arch`：
  - `eagle1` 读最终 norm 输出，对应 vLLM 的 `eagle`。
  - `eagle3` 融合第 2 / 14 / 25 层隐状态，对应 vLLM 的 `eagle3`。
- 训练目标 `--draft_head_targets`：
  - `reference` 用数据标注。
  - `greedy` 先用冻结模型贪心重写目标，每步慢数倍。
- 从已有草稿头续训：`--draft_head_init <model.safetensors>`。
- 产物：每个 checkpoint 下的 `eagle/` 是 vLLM 草稿目录。服务加 `--speculative-config '{"method": "eagle3", "model": "<checkpoint>/eagle", "num_speculative_tokens": 3}'`。
- 校验是贪心的，主模型输出不变。草稿头读的是骨干隐状态，换骨干要重训，否则接受率下降。
- 实验记录：`runs/mtp-draft-head-20261031/`。
  - 选定 EAGLE-3、k=3。
  - 10000 步草稿头：普通 ASR 单路均值 100→67 ms，TS 83→64 ms。

新执行自动分配 `attempts/编号`。恢复失败执行必须显式指定已有记录，且任务声明支持恢复；完成记录不会默认重跑。训练的模型/优化器恢复路径写在 YAML 的 `--resume_from_checkpoint` 中，不接受环境或 CLI 覆盖。只保存模型时，须作为新训练初始化，不能宣称恢复优化器。

Python 训练任务启动时，`status.json` 的 `runtime` 记录训练解释器、Python 版本、关键依赖版本、实际解析到的项目路径和脚本摘要。来自 Git 工作树时会尝试记录提交和源码目录是否有改动。安装包可用 `distribution_sha256` 对照安装清单。恢复前的记录保留在 `history` 中。采集失败时记录 `runtime.error`，训练照常进行。

普通 Catalog SFT 和 GRPO 恢复训练时会检查 `trainer_state.json`、`optimizer.pt` 和 `scheduler.pt`。轻量上传的 checkpoint 即使带有步数记录，也可能缺少优化器和调度器。此时请用 `--model` 初始化新训练，或取回完整 checkpoint。DeepSpeed 和 FSDP 沿用各自的恢复流程。

GRPO 在数据、种子、并行度和批次配置不变时，默认接续原来的 prompt 采样顺序和组内位置。未保存的 rollout 会用恢复后的模型重新生成，不保证生成内容逐字相同。显式设置 `--ignore_data_skip true` 时不恢复采样位置。

训练和评测必须启用 CPU W&B 记录器。默认 entity 为 `1016097967-amphion`，project 为 `open-audio-llm`。记录器启动失败或启动核验超时时，主任务继续执行。结束后请检查 `status.json` 的 `tracking` 字段，未核实的记录按[实验指南](experiments.md)补录。

历史 2026-09-11 GRPO 检查使用 Python 3.11.15、torch 2.10.0+cu128、Transformers 4.57.6、ms-swift 4.1.1、TRL 0.29.1、DeepSpeed 0.18.9、PEFT 0.18.1。单卡 ZeRO-2 LoRA 完成 2 步，loss 为 0.707788 / 0.710823；168 个 adapter 张量发生变化。历史本地生成验证不代表新的 vLLM rollout 已完成端到端验证，也不代表识别能力提升。

## 数据重复与拟合检查

小而重要的真实数据（例如真实会议）最容易被反复训练到背熟。2026-10 的 Diarization 主线就是这样：AliMeeting / AISHELL-4 在起点之前已经被听了 35 / 42 遍，训过的窗口 cpER 6–7，没训过的 18–24，见[复盘](../experiments/2026-10-30-real-meeting-memorization/README.md)。

**每轮重复遍数**：从训练执行的 `artifacts/data-preflight.json` 读出每个来源的 `quota`，再从 catalog 读出该划分的平均窗长（`duration_hours / records`）：

```text
某份内容每轮被听的遍数 = Σ（步数 × 全局 batch × quota / 全部 quota 之和 × 平均窗长）÷ 这份内容的音频总时长
```

求和覆盖同一份内容的所有来源条目：不同窗长、声道视角、加噪或远场模拟版本都算同一份内容。逐条记录数不能代替音频时长，因为同一段音频切成几种窗口，记录数会成倍增加。累计遍数沿 `--model` 的起点链逐轮相加。

重复遍数是超参数，不设固定上限，由下面的评测来反映。

**拟合检查**：作为选模面板的一部分，每个候选点都评，评测服务和打分口径都与选模相同。评两组数据：
- 训过的数据：按固定种子抽样，数量与 dev 同量级，打分后剔除训练时排除的记录；
- 同构建、整条模型链都没训过的留出数据：用完整集合。

留出数据要确认整条模型链都没训过；只是从当前轮排除的不算。训过的数据错误率明显低于留出数据和 dev，说明模型背熟了这批数据。这时再加同一批数据续训，或只改它的标签、格式、窗口切法，都不会带来新东西。

详细采样和恢复语义见 [在线训练数据](online-training-data.md)，实验组织见 [实验规范](experiments.md)。

## 登记训练配方

标有 `training_scope: control_only` 的执行及其检查点仅限对照和评测，禁止用来登记交付配方。核对各阶段的 `effective.yaml`、`status.json` 和检查点 `SOURCE.json` 时，注意 `audit.waiver` 只表示听审豁免。详见[仅供对照的训练](experiments.md#仅供对照的训练)。

交付的模型要在 Flow「训练配方」登记它是怎么训出来的，供别人按阶段复现。生成和登记用 algo-pipeline 的通用命令，各框架通用（步骤见 algo-pipeline `docs/training-recipe-onboarding.md`，协议见 `docs/training-recipe.md`）：

```bash
cd <algo-pipeline>
<oal-train 的 python> -m algo_pipeline.recipe_build build --config <本仓库>/recipes/<配方>.yaml
python3 -m algo_pipeline.recipe_build register <生成目录>
```

本仓库放两样东西：
- 配方输入：`recipes/<配方>.yaml`，例如 `recipes/amphionasr-1.7b-ar-r7-20261205.yaml`。本框架的数据选择写在数据配置里，所以用 `data.configs` 加 `collect_local_files: true`；有执行记录的阶段写 `attempt_dir`。
- 方法说明：`docs/methods/`，随配方一起登记。
