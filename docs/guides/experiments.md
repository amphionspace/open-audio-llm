# 实验目录与配置规范

已有实验的结果、轨迹、原始证据及对象存储权重见 [2026-10-06 归档](../experiments/2026-10-06/README.md)、[2026-10-08 归档](../experiments/2026-10-08/README.md)。归档是已有产物的只读快照，不是新训练任务。

## 自我迭代流程

每一轮训练或评测都要能回答三个问题：为什么做、结果如何、下一轮因此改什么。

1. **启动前**：在任务 README 写明要验证的假设、相对上一轮改变的唯一或主要变量、停止条件。配置只改这些变量；数据配置的增删（如 `exclude_records`）随执行冻结。交付轮次还要按[交付轮次的做法](delivery-rounds.md)列出每项改动的副作用检查，并设计“去掉一项”的对照组。
2. **训练中**：W&B 同步并核验远端；训练内评测只用选模集，不用对外比较的评测集；核验实际生效的学习率、可训练参数和数据游标，不以配置为准。
3. **训练后标准评测**：对候选 checkpoint 跑两套固定评测并与基线同口径比较：
   - 固定集（338 条，`evaluate-a800`）：与历史结果和 MOSS 15.53%（官方 vLLM）对比；
   - 180 秒会议评测集（`evaluate-meeting-benchmark` → `score-meeting-benchmark`）：中文、英文、6/8/10 人和复读条数；MOSS 输出已缓存，复用即可。该集已登记为 AmphionEval 共享评测集 `open-audio-llm/meeting-180s@20261008`（数据 `meeting_180s_benchmark@v1-20261008`），训练后评测可直接写 `eval_set` 引用。
   新 checkpoint 只需加入 `models`，已完成的推理通过 `completed_inference` 复用。
4. **归档**：执行记录、原始输出、逐条打分和保留的 checkpoint 用 `scripts/stage_experiment_upload.py` 暂存后 `ab push` 到 `whai:open-audio-llm/runs/<实验>/`，路径与本地一致；清单和排除规则提交到 `docs/experiments/<日期>/`。保留：每次训练最后可续训的 checkpoint 和选中的最佳点；合并模型、已确认退化的中间点可不传，但须在清单中写明。
5. **迭代停滞时转白盒分析**：连续两轮只训练或只调配比都没有提升（只在误报与漏识之间互换，或低于起点）时，不再追加同类轮次，按下文“实验质量”转做白盒检测和分析，参考 `docs/experiments/2026-11-07-whitebox/`。
6. **结论**：阶段结束时写 `docs/experiments/<日期>/README.md`（结论先行，执行表含做了什么、结果、决定）和 `results.json`（机器可读的关键指标）。结论文档和 `results.json` 引用的结果目录（执行产物、评测运行、分析与听审目录）一律写对象存储路径（`whai:...`，或已 `ae publish` 的 COS 路径），先上传再引用，不写本机目录；本机已删除、远端也没有的，写明缺失和核对日期。复现命令里的输出目录与 registry 配置不在此列。失败或中止的执行同样记录原因，不删除。

每个新实验根目录只放中文概览、实验方案和目录。任务输入、完成条件、进展、结果与证据链接写在任务 README；逐次执行细节放到 attempts，执行完成与质量达标分开记录。

```text
runs/<实验名>/
  README.md
  experiment.yaml
  configs/
  scripts/
  tasks/<序号-任务名>/README.md
  tasks/<序号-任务名>/attempts/<编号>/
    effective.yaml
    status.json
    README.md
    logs/
    artifacts/
  shared/
  tracking/
```

合成补充和失败重试属于原任务的新执行或明确的恢复阶段。保留失败产物、已确认反馈、原始来源证明与代码快照，不覆盖历史结果。其他历史实验只补导航，不搬原产物。

统一入口：

```bash
open-audio-llm experiment run --config runs/clean-events-ab-20260928/experiment.yaml --dry-run
open-audio-llm experiment run --config runs/clean-events-ab-20260928/experiment.yaml --task evaluate
open-audio-llm train --config examples/configs/train/sft.yaml
open-audio-llm eval --config examples/configs/eval/comparison.yaml
open-audio-llm serve --config examples/configs/serve/vllm.yaml
```

YAML 只使用 PyYAML，无多层继承。`runtime` 指定解释器、工作目录、Python 模块搜索路径、GPU、分布式和线程；`data` 引用数据配置；`task` 指定模块/脚本及位置参数、具名参数和无值 flags；`recording` 指定执行目录与结果；`tracking` 指定 W&B 记录。

路径写成 `{path: ...}`，相对所属配置文件解析，`{attempt}` 指当前执行记录。普通字符串如模型 ID 不按路径处理。参数值为布尔时传 `true`/`false`；无值开关放 `task.flags`，需重复出现的参数放 `task.repeated_arguments`。所有任务参数来自 YAML，不支持 CLI 通用覆盖语言。

`--dry-run` 展示解析路径、命令、CPU 预检查和运行时设置，不启动子进程、分配 GPU、创建执行目录或写外部系统。默认跳过已完成实验任务；遇到已有失败记录时必须选择 `--task` 创建新执行，或用 `--task ... --resume <已有执行目录>` 明确恢复。任务必须声明支持恢复；完成执行不允许恢复。PID 文件及目录存在不能证明运行中。

记录器保存开始、结束、实际退出码、配置及结果，转发 SIGINT/SIGTERM 到整个子进程组。生效数据 YAML 会冻结在执行记录中，CPU 预检查与训练使用同一份快照。只有主启动器更新状态和 README，DDP rank 不重复写。

使用项目的 ms-swift 训练入口且 `--output_dir` 为 `{attempt}/artifacts/training` 时，启动器默认设置 `--add_version: false`。每次执行已有独立编号，W&B 记录器直接从该目录读取 `logging.jsonl` 和 `performance-rank0.jsonl`。显式开启 `--add_version` 会让 ms-swift 再建版本子目录，记录器无法从默认位置读取这些日志。

原生 Transformers `Trainer` 没有生成 `logging.jsonl` 时，记录器读取最新写完的 `checkpoint-<步数>/trainer_state.json` 中的 `log_history`。曲线会在保存 checkpoint 后更新，尚未保存的步骤无法从中补录。训练结束自动上传或手动 `storage sync` 清理本地 checkpoint 前，启动器在各训练输出目录保留 `trainer-history.json`，方便之后离线预览和补录。通过 `--resume_from_checkpoint` 从其他执行目录的 `checkpoint-<步数>` 恢复时，只同步恢复点之后的记录。在同一训练目录内恢复时保留完整历史。

用 `task.executable` 在一次执行中启动多路训练时，每路可以写入 `training/<名称>/`，并在该目录保留 `train.log`。当 `training/` 顶层没有 `logging.jsonl` 或 `checkpoint-*` 时，记录器按这些一级子目录分别读取训练历史。`train.log` 只用于识别目录，指标仍来自结构化日志或 checkpoint。不同路在相同步数的指标分别保存在 `train/<名称>/` 和 `validation/<名称>/` 下，预览的 `training_events` 是各路训练事件数之和。

训练与评测必须启用 W&B。CPU 记录器加载配置指定的凭据文件，核验远端 run URL、启动指标、结束指标和远端状态。凭据不写入 YAML、Git 或预览输出。默认 entity/project 为 `1016097967-amphion/open-audio-llm`。启动与结束核验结果分别保存在 `wandb-start-verification.json` 和 `wandb-verification.json`。

记录器在后台核验 W&B 启动状态，CPU 预检查和主任务无需等待远端响应。记录器无法启动、提前退出或启动核验超时时，主任务继续执行，保留自己的退出码。主任务运行期间，启动器每隔 10 分钟尝试重启已退出或未能启动的记录器。

如果结束时仍未核实，请检查 `logs/wandb.log` 和启动器报错，修复后按 `status.json` 的 `tracking` 字段中的命令补录。带 `--backfill` 的命令读取 `tracking-stop.json` 中的主任务退出码，远端核验通过后更新本地 `status.json` 的 `tracking` 字段。补录失败时保留原命令，方便重试。

旧执行保存的命令可能指向旧工作树。可以在更新后的仓库根目录用记录器环境离线预览，训练中也能运行。

```bash
PYTHONPATH="$PWD/src" python -m open_audio_llm.run_tracking --attempt "$ATTEMPT" --backfill --dry-run
```

预览仅读取本地文件。`metric_events` 是可读取的事件总数，`training_events` 和 `first_train_step`、`last_train_step` 显示训练曲线覆盖范围。已保存训练日志或 checkpoint 却显示 0 条训练事件时，先核对代码版本和输出目录。`backfill_eligible` 表示本地已记录退出码且 W&B 尚未核实，远端连通性和已有事件仍需正式补录时确认。需要使用新版记录器补录时，在同一环境加载可信的 W&B 凭据，保留上述 `PYTHONPATH` 并去掉 `--dry-run`。

训练 checkpoint 和执行记录同步到对象存储 `whai:open-audio-llm`（SenseCore AOSS，内网），远端路径与 `storage.local_root` 下的本地路径一致，例如 `whai:open-audio-llm/runs/<实验>/tasks/<任务>/attempts/<编号>/`。在任务 YAML 写 `storage`（`executable` 指向 AmphionBucket 的 `ab`、`remote`、`local_root`）即启用，示例训练、合并和评测配置默认开启：

- 训练：每次保存后由 rank 0 在后台上传权重，中间 checkpoint 不传优化器、调度器、RNG 和 DeepSpeed `global_step*` 状态；训练结束时最后一个 checkpoint 连同这些状态完整上传。`ab` 核验全部文件后才删除本地副本；训练中保留最新和最佳 checkpoint 供中断续训和 `load_best_model_at_end`。本地清理由上传器负责，启用时不能设置 `save_total_limit`。上传记录写在训练输出目录的 `storage-uploads.json`，失败的 checkpoint 保留在本地。
- 若 GPU 和 CPU 主机共享同一执行目录，可在 ms-swift 训练的 `storage` 下设置 `defer_final: true`，输出目录使用 `{attempt}/artifacts/training`。先确认 CPU 主机能访问同一路径和存储桶。训练结束后只保留最终 checkpoint 和文件清单，`status.json` 中的 `storage.pending_checkpoint` 表示等待归档，尚未上传的交付路径仍指向本地。
- 在独立 CPU 作业中执行 `open-audio-llm storage finalize --config <训练 YAML>`。每次只处理该任务待归档的执行记录，可由已有调度器定期调用。作业仍在运行、保存的文件名、大小、修改时间或目标路径变动时会停止。上传失败后保留本地文件，修复后重跑同一命令。确认远端路径、交付记录和执行记录同步后才清理。未配置 CPU 作业时保留默认同步上传。
- 交付位置：配置了 `--checkpoint_handoff` 的训练结束后，交付 checkpoint 的 `checkpoint_remote`（未上传时为本地路径）写入 `status.json` 的 `checkpoint_handoff`，并显示在执行 README 的状态块中。
- 执行结束：整个执行记录（配置、状态、日志、评测结果等）以覆盖方式镜像到远端，结果写入 `status.json` 的 `storage`。同步失败不改变执行退出码。
- `storage.restore` 列出的路径若本地不存在，启动器先下载到目标旁的隐藏临时目录，下载成功后才将完整目录放到配置路径。下载中断时保留临时文件供重试。多个任务可以共用恢复的副本，最后一个使用者退出后清理。原本就在本地的输入会保留。实验评测按 producer 选中的训练 checkpoint 自动加入该列表。
- ACP 上的任务通过共享目录 `.<checkpoint 名>.restore.active` 登记使用者。等待其他任务发布副本超过 5 分钟时，启动器会报告这个目录。强制终止任务可能留下登记记录，阻止重试或自动清理。先检查所有使用该路径的任务是否已结束，确认没有使用者后再处理残留记录。
- 需要 AmphionBucket ≥ 0.5.0：从 GitLab 包仓库（项目 34）安装到独立环境，例如 `uv tool install amphionbucket==0.5.0 --index-url <包仓库>`。凭证在运行时读取，放在 `~/.config/amphion-bucket/credentials.ini`（权限 600）或 `AMPHION_BUCKET_<PROFILE>_ACCESS_KEY/SECRET_KEY`，不写进 YAML；`ab credentials` 可查看来源。
- 启动前检查：任务开始前确认 `ab` 可执行、版本 ≥ 0.5.0、目标桶有凭证、执行目录位于 `local_root` 内，任何一项不满足都在训练前失败，不等到第一次上传。
- 失败定位：任何上传或拉取失败都会自动按顺序检查：本地路径、`ab` 是否可执行且支持 `--json`、是否配置该桶、该桶是否有凭证、远端冲突或未确认文件、桶能否访问、远端数据是否存在，得出 `cause`、说明和 `ab` 原始输出。原因写入 `storage-uploads.json`、`status.json` 的 `storage`、执行 README 和结束输出，并打印到 stderr。
- 补传用 `open-audio-llm storage sync --config <任务 YAML> --attempt <执行目录>`。如果交付的 checkpoint 此前只保存在本地，补传会根据 `effective.yaml` 找到执行目录内的交付文件，写入已核验的远端地址，并同步更新 `status.json` 和执行 README。全部同步成功后才删除本地 checkpoint。补传失败时保留本地副本，可重跑同一命令。执行仍持有锁时拒绝补传。
- 手动补传前会检查整个执行目录。遇到不可读文件、损坏的 `effective.yaml` 或正在使用、尚未完成的恢复副本时，命令会在上传前停止。ACP 生成的权重可能只有节点上的运行用户可读。补传账户需要能读取全部产物，并有权在 checkpoint 的父目录和各级非空子目录中删除文件或目录。上传期间被替换的 checkpoint 目录会保留。

本项目要部署的 checkpoint 用 vLLM 推理、评测和比较，启动前检查配置后端与目标解释器中的 vLLM；HTTP 评测检查服务 `/version`，客户端无需安装模型运行时。示例实验核验实际引擎 `backend` 和类来源并保存 runtime 证据。第三方基线（含 AntSpeaker）使用官方推荐推理方式并固定版本，在独立进程中运行，后端记入快照；存疑项隔离，不恢复人工听审。

Compose 使用 `open-audio-llm deploy --config examples/configs/deploy/vllm.yaml --dry-run` 预览，去掉 `--dry-run` 后生成有效文件并执行 YAML 中的 `operation`，示例默认只做 `config` 检查。需要部署时在配置写明 `operation: [up, --build]`。模型只读挂载、GPU 约束、绑定地址和镜像版本沿用原 profile；容器读取独立服务 YAML。推理和部署均使用 `constraints/vllm-serving.txt` 固定的 vLLM 0.32.0，需在对应 CUDA/驱动环境部署验证。

本地旧实验迁移工具 `scripts/migrate_experiments.py` 先预览路径映射，`--apply` 在进程与文件占用检查通过后重命名，并按文件大小/inode 和符号链接核验；不复制权重。`scripts/configure_clean_events.py --root ... --write` 从保存的实际训练参数生成配置及导航，拒绝覆盖已有不同内容。原始脚本保存在 `shared/legacy-scripts`，当前脚本从生效配置获取实验路径。

迁入执行的 `effective.yaml` 标注 `recording.reconstructed`：它按原始参数和路径映射重建，不能当作当时保存的原始 YAML。失败评测可显式选择已有记录恢复；其余任务重试创建新编号。`scripts/verify_experiment_layout.py --root runs/clean-events-ab-20260928` 核对原文件、链接、关键训练清单和配置预览。Git 只保存概览、配置、执行元数据和当前脚本，音频、权重与原始产物保留本地。

示例实验迁移了 1,096 个文件和链接，共 99,143,088,283 字节；两组已有 1000 步完成证据，固定评测失败。历史状态中的冲突保留并标注待核实，不改训练配方、数据版本、评测集合或原反馈。

## 本地存储检查

```bash
open-audio-llm storage inspect --path runs/my-experiment
open-audio-llm storage inspect --path runs/my-experiment/tasks/run/attempts/001 --duplicates
```

每个路径单独统计逻辑字节数。`bytes` 分为 `checkpoint-编号` 目录、缓存目录（`cache`、`.cache`、`__pycache__`、`*-cache`、`*_cache`）和其他文件。跳过符号链接，同一硬链接文件只计一次。默认只读文件属性和小型索引、训练状态。`--duplicates` 会读取同大小文件计算 SHA-256，列出内容相同的路径和多余字节数。建议只在已停止写入的目录中使用。检查不会删除或上传文件。

`checkpoints` 里的 `resume_candidate` 表示找到了权重、训练步数、非空优化器和调度器文件以及 RNG 状态。检查不反序列化权重或优化器，不能保证与当前训练配置兼容。`weights_only` 表示缺少恢复状态，适合检查能否作为新训练的初始权重。`incomplete` 表示缺少可识别的权重或分片。DeepSpeed 和 FSDP 的分布式状态标为 `distributed_unverified`，需要用对应训练框架核验。`unreadable` 表示检查时出现文件访问错误。

## 实验质量

- 出现训练异常或能力退化时，先用已有代码、配置、日志、数据和模型输出定位问题，修复已经确认的错误；不得用“再做更多实验/消融”替代定位和修复。
- 先提高单次实验质量：核对数据契约、全量覆盖与任务配比、实际生效的 loss、训练参数及评测口径，再考虑启动实验。配置中写了某项机制不等于它实际生效。
- 验证应直接检查修复是否满足约束，优先使用静态核查、现有测试和数据预检。只有现有证据确实无法回答关键问题时才提出新实验，并说明具体未知项；不堆叠试跑或参数扫描。
- 连续两轮只训练或只调整数据配比都没有让固定评测集变好（新一轮只在误报、漏识等指标之间互换，或低于起点）时，停止再加同类轮次，转做白盒检测和分析：检查权重更新、内部表示（探针、logit lens）、注意力与因果干预，定位问题所在的层、模块或表示，再据此改训练目标、模型结构或合并方式。方法与工具见 `docs/experiments/2026-11-07-whitebox/README.md` 和 `runs/whitebox-20261107/scripts/`。判断新方案时，除总错误率外，还要比较它在误报–漏识曲线上的位置：只沿给 ` None` 加偏置的曲线移动，算挪门槛，不算模型变好。
- 交付轮次在开始前，要为每项配方改动列出可能的副作用和对应检查（普通识别的整句不出字、语言标签分布、各语言的跨语种注册等）；训练后把字错率拆成不出字、语言标错、循环重复和其余几部分。详见 `docs/guides/delivery-rounds.md`。
- 全量数据覆盖、任务配比和训练期限分别定义：不得把“全部高质量数据、不设上限”解释为取消任务配比、固定恒定学习率或省略周期评测，也不得擅自改成固定数量的子集训练。
- 配比除了任务权重，还要按独特内容统计重复遍数：同一段音频的不同窗长、声道视角和增强版本算同一份内容。实验 README 写明每轮遍数和整条模型链的累计遍数（算法见 `docs/guides/training.md`）。重复遍数是超参数，不设固定上限，由评测决定，所以评测必须能反映它。
- 评测要能看出模型是否背熟了数据：选模面板除了没训过的 dev / test，还要包含一份训过数据的固定抽样，并用同一口径报告两者的差距。没训过的对照要确认整条模型链都没训过。真实能力不涨、训练 loss 下降而 dev 不动、最好的点总在中段时，先看这个差距，再改数据或开新组。差距明显就是背熟了数据，要处理重复和数据量，不再靠换标签、换格式的续训去试。现有评测反映不出某个问题时，先升级评测。
- 报告里写下的“疑似”问题，下一轮启动前要用现有证据核实或排除；暂不处理的，在新实验 README 里写明理由。

## 证据门：针对回退的轮次先过三道检查

2026-12 交付线复盘（`runs/ts-overlap-20261119` 任务 41–42）：连续三次用看不见客户问题的数据去迭代——一次用原因不同的代理集定方向，一次把 1 段录音（17 个变体）的起伏当成配方的因果，一次按“结构像”做探针集而没先看串进来的是什么。每次都有几分钟到几小时就能发现的检查，现在改成代码里的门（`src/open_audio_llm/evidence.py`）：

| 命令 | 做什么 | 不通过时 |
|---|---|---|
| `open-audio-llm evidence profile --base 旧=RUN --cand 新=RUN --select 子串` | 逐条对比失败集：多出了什么、在哪、来自几段独立录音（n_eff）、参考是人标还是模型输出；需要听时写 `listening-spec.json`（`amphion-data review build` 直接可用） | 参考不是人工转写（模型输出、机器文本、来源未标都算），或回退多出了参考里没有的内容：**必须先请人或音频模型听**，听审题每一条都要有答案，答案进证据记录 |
| `evidence calibrate --contrast 名=旧RUN,新RUN,increase ...` | 代理集要在客户问题已知的对比上（版本对比，以及隔离成因的组件交换）方向一致、按录音聚类的配对区间不含 0 | 任一对比不复现：这个集子不能用来归因、当训练目标或铺开评测 |
| `evidence effect --base 名=RUN --run 名=RUN ...` | 各模型的值和差，按录音聚类给区间 | 独立录音少于 30 段：只作描述（`descriptive_only`）；区间含 0：`inconclusive` |

训练任务（`task.kind: train`）启动前由 `run_config.load_config` 检查 `evidence`：

```yaml
evidence: {record: {path: evidence.yaml}}   # 或 {waiver: "为什么这一轮不需要证据（复现已发表的配方等）"}
```

`evidence.yaml` 写 `hypothesis`、`profile`、`listening`（需要听时）、`calibrations`、`effects`（都是上面命令的输出路径）；`open-audio-llm evidence check evidence.yaml` 可先自查。缺记录、校准不过、效应只有描述性、该听没听，都会拒绝起训；豁免理由原样记进执行记录。代码挡不住的是假设本身是否正确——没把握时请人和音频模型一起听、一起判断，不要自己拖着。

## 共享机器的显存预算

开发机每卡给受控作业的预算由 `src/open_audio_llm/gpu_guard.py` 的主机策略决定（现为每卡 20 GB，到 18,000 MiB 即停）。vLLM 的 `--gpu-memory-utilization` 只决定 KV 缓存分多少，不是上限：CUDA 上下文、分配器缓存和真实长音频的激活都在它之外，实测会多出 2–5 GiB。

- 在受控卡上跑 `open-audio-llm` 任务要写 `runtime.gpu_memory_mib`（**实测**的每卡峰值）；启动前与同卡其他受控作业的申报合计不得超过停止线，卡上还得真有空间；运行中按作业的整棵进程树（含 `setsid` 出去的子进程和未回收的退出进程）采样，超线整棵树停掉，退出码 97，峰值记进 `status.json`。
- 不走 `open-audio-llm` 的脚本用 `open-audio-llm gpu-guard run --gpus 2,4 --need-mib 实测峰值 -- 命令…` 包住；作业里起下一个服务前调 `open-audio-llm gpu-guard wait-free --gpus 2`，等上一个服务放完显存。`gpu-guard status` 查看各卡占用和申报。
- 峰值先用一个模型、最长的输入单独测，再铺开；汇报显存只报实测峰值。

## 训练数据流门：产生 loss 的每条流都要声明、听审、核对

2026-12 交付线复盘（任务 42）：第二阶段训练器里在线生成的“对话 CE 流”把互不相干的朗读句拼成“对话”、标成全转，去修一个同样拼接出来的模拟评测；它没进数据预检，没人听过样本，在真实对话上没有收益，却让模型在 TS 模式下把别人的话也转了。`src/open_audio_llm/data_streams.py` 把这些检查放进代码：

- **声明**：训练配置的 `data_streams` 列出 `data.config` 以外每条产生 loss 的流（训练器自己读的 CE / 回放配置、在线生成流），写 `online`、`construction`（`real_recording` / `real_conversation` / `concatenated` / `tts` / `simulated_mix` / `unknown`，与 audio-data-contract 来源字段同词）、`text_source`、`answer`（`asr_all` / `ts_target` / …）；在线流写 `generator.files` 和它们的 `sha256`。训练器读的数据配置写在流的 `data_config`。
- **启动检查**（流的声明在 `run_config.load_config` 查；数据来源风险在训练器启动前对冻结的数据配置查）：
  - 在线流、拼接 / TTS / 模拟构造、非人工文本的流，必须带通过的抽样听审 `audit`，而且听审绑定的生成器哈希就是当前代码；
    - 也可以像 `evidence` 一样写豁免 `audit: {waiver: "为什么这条流不带通过的听审起训"}`（只写这一项，理由至少 10 个字），理由随 `effective.yaml` 记进训练记录；不写就照常要求通过的听审。豁免只免听审，生成器、`real_benefit`、来源风险等其余检查照旧；
  - 拼接 / TTS / 模拟构造的流，还必须带 `real_benefit`：在**非模拟**集上 `open-audio-llm evidence effect` 判为 supported 且方向是变好的收益（指标只认 `error_rate`、`inserted_rate`、`inserted`，差值须小于 0；`nonempty`、`value` 好坏方向随集子而定，不能当收益证据）；集子的来源由 audio-data-contract 逐行判定，缺来源、没有 `dataset@version` 或未声明的都不算真实；#401 之前生成的效果文件没有逐行判定（缺 `provenance_check`），要重新生成；
  - 训练器自己读的数据配置（写在任务参数里的 CE / 回放配置等）必须在 `data_streams` 里声明，漏一个就拒绝；
  - 原样沿用已完成训练的流写 `carried_from: {path: 那次执行的 effective.yaml}`，免去“真实数据收益”证明，听审照做。按同名流核对构造方式、标注、数据配置和生成器哈希。只有离线流能引用没有流声明的历史记录，数据配置路径须与当时的训练输入完全相同。`derived_from` 只允许“删减”：去掉加噪或空目标来源（逐项删，不能重复加权，空目标来源不能删空），扩大噪声排除范围，或让训练来源只采旧配置采过的记录——同一版本的排除名单只增、包含名单只减（截断到固定条数的来源不能改）；换版本须是注册表登记为直接派生（`derived_from`）的 recordings + supervisions 版本，留下的每条记录在旧版本里也采得到，录音、标注和训练读的字段都原样，只能加 `verbatim` 这类派生判定（`DERIVATION_ANNOTATIONS`），语言列表须相同；带注册音的记录、有留出键（source keys）或 think 表时不能换版本。改了文字的记录要先排除。名单和配置里的相对路径按各自目录解析后比较。启动检查逐条比对两版清单，大来源要一两分钟。其他改动（新数据、权重、增强、换噪声、新标签）都算新流。
  - `derived_from` 允许删减 `interference_sources` 池内的音频。新旧来源条目须一一对应，不能整组增删，语言、权重、声纹表和其他读取条件都不变。同语种的声纹表须保留相对顺序，训练器优先使用首张命中的表。替换记录式干扰池时，新池的 `provenance.sources` 须列出旧 `dataset@version:split`，或列出同一数据集、同一划分且 `derived_from` 直接指向旧版的中间版本。逐步按训练器读取的首槽核对音频索引、偏移、时长和出现次数，Lance 样本核对发布版本和样本 ID。允许记录 ID 变化。声纹表的注册音和候选音都须在原池中，保留的键不能改指其他音频。
  - `data.config` 和各流 `data_config` 的来源风险（未声明、合成音频、机器文本等，`provenance_of(...).training_risks()`）要在 `data_risks_accepted` / `risks_accepted` 里逐项写理由。检查覆盖训练来源、噪声、房间响应、干扰人和在线会议素材。通过 `task.positional` 和 `task.repeated_arguments` 传入的训练数据配置也要声明。
  - 直接读取音频清单的训练器可在数据配置中使用 `train: {manifests: [lists/train.jsonl]}`，`validation` 同理。路径相对数据配置所在目录解析，启动前检查文件是否存在。每份训练清单都按来源未声明处理，即使只读取音频，也需要为 `undeclared`、`unknown_audio`、`unknown_text`、`unknown_speaker` 和 `not_for_training` 分别说明理由。该格式不能与 Catalog 或 `catalog_cache` 预检混用。
- **训练器**：开启在线流前调 `data_streams.approve(name, files)`，配置里没声明、或生成代码和声明的不一致，就直接报错；生成每条样本时用 `check_answer` 按片段重建应有答案（普通识别取全部听得清的保留片段，TS 只取注册人，缺席为空），对不上就报错。
- **抽样听审**：
  1. `open-audio-llm data-audit render --generator 文件:函数 --files 生成器文件 --n 124 --out 目录`：按固定种子渲染样本，生成 amphion-data 听审页，答案和音频并排；
  2. 人和音频模型（GPT-6.3）分别作答。每批的页面和题目 ID 绑定生成器、种子、音频和题目内容。保留 `amphion-data review` 保存的 `page` 和 `answers`，自行生成答案时直接使用 `review-spec.json` 中的完整题目 `id`。原始样本 ID 显示在 `title` 中。重复 ID、跨批答案会被拒绝。旧版无批次标识的听审需重新渲染和核对。
  3. `data-audit check --dir 目录 --answers 人的答案 --answers 模型的答案`：每条都有答案，且计入门槛的错误率单侧 95% 置信上限不超过 5% 才通过（0/59、1/93、2/124…8/300），结果写成 `audit.json`。
  4. 计入门槛的是会教错行为或判不了的：答案多了不该转的内容（含 TS 转进别人的话）、少了该转的内容（漏转一段听得清的话、有人说话却标空）、整句对不上 / 翻译或改写、听不清 / 不该进训练（没人判得了也不算通过）。“只有零散字词错”（同音字、错别字、拼写、多或少个别词，其余逐字正确）单独计数写进 `audit.json` 的 `minor`，交数据线处理，不挡训练（用户 2026-12-14 定）。TS 答案里有别人的话哪怕一个词、漏了目标的整句，都按严重计。同一条有几份答案时按最严重的算，后传的答案不能把错误降级；要推翻误报，先仲裁成一份答案文件再只传这一份。
- 用任务 42 的真实情况回放：
  - 不声明直接开对话流，训练器报错；
  - 照实声明后，因为没有听审、真实对话上的效果是 inconclusive 而被拒；
  - 拿 scene-asr（模拟集）当收益证据，同样被拒。

### 仅供对照的训练

在训练 YAML 顶层声明 `training_scope: control_only`，整次执行与全部权重都只能用于实验。确实需要免收益证据的新合成流，分别在原有声明中替换 `real_benefit`。以下只展示改动字段。

```yaml
training_scope: control_only
data_streams:
  - name: ce
    real_benefit:
      waiver: "仅对照远场配平对会议漏字的影响，训练前尚无这项改动的真实收益证据"
```

理由去掉首尾空白后至少 10 个字符。`waiver` 必须单独写，不能和 `path`、沿用或派生声明混用。其他流仍逐条查证据。已有证据可以继续提交，此时收益方向和来源检查保持不变。整轮 `evidence.waiver` 与听审 `audit.waiver` 都不会授予收益豁免，也不会给普通任务打上对照标记。生成器哈希、数据声明和来源风险检查照旧。

只支持接收 `--config` 且在模块顶层声明 `CONTROL_ONLY_EXPORT = True` 的单文件训练器。用 `task.module` 指定模块名，确保从 `runtime.cwd` 或 `runtime.pythonpath` 能找到该文件。启动器核对文件摘要后，将绝对路径交给 torchrun，避免节点按模块名选中同名旧脚本。ACP 提交前还会核对两端的启动器代码。

训练器须在每个检查点发布前把 `training_scope`、`real_benefit_waivers` 和 `attempt_dir` 写进 `SOURCE.json`，评测包保留同一记录。`effective.yaml` 保留声明和导出脚本摘要，`status.json` 记录用途和每条豁免流的理由。原本支持原地续训的任务保留冻结范围，失败后另开执行会重新过门。

普通训练不能用已标记的检查点初始化或恢复，也不能把它用作教师、参考模型、奖励模型、适配器或预测头，或通过 `carried_from` 间接沿用对照记录。要让实验中的改动进入交付，须用对应改动的真实收益证据发起普通训练，再按[训练配方登记流程](training.md)核对来源。
