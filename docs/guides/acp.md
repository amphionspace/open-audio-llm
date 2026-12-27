# 在 SenseCore ACP 算力池上训练

训练配置加上 `cluster` 段后，`open-audio-llm train --config <YAML>` 不在本机运行，而是用 `sco` 向算力池提交多机任务。执行记录、W&B 和对象存储同步保持原样，由任务中 rank 0 节点的启动器负责。示例见 [sft-acp.yaml](../../examples/configs/train/sft-acp.yaml)。

## 一次性准备

1. 拉取密钥 submodule：`git submodule update --init third_party/amphionkeys`。`sensecore.env` 是公司共享 SenseCore 账号，`sco` 和 AmphionBucket 都使用它。
2. 安装 `sco` 到 `/workspace` 下的目录（这里以 `/workspace/workspace/<用户>/.local-tools/sco` 为例）：

   ```bash
   export SCO_HOME=/workspace/workspace/<用户>/.local-tools/sco
   curl -sSf https://sco.sensecore.cn/registry/install.sh | SCO_DATA_HOME=$SCO_HOME/.data sh
   ```

   registry 只保留最新版本，装好的旧版会让所有 `sco acp` 调用报 `Failed to prepare runtime for the selected region: 404 page not found`（2026-10-16 发生过一次，20260830 → 20260930）。启动器提交前会自动检查并用上面的安装脚本重装；直接用 `sco` 命令查询时遇到这个报错，重新执行上面的安装命令即可，profile 和密钥不受影响。

   多个任务共用 `SCO_HOME` 时，启动器会等待其他安装进程释放 `.install.lock`，再核对版本。等待超过 10 分钟会停止本次提交，保留安装锁。请先检查正在运行的安装进程和安装日志。

   然后写入只含区域信息的 profile，不放密钥。启动器提交时把 AmphionKeys 的 key 通过 `SCO_ACCESS_KEY_ID/SECRET` 环境变量传给 `sco`：

   ```bash
   mkdir -p $SCO_HOME/.config/profiles && printf default > $SCO_HOME/.config/active_profile
   cat > $SCO_HOME/.config/profiles/default.toml <<'EOF'
   accept_language = 'zh-CN'

   [default]
   region = 'cn-sh-01'
   region_code = 'cnsh01'

   [regions]
   [regions.cn-sh-01]
   zone = 'cn-sh-01a'
   EOF
   ```

3. 准备任务容器能读到的运行环境。容器只挂载 AFS（`/workspace`），HOME 也不是本账号，所以：
   - `runtime.python`、`tracking.python` 写 `/workspace` 下 conda 环境的绝对路径。
   - W&B 凭据文件放在 `/workspace` 下（权限 600），不要依赖 `~/.bashrc`。
   - `storage.executable` 指向用 `/workspace` 上的 Python 建的 AmphionBucket venv。任务里 `ab` 从 AmphionKeys 加载的 `AMPHION_BUCKET_SENSECORE_*` 读取凭据。

## 配置

| 字段 | 含义 |
| --- | --- |
| `sco_home` | `sco` 安装目录（`SCO_HOME`） |
| `credentials` | AmphionKeys 的 `sensecore.env`，提交和任务内都会加载 |
| `workspace` / `aec2` | 工作空间 `workspace-whai`，集群 `cluster-whai` |
| `image` | 任务镜像 |
| `worker_spec` / `nodes` | 每个节点的规格和节点数；整机 8 卡为 `N3lS.Ii.I60.94c944g` |
| `priority` / `quota_type` / `wait` | 默认 `NORMAL`、`reserved`、`true`（资源不足时排队） |
| `mounts` | `卷ID[/子目录]:挂载路径`；挂载路径须与本机路径一致 |
| `snapshot_code` | 提交时固定 `open_audio_llm` 源码，默认关闭，两份 ACP 训练示例已开启 |
| `environment` | 传给任务的非敏感环境变量（如 NCCL IB 参数），凭据不能写在这里 |

`runtime.distributed.processes` 必须等于单节点 GPU 数。用 `task.module` 启动 torchrun 时，预览和提交都会核对进程数与 `runtime.gpus` 列出的卡数。节点启动后还会核对平台实际分配的 GPU 数。节点数、rank、master 地址和端口取自平台注入的 `SENSECORE_PYTORCH_NNODES`、`SENSECORE_PYTORCH_NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT`，和配置不一致时直接失败。

## 运行与查看

```bash
open-audio-llm train --config examples/configs/train/sft-acp.yaml --dry-run   # 查看 sco 提交命令，不提交
open-audio-llm train --config examples/configs/train/sft-acp.yaml             # 提交，执行状态为 submitted
```

提交前会检查配置引用的本地文件是否在挂载路径内。配置对象存储时，预览和提交都会检查执行目录是否在 `storage.local_root` 下。从其他 worktree 复制配置后，可先用 `--dry-run` 核对路径。

开启 `cluster.snapshot_code` 后，启动器从 `runtime.pythonpath` 找到 `open_audio_llm` 包，把当前工作目录中的包源码和模板（`.py`、`.jinja`，含未提交修改）保存到 `<runtime.cwd>/runs/.acp-source/<sha256>/src`。相同内容共用一份。`--dry-run` 只计算路径。`effective.yaml` 的 `recording.code_snapshot` 记录来源和摘要。节点启动和 `--resume` 都校验原快照，缺失或内容变化时会停止。要换代码请新建 attempt。

该选项用于 `task.module` 位于 `open_audio_llm` 的训练。启动器、预检、训练插件和 W&B 记录器从快照加载项目代码。原工作目录仍需挂载，外部依赖、包外脚本、数据和模型沿用原路径。请保留排队、运行和待续训任务使用的快照。

需要本地 vLLM 的训练任务在实际提交前还会检查共享 Python 环境。提交端只读取 `runtime.python` 对应环境和 `runtime.pythonpath` 中的包元数据。若没有找到 vLLM，且 `pyvenv.cfg` 启用了 `include-system-site-packages`，还会检查基础环境。能确定版本且与 0.32.0 不符时，提交会停止。版本不可见或存在多个版本时，由节点在启动训练前核验。`--dry-run` 只预览提交命令。

如果 `preflight` 包含 `open_audio_llm.data.catalog_cache`，实际提交前还会检查 `data.config` 中训练和验证索引依赖的清单路径。配置了 `--preflight-report` 和 `replay` 时，也会检查采样窗口能否覆盖每个来源。这些检查只读文件元数据，首次发现问题就停止提交。`--dry-run` 不扫描清单，索引构建和音频解码仍在节点上执行。

每次实际提交都会给预览中的显示名加上唯一后缀，先写入 `status.json`，再调用 ACP。提交超时或无法确认响应时，执行状态为 `submission_unknown`。用 `cluster status` 核对，启动器按原工作空间、集群和完整显示名查找作业并核实详情。查不到、匹配多个或查询失败时，重提、恢复和清理都会停止。此时请到 ACP 核实，空列表本身不能证明提交失败。

提交成功后，执行记录的 `status.json` 写入 `cluster.job`（如 `pt-xxxxxxxx`）。任务启动后，rank 0 运行 `open-audio-llm cluster run --attempt <执行目录>`，按普通执行流程更新状态（原提交记录保留在 `history`）。其他节点等 rank 0 进入 `running` 后加入同一个 torchrun。实验编排遇到已提交的任务会停下，等它完成后再运行依赖它的任务。

再次提交同一任务、恢复执行或通过 `storage sync`、`storage finalize` 归档时，启动器会检查该任务下所有数字编号的执行目录。较早的执行可能在后一次执行结束后恢复，仍会阻止新提交。排查时先看报错中的执行目录和作业 ID，再用同一 ACP 工作空间的配置运行 `cluster status --brief`，可一次核对多个目录。

对于记录中可能仍在提交、排队或运行的 ACP 作业，启动器会查询平台。只有平台返回 `SUSPENDED`、`FAILED`、`SUCCEEDED` 或 `DELETED` 时才允许继续。作业未结束或查询失败时，会在创建执行目录、改写原记录或清理 checkpoint 前停止。`--dry-run` 不查询平台。

查看任务：

```bash
source third_party/amphionkeys/load.sh sensecore
export SCO_ACCESS_KEY_ID=$AMPHION_BUCKET_SENSECORE_ACCESS_KEY SCO_ACCESS_KEY_SECRET=$AMPHION_BUCKET_SENSECORE_SECRET_KEY
export SCO_CONFIG=$SCO_HOME/.config SCO_DATA_HOME=$SCO_HOME/.data
sco aec2 clusters usage --name=cluster-whai
sco acp jobs list --workspace-name=workspace-whai
sco acp jobs stream-logs --workspace-name=workspace-whai <job>
sco acp jobs stop --workspace-name=workspace-whai <job>
```

如果作业在 rank 0 启动前挂起或失败，`status.json` 会停留在 `submitted`。可以按执行目录只读查询平台状态。

```bash
open-audio-llm cluster status --config examples/configs/train/sft-acp.yaml \
  --attempt runs/catalog-sft-acp/tasks/run/attempts/001
```

`--config` 指向同一工作空间的可信训练配置，提供 `sco` 和凭据路径。作业 ID 取自执行记录，
包括 rank 0 启动后移入 `history` 的提交记录。输出中 `execution` 是本地执行状态，`acp_state` 是
平台当前状态。`SUSPENDED` 且 `start_time` 为空表示平台未记录启动时间。查询不会改写记录、
重启作业或推进下游任务。命令返回 0 表示查询成功，训练是否完成仍以执行记录和产物为准。

一次检查多个同工作空间的执行目录时，`--attempt` 后可以跟多个路径。已知作业 ID 按每组最多 50 个批量查询，遗漏的作业单独核对。单目录加 `--inspect` 也会输出同样的 JSON 数组。定期查看状态和进度建议加 `--brief`，跳过恢复配置和产物目录。要查本地恢复候选用 `--inspect`，统计所有文件大小用 `storage inspect`。

```bash
open-audio-llm cluster status --config examples/configs/train/sft-acp.yaml \
  --inspect --attempt runs/catalog-sft-acp/tasks/run/attempts/[0-9]*
```

`stale_record: true` 表示平台作业已终止，本地记录仍在等待或运行。对尚未记录完成的终止作业，`resume_supported` 表示冻结配置是否允许原地恢复，`null` 表示无法读取配置。`checkpoints` 列出本地恢复候选，见[存储检查](experiments.md#本地存储检查)。单条查询或目录检查失败时保留其他结果，返回退出码 2。此命令不会更改本地状态、恢复或重提任务。

即使只查询作业，`sco` 也会在 `sco_home` 下写入客户端运行状态。遇到 `No space left on device` 时，
先检查这个路径所在的卷和目录配额。`df` 显示卷有余量时，挂载点下面的目录仍可能已满。
已安装 `afs` 组件时，可用 `sco afs dir-quota list --volumeID <卷 ID>` 查看配额。
将 `cluster.mounts` 中的挂载点从本地路径去掉，即可对照卷内的 `DIR PATH`。
查询失败时作业状态仍未知，请在恢复写入后重新查询，避免重复提交。

执行记录含 `tracking` 时，`cluster status` 还会输出 `wandb_verified` 和 `backfill_eligible`。
前者表示本地已记录 W&B 结束核验结果，后者表示主任务已有退出码且 W&B 仍待核实。
即使 ACP 显示 `SUCCEEDED`，也可能需要[预览并补录训练曲线](experiments.md)。查询仅读取本地跟踪状态，不访问 W&B。

出现 `tracking_error=http_403` 时，启动器暂停本次执行的 W&B 自动重试，训练和本地日志继续。检查凭据、访问端点和项目权限后再补录。临时网络错误仍按原有间隔重试。

### 训练进度与通信超时

使用项目 ms-swift 入口时，`--inspect` 的 `progress` 显示本次执行已完成的步数、各 rank 的心跳年龄 `age_s` 和尚未上报的 `missing_ranks`。每个 rank 在训练开始、第一步结束、后续约每分钟的更新边界和训练结束时写入 `logs/progress-rank*.json`。同一目录续训时忽略上次执行的记录。长时间保存或验证也会使心跳变旧，检查任务日志后再判断。查询不会重启或终止任务。

`--ddp_timeout` 单位为秒。训练示例采用 7200 秒，显式配方按其原值执行。保留检查和其他跨 rank 等待也要留足时间。ACP 多进程训练默认启用 PyTorch NCCL Flight Recorder，保留最近 2000 条事件，通信超时时尝试将诊断写入本次执行的 `logs/nccl-rank*`。`runtime.environment` 中显式设置的 PyTorch 监控选项优先。

### TS-ASR 的 ACP 服务环境

`runs/ts-overlap-20261119/scripts/eval_lanes.sh` 默认使用 `vllm-serving-032` 和 AFS 上的
`/workspace/data/packages/amphionasr-1.7b-v3-ar-r7-confgate-vllm032`。`PACK` 选择服务代码，
权重仍来自指定的缓存模型或 `MODEL_DIR`。0.32 运行关闭预测复用，避免沿用旧服务的输出。

ACP 直接执行提交命令指定的工作树。检查该工作树的脚本及 `logs/serve-*.log` 中的引擎版本。
显式选择带 `runtime/vllm018_compat.py` 的历史包时，脚本使用原来的 0.18 解释器。
自定义服务包可同时指定 `PACK` 和 `SERVE_PY`。复现旧实验时保留当时的包和解释器。

vLLM 在通信目录下创建带 UUID 的 Unix socket。Linux 路径上限为 107 字节，目录最多占 70 字节。使用 `open-audio-llm serve` 时，长临时路径会触发本机私有短目录回退。`eval_lanes.sh` 默认也为每次运行创建私有短目录。显式配置 `VLLM_RPC_BASE_PATH` 时请指定已有且可写的短目录。

评测与起点配置相同的单文件 BF16 Qwen3-ASR 权重时，设置 `ASR_CHECKPOINT_BASE` 为起点模型目录，`eval_lanes.sh` 会在启动服务前核对张量。也可以单独运行 `python -m open_audio_llm.scripts.check_asr_checkpoint BASE CANDIDATE`。配置声明共享词表时，输出层可以省略，若保留则必须与输入词表逐字节相同。仍需按原流程核对来源、文件摘要和分词器。

同一台开发机上并发提交时，先在提交脚本中打开锁文件，例如 `exec 8>>"$work_root/capacity.lock"`，再用 `python -m open_audio_llm.file_lock 8 --timeout 240 || exit 1` 等锁。锁由调用方持有，核对容量、重名和已有回执后再提交，确认结果后用 `flock -u 8` 释放。等待只重试取锁。提交结果不明时先查原作业，避免重复提交。共享盘上的 `flock` 无法保证不同机器互斥。

## 单节点开发任务（dev runner）

清洗、打标、建数据这类不走 `open-audio-llm train` 的任务，可以先提交一个单节点任务，让它在节点上常驻 `scripts/acp_dev_runner.py`，再往目录里放 shell 脚本让它执行。2026-11-08 西语数据（清洗、标点老师、热词、场景池）用的就是这种方式。

1. 在 `/workspace` 下为每个 runner 新建一个私有目录，把脚本复制进去，避免切换工作树时影响节点。节点以 root 运行，能写入收件目录的人都能向节点投递命令。只把写权限交给可信的投递者。

   ```bash
   D=$(mktemp -d "/workspace/workspace/$USER/scratch/acp-XXXXXXXX") || exit 1
   mkdir -m 700 "$D"/{inbox,running,logs,done}
   cp scripts/acp_dev_runner.py "$D/dev_runner.py"
   echo "$D"
   ```

2. 按上面“查看任务”一节设好 `sco` 环境变量，提交（镜像、规格、挂载同训练配置的 `cluster` 段）：

   ```bash
   sco acp jobs create --workspace-name=workspace-whai --aec2-name=cluster-whai \
     --job-name=AmphionASR-<名字>-runner-1node \
     --container-image-url=registry.cn-sh-01.sensecore.cn/ccr-wh/amphion-base:amphion-base-20260923072955 \
     --training-framework=pytorch --worker-spec=N3lS.Ii.I60.94c944g --worker-nodes=1 \
     --priority=NORMAL --quota-type=reserved \
     --storage-mount=01a0c847-3d8d-7b42-8c75-50cbd189bb56:/workspace \
     "--command=/workspace/workspace/$USER/miniconda3/envs/oal-train/bin/python $D/dev_runner.py $D"
   ```

3. 先在同一目录树写完脚本，再改名投递，避免 runner 读到写了一半的文件。例如，投递一次节点状态查询。

   ```bash
   printf '%s\n' 'nvidia-smi' > "$D/status.tmp" && mv "$D/status.tmp" "$D/inbox/status.sh"
   ```

   runner 每 5 秒检查一次 `inbox/`，将脚本移到 `running/` 执行，输出写入 `logs/status.log`，退出码写入 `done/status.exit`。不同名字的脚本可以并行，用 `CUDA_VISIBLE_DEVICES` 分卡。同名脚本会在 `inbox/` 等上一次退出，领取时清除旧退出码并重新写日志。要保留每次的输出或按退出码自动等待，请每次用新名字。
4. 用完 `sco acp jobs stop --workspace-name=workspace-whai <job>` 释放节点。

注意：

- **不要修改正在运行的脚本**。bash 边执行边读脚本文件，改动会让它读到错位的内容（实际出现过 `unexpected EOF`）。要改就复制一份新名字放进 inbox。
- **停止某个脚本**：没有远程 kill，放一个 `pkill -f <进程特征>` 的脚本进 inbox。runner 本身只能通过停掉 ACP 任务来结束。
- 脚本里在后台常驻服务（如 vLLM）时，**不要用不带参数的 `wait`**，它会连服务一起等，脚本永远不结束。只等具体的进程号，或者给每一轮加 `timeout`。
- 节点生成的产物默认归 root。需要在本机继续编辑时，可把所需文件复制到自己的新路径。保持队列私有，避免向其他用户开放整个目录。
- 本机等待节点上的结果时，同时监控“日志多久没更新”，不要只等结束标记；否则脚本卡住时不会有任何提示。

## 作业命名和查询

- 本项目提交的 ACP 任务，显示名一律以 `AmphionASR-` 开头（2026-10-25 起；之前提交的 `ASR-` 任务仍算本项目任务），后面可以写得长一点，精确标记实验、轮次和关键差异。`cluster.job_name` 会自动补前缀；新配置的 `tracking.name` 直接以 `AmphionASR-` 开头，不要再写 `ASR-`。
- 空占任务的显示名以 `-free` 结尾（`scripts/acp_holder.py` 自动加），正在跑实验的任务不加。
- `scripts/acp_holder.py --once` 只检查一轮，满足条件时仍会提交空占任务。列表为空或查询失败时跳过提交，返回退出码 `1`。只想查看已有作业时请用 `sco acp jobs list`。
- `sco` 版本过期（registry 只保留最新版，旧版会让所有 `sco acp` 调用报 `404 page not found`）时，提交前自动用官方安装脚本重装；其他 `sco` 调用遇到同样的 404，手动执行 `docs/guides/acp.md` 里的安装命令。
