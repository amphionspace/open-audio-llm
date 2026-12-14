# 自包含 ASR 模型部署

先在本仓库工作区的以下目录放置完整模型。模型目录由 `.gitignore` 排除，
克隆仓库不会下载权重：

| 服务 | 本地目录 | vLLM architecture | 对外模型名 |
|---|---|---|---|
| Qwen3-ASR | `models/qwen3-asr-1.7b` | `Qwen3ASRForConditionalGeneration` | `Qwen/Qwen3-ASR-1.7B` |
| AmphionSPEC | `models/amphion-spec` | `AmphionASRForConditionalGeneration` | `AmphionSPEC` |

AmphionSPEC 使用兼容 `AmphionASRForConditionalGeneration` 的情感模型导出，
目录应包含权重、tokenizer、processor 和模型侧 Python 文件。

## Plugin 边界

AmphionSPEC 不能只靠 checkpoint 交给原生 vLLM。启动时还必须设置
`OPEN_AUDIO_LLM_ENABLE_LEGACY_AMPHION_ASR=1`，由本仓库的
`vllm.general_plugins` entry point 注册 `AmphionASRForConditionalGeneration`。
自包含镜像已经设置该变量并安装当前仓库，不会在构建时 clone AmphionASR。

AmphionSPEC 和 Qwen3-ASR 镜像均基于 `open-audio-llm/vllm-serving:0.32.0`。
`docker compose -f compose.vllm.yaml build` 和 `examples/configs/deploy/vllm.yaml` 生成的 Compose 配置也使用这个镜像名。升级旧的 `:local` 环境时请重新构建。
使用当前分支的 `docker/Dockerfile.vllm-serving` 重新构建，确保包含新版音频处理插件。

Qwen3-ASR 使用 vLLM 0.32 的原生模型实现，不启用 Amphion plugin、热词召回、k2、
forced aligner 或副模型。

## 校验本地模型

```bash
python scripts/verify_deployment_models.py
```

## 构建包含权重的镜像

先构建公共 vLLM runtime，再构建两套包含模型的镜像：

```bash
docker build \
  -f docker/Dockerfile.vllm-serving \
  --build-arg RUN_SERVING_TESTS=1 \
  -t open-audio-llm/vllm-serving:0.32.0 .

docker compose -f compose.asr-models.yaml build
```

公共 runtime 只复制依赖约束、安装元数据、源码和服务配置。构建上下文排除 `.venv` 和
`third_party/amphionkeys`。模型权重由两个 bundle 镜像分别复制，测试文件只在构建时挂载。

常规 CI 使用训练环境，会跳过依赖 vLLM 的用例。上面的 `RUN_SERVING_TESTS=1` 在构建时
用镜像中的 vLLM 0.32 检查音频处理、缓存和插件注册。测试在 CPU 上运行，使用临时环境
安装 pytest，无需模型权重。省略该参数时保留原有的导入与配置检查。

在已安装 pytest 的 serving 环境中也可以从仓库根目录单独运行这些测试。

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q -rs tests/test_qwen3_asr_embeds_processor.py \
    tests/test_vllm_import.py tests/test_vllm_plugin_registration.py
```

模型在镜像构建时从仓库的 `models/` 目录复制进去，因此 Pod 启动时不下载模型，也不
需要模型 URL、SHA256 或 Hugging Face token。代价是镜像较大；向远端集群部署时需要
把镜像推到该集群可访问的 registry，或者通过集群运行时的本地镜像导入命令载入节点。

本机启动：

```bash
docker compose -f compose.asr-models.yaml up
```

- Qwen3-ASR：`http://127.0.0.1:8011`
- AmphionSPEC：`http://127.0.0.1:9001`

容器服务配置使用 `recording.process_log: stderr`，vLLM 的启动信息和错误由容器日志收集。
用 `docker compose -f compose.asr-models.yaml logs -f` 或 `kubectl -n audiollm logs deployment/qwen3-asr` 查看。
启动器的 JSON 状态仍写到 stdout。本机服务配置默认将日志保存在执行目录的 `logs/process.log`。

Compose 端口仅绑定本机回环地址，服务未配置 API 鉴权。需要远程访问时，先配置
带鉴权的代理或受控网络入口，再显式调整端口发布；Kubernetes Service 默认为集群内访问。

## Kubernetes

`deploy/k8s/asr-models.yaml` 使用镜像内模型，不创建 PVC 或 initContainer：

```bash
kubectl apply -f deploy/k8s/asr-models.yaml
kubectl -n audiollm rollout status deployment/qwen3-asr --timeout=15m
kubectl -n audiollm rollout status deployment/amphion-spec --timeout=15m
```

远端 registry 部署前应把清单中的两个 `image` 改成实际镜像地址和不可变 tag/digest。
默认每个模型申请一张 GPU；共享同一张 GPU 需要由集群显式配置 device-plugin
time-slicing，清单不会假设 GPU 能隐式共享。

## 配置化 vLLM 服务

本仓库的 vLLM 服务都从 YAML 启动，无需手工 export：

```bash
open-audio-llm serve --config examples/configs/serve/vllm.yaml
open-audio-llm serve --config examples/configs/serve/tsasr.yaml
```

这两个本机示例默认监听 `127.0.0.1`，端口分别为 `8009` 和 `8010`。需要远程访问时，先配置带鉴权的代理或受控网络入口，再按需调整 `--host`。

Qwen3-ASR embedding bypass 在 `serve/vllm.yaml` 中通过 `--enable-mm-embeds` 和对应插件运行时设置开启，仍使用根项目的 `vllm.general_plugins`，无需单独安装插件子目录。原理见 [vLLM Triton Audio Embedding Bypass](../reference/vllm-triton-bypass.md)。

用说字写法 think 训练过的模型（[训练指南](training.md)）要在推理时开 think，就在 serve YAML 的 `task.arguments` 加
`--chat-template: {path: <仓库>/src/open_audio_llm/integrations/vllm/qwen3_asr_think.jinja}`，请求带 `chat_template_kwargs.enable_thinking: true`。
- `enable_thinking` 使用 JSON 布尔值。只有布尔值 `true` 会打开思考块，字符串 `"true"`、`"false"` 和数字 `1` 均保持普通转写。普通 ASR 和 TS-ASR 都可以使用此模板。
- 省略 `enable_thinking` 时，vLLM 0.32 会根据 `reasoning_effort` 推导开关，例如 `high` 开启、`none` 关闭。需要下文的写法校验时，请在请求中显式传入布尔值 `true`。
- 续写时将 `language Chinese<asr_text>那可以` 这样的前缀放在最后一条 `assistant` 消息里，设置 `continue_final_message: true` 和 `add_generation_prompt: false`。模板会保留前缀，不再添加 `<think>`，写法校验也会跳过这次请求。
- 请求和输出格式见[评测协议](evaluation.md)。

### 说字写法校验（可选中间件）

在 `task.arguments` 里加 `--middleware: open_audio_llm.integrations.vllm.spelling_guard.SpellingGuard`。
校验只处理显式设置 `chat_template_kwargs.enable_thinking: true` 的 `POST /v1/chat/completions` 音频请求，普通 ASR 和 TS-ASR 都适用。

- 按训练格式逐对核对 `「原话」，写作「字」`。每段原话和写法都要逐字出现在 `<asr_text>` 后的转写里。固定句 `这段没有说明字怎么写。` 可直接通过。
- 任一候选校验失败、说明没有闭合或缺少转写标记时，服务将原请求的 `enable_thinking` 改为 `false`，只重试一次，直接返回第二次响应。客户端需能接收不含 `</think>` 的普通转写。上游错误和置信度拒识不会触发重试。
- 流式请求会先缓存首轮 SSE，等校验通过才发送。需要保留原始 think 输出时请关闭这个中间件。
- vLLM 将说明单独放在 `reasoning` 字段时，校验会按候选编号拼接说明并核对转写。置信度拒识时会一并移除原说明。
- 普通 ASR 同时开启置信度拒识时，在 `task.repeated_arguments` 下将 `--middleware` 设为列表，依次放入 `ConfidenceGate` 和 `SpellingGuard` 的完整导入路径。置信度阈值按下文配置。

### 目标说话人 ASR（TS-ASR）

TS-ASR 使用独立服务配置 [serve/tsasr.yaml](../../examples/configs/serve/tsasr.yaml)：在注册音和混合音之间插入可学习 `[SEP]`，音频注意力使用全局窗口 `n_window_infer=1000000000`。普通 ASR 配置保持 SEP 关闭。需要分块注意力时，在 TS-ASR YAML 中设置 `COT_AUDIO_CHUNKED_ATTN: '1'` 并移除 `--hf-overrides`。实现位于 `src/open_audio_llm/tsasr/`。checkpoint-34479 的服务方式见 [评测结果](../models/ckpt34479-evaluation.md)。

TS-ASR 原生 PyTorch 推理与 vLLM 服务都在提取 Mel 前将拼接波形末尾补零到
`hop_length` 的整数倍（16 kHz 下为 160 samples，最多补 159 samples），再分别处理注册音与混合音。
服务配置关闭 prefix cache：BF16 下，同一请求的冷、热缓存计算路径可能改变
`Chinese/None` 的出字判断。关闭后会失去重复前缀的计算复用；它不保证不同 batch、
attention kernel 或 PyTorch/vLLM 之间逐 token 相同，`temperature=0` 也不提供这种保证。
每条请求可以带自己的注册时长：请求体加 `"mm_processor_kwargs": {"enroll_seconds": <秒>}`，
音频仍是「注册 + 混合」拼成的一段 wav，服务在该秒数处切开，两段各自提取 Mel。注册音和混合音各自最长 30 秒，任一段超长均返回 400。
使用 `pack_ts_transport_b64(enroll_b64, mix_b64, enroll_seconds=5)` 打包时，请求中也要传 `"mm_processor_kwargs": {"enroll_seconds": 5}`。打包函数默认按 3 秒切分。
打包时注册音和混合音都不能为空。服务会在补零前检查拼接音频，切分点之后至少要有一个混合音采样点。
`enroll_seconds` 应为 0.01 到 30 秒之间的数值，步长 0.01 秒。注册音要先补零到 160 samples 的整数倍（最多 10 ms，不改变其 Mel），否则返回 400。
vLLM 0.32 默认拒绝请求覆盖多模态参数。TS-ASR 插件只放行 `enroll_seconds`，其他预处理参数和 `media_io_kwargs` 仍受默认限制。请保持 `--trust-request-mm-kwargs` 关闭。
不带该参数时按服务端 `AMPHION_TSASR_ENROLL_SEC` 切分，旧客户端行为不变（34479 上 20/20 条输出与旧请求逐字一致）。
旧版独立交付包包含源码副本，需要更新其 TS-ASR runtime，并在启动参数中加入
`--no-enable-prefix-caching`；仅更新本仓库不会修改已运行的服务。

### 普通 ASR 置信度拒识（可选中间件）

**作用**：远处、听不清的背景人声会被模型转写成不稳定的文字。
[`confidence_gate.py`](../../src/open_audio_llm/integrations/vllm/confidence_gate.py)
是 vLLM 的 ASGI 中间件，满足下面任一条件时，把这次识别改成模型自己的「无语音」输出
`language None<asr_text>`：

- 转写开头 16 个 token 的平均 logprob 低于阈值；
- 输出撞到长度上限，并且是复读。

**来源**：问题 91。标定和评测见
[`2026-10-30-issue91-background-loops`](../experiments/2026-10-30-issue91-background-loops/README.md)。

**启用方式**：只挂在普通 ASR 服务上；TS-ASR 有自己的出字判断，不挂。在服务 YAML 里加两项：

```yaml
runtime:
  environment:
    AMPHION_CONFIDENCE_THRESHOLD: '-0.831'   # 只对 054 avg3 标定，换 checkpoint 要重标
task:
  arguments:
    --middleware: open_audio_llm.integrations.vllm.confidence_gate.ConfidenceGate
```

模块只依赖标准库。交付包可以把它作为顶层模块放进 `runtime/`，然后用
`--middleware confidence_gate.ConfidenceGate` 启用。

**只拦 HTTP `POST /v1/chat/completions`**：进程内直接调 vLLM 引擎的服务不经过这个接口，只换权重或换启动脚本都不会生效，要在解码后实现同样的规则，并在目标硬件上重新标定阈值。

**对客户端的约定**：
- 单候选请求（`n` 省略、为 `null` 或 `1`）的 `input_audio`、`audio_url` 和 `audio_embeds` 都经过拒识判定。多候选请求直接交给 vLLM。
- **返回形式不变**：上游 vLLM 统一按非流式解码，拿到完整结果、判定之后，再按客户端要求的形式返回（JSON 或 SSE）。流式客户端拿到的 chunk 不变，只是在解码结束后一次性发出，依赖逐块检测复读的客户端要注意。
- **拒识时以 stop 结束**：被拒时 `finish_reason` 一律为 `stop`；撞到上限的复读也一样，不会再触发按 `length` 判定的重解码。
- **被拒后不要重解码**：被拒的内容是空的，会把「空结果就切半重解码」的客户端逻辑触发起来，每一半单独判定，可能漏过，还多两次调用。客户端要先看 `amphion_confidence.rejected`。
- **中间结果也会被判定**：插件分不清中间结果和定稿，短音频更容易被拒，字幕会变晚或闪动，数字见实验记录第十节。
- **判定信息**：每个响应带 `amphion_confidence`，内容是分数、阈值、规则、是否拒识。只有客户端自己请求了 logprobs，响应里才有 logprobs。
- **带前缀续写**（`continue_final_message`）：
  - 前缀部分用 prompt logprobs 打分，所以前缀必须按 token 截断（audiollm-go 的 `partialPrefix` 就是这样做的）。按字截断会产生模型从不生成的 token 合并，分数会偏低。
  - 这类请求被拒时返回空续写，客户端看到 `amphion_confidence.rejected` 为真时，要自己丢掉前缀。
- **额外开销**：每次请求多算 token logprobs；带前缀的请求还要多算 prompt logprobs。

## Compose 部署

Compose 由配置生成有效文件，默认只检查配置：

```bash
open-audio-llm deploy --config examples/configs/deploy/vllm.yaml --dry-run
open-audio-llm deploy --config examples/configs/deploy/vllm.yaml
```

需要启动时，在部署 YAML 中显式设置 `operation: [up, --build]`。镜像版本、GPU 和模型只读挂载约束沿用原 profile。
`compose.vllm.yaml` 和生成的 Compose 文件均只在宿主机的 `127.0.0.1:8009` 发布服务。容器内保留 `0.0.0.0` 监听以接收端口转发。

将模型挂载到容器内的 `/models` 或其子目录时，长写法需设置 `read_only: true`，短写法需指定 `:ro`，例如 `/srv/weights:/models/main:ro`。

部署 YAML 中的镜像名、模型路径等配置需要写明实际值。启动器会拒绝 Compose 的 `$VAR` 和 `${VAR}` 插值，避免宿主机环境改变部署内容。需要由容器内的 shell 展开变量时，可用 `$$HOSTNAME` 这样的转义写法。

部署配置中的 `environment`、`build.args`、`command` 和 `entrypoint` 不应包含明文凭据。
服务可用 `environment: [VLLM_API_KEY]` 从宿主机继承密钥，`--dry-run` 预览只显示变量名。
默认校验和两份示例都使用 `operation: [config, --quiet]`。旧配置如果显式写了 `operation: [config]`，
请加上 `--quiet`，避免 Docker Compose 将继承的值打印到终端或日志中。
