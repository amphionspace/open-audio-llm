# 安装

所有插件和脚本都已经合并到根项目。只需要在仓库根目录安装，不要进入
`src/open_audio_llm/integrations/vllm/plugin/` 单独执行 `pip install -e .`。

## 环境与 extras

| 环境 | 安装命令 | 用途 |
| --- | --- | --- |
| 基础 | `pip install -e .` | 模型组件与 CLI |
| 训练 / 数据 / 开发 | `pip install -e ".[hf,swift,data,tracking,dev]"` | ms-swift SFT、Catalog 在线数据、W&B 记录、测试 |
| vLLM serving | 见下文“vLLM serving 环境”，约束 `constraints/vllm-serving.txt`；镜像按 `docker/Dockerfile.vllm-serving` 构建 | 交付包、`open-audio-llm serve`、Compose 镜像与部署模型评测（vLLM 0.32，CUDA 12.9） |
| 实验跟踪 | `pip install -e ".[tracking]"` | W&B 同步 |

`data` 和 `lance` 通过 Git 安装与 CI 相同提交的 `audio-data-contract`，需要能读取该仓库。
训练前的数据来源检查和训练进程都从 `runtime.python` 所在环境导入该包。数据 YAML 的 `catalog` 和 `roots`
仍可指向相邻仓库中的文件，避免将该仓库的 `src` 加入 `PYTHONPATH`，以免覆盖已安装的版本。
首次使用 SFT 或 GRPO 示例时，参照 `../audio-data-contract/roots.example.json` 在同一目录创建本机的
`roots.json`，把所用数据的别名映射到本机绝对路径。已有映射文件时，可直接修改数据 YAML 中的 `roots`。
启动器在训练前读取这份文件，`--dry-run` 只预览配置。

旧标签 `v0.2.1` 缺少训练预检用的来源键接口，但版本号与固定提交相同。已有环境可用
`python -c 'from audio_data_contract import load_holdouts, provenance_of, record_source_keys, source_key_specs'`
检查。若导入失败，请在新环境中按上表安装训练依赖。

## vLLM serving 环境

交付包、`open-audio-llm serve`、Compose 镜像和要部署模型的评测都使用
`constraints/vllm-serving.txt` 中的 vLLM 0.32 已验证线（torch 2.13、Transformers 5.19）。
用 CUDA 12.9 构建：NVIDIA 驱动 570 起可用；PyPI 默认的 vLLM/torch 是 CUDA 13，
要求驱动 580 起，所以安装时必须带下面的索引和约束。

```bash
conda create -n vllm-serving-032 python=3.11 -y
conda activate vllm-serving-032
cd /path/to/open-audio-llm
python -m pip install -U pip
python -m pip install -e ".[vllm]" -c constraints/vllm-serving.txt \
  --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
python -c 'import torch, vllm.model_executor.models.qwen3_asr; print(torch.__version__, torch.version.cuda, vllm.__version__)'
```

通过标准：输出 `2.13.0+cu129 12.9 0.32.0`。`torchcodec` 固定为 CPU 构建
（`0.17.0+cpu`）：PyPI 版链接 CUDA 13 的库，会让 `import vllm` 在本环境失败，
而 0.17 没有 CUDA 12.9 构建；没有 ffmpeg 时 vLLM 改用 soundfile 解码音频。
该路径还需要系统 C 编译器（例如 Debian/Ubuntu 的 `build-essential`），否则
Torch Inductor/Triton 可能在模型 warmup 时失败。

GRPO 的 vLLM rollout 也以 0.32.0 为目标，见[训练入口](../guides/training.md)。
`requirements.txt` 用于独立训练环境，不要与这份 CUDA 约束混装。
`qwen-asr==0.0.6` 要求 Transformers 4.57.6，不能与上述环境共存；
依赖它的训练任务不能直接启用进程内 rollout。独立 server 示例使用通用 Audio-LLM 后端，
也需要兼容的 ms-swift；仓库 CI 的 `ms-swift==4.5.3` 要求 `transformers<5.17.0`，
不适用于上述环境。ms-swift 的 server 模式也会在训练端检查本地 vLLM。

在上述 0.32 环境中，`ms-swift==4.6.2` 已通过 `pip check` 和单卡 Qwen3-ASR-0.6B
解码器权重重载测试。可用本地 checkpoint 复现：

```bash
python -m pip install -c constraints/vllm-serving.txt 'ms-swift==4.6.2' pytest
CUDA_VISIBLE_DEVICES=0 OAL_TEST_QWEN3_ASR_DIR=/path/to/Qwen3-ASR-0.6B \
  python -m pytest -q tests/test_grpo_vllm_rollout.py
```

该测试从 checkpoint 读取文本权重，只在内存中替换一个参数并从 vLLM 读回。

运行 `examples/configs/train/grpo.yaml` 时，在训练端的上述 vLLM 0.32 环境中补装
Catalog、W&B、DeepSpeed 和训练插件所需的依赖。独立 rollout 服务可跳过这一步。

```bash
python -m pip install -c constraints/vllm-serving.txt -e '.[data,tracking]' \
  'ms-swift==4.6.2' pypinyin rapidfuzz ujson deepspeed
python -m pip check
```

### Qwen3-ASR 普通语音训练

在上述环境中使用 Transformers 5.19 原生模型，不安装 `qwen-asr`。如果原始
`config.json` 包含 `thinker_config`，先转换到**不存在的新目录**，不要直接用
`AutoModel` 加载旧权重。已有原生 `audio_config`、`text_config` 的模型跳过转换。

```bash
python -m open_audio_llm.scripts.convert_qwen3_asr \
  --source /path/to/Qwen3-ASR-0.6B --output /path/to/Qwen3-ASR-0.6B-hf
CUDA_VISIBLE_DEVICES=0 OAL_TEST_QWEN3_ASR_HF_DIR=/path/to/Qwen3-ASR-0.6B-hf \
  python -m pytest -q tests/test_grpo_vllm_rollout.py::test_native_policy_training_and_rollout_share_audio_and_weights
```

转换已在 0.6B 单文件、1.7B 分片模型上验证。0.6B 重载后全部 612 个张量与原件
一致。单卡合成音频测试覆盖训练前向、反向、策略与 rollout 音频向量对齐，以及同一
prompt 的两次单 token 采样和 logprob 返回。测试通过 `GRPOTrainer` 触发 rollout，
确认同一步只同步一次；用 SGD 更新文本模型末层归一化权重并推进 `global_step` 后，
下一次 rollout 从 vLLM 读回的权重与策略模型逐元素相等。

要验证训练入口，还需安装 Catalog 数据依赖（`data` extra）和 `rapidfuzz`、`pypinyin`、
`ujson`。以下用例通过 `torchrun` 运行两步 GRPO，使用临时生成的合成音频、
`qwen3_asr_presence` 和 `presence_contrast`，检查训练步数、梯度及 vLLM 进程组清理。
它不保存 checkpoint、不上传日志，也不衡量识别效果。

```bash
CUDA_VISIBLE_DEVICES=0 OAL_TEST_QWEN3_ASR_HF_DIR=/path/to/Qwen3-ASR-0.6B-hf \
  python -m pytest -q 'tests/test_catalog_training.py::test_native_grpo_trains_two_steps_with_vllm[1]'
CUDA_VISIBLE_DEVICES=0,1 OAL_TEST_QWEN3_ASR_HF_DIR=/path/to/Qwen3-ASR-0.6B-hf \
  python -m pytest -q 'tests/test_catalog_training.py::test_native_grpo_trains_two_steps_with_vllm[2]'
```

TRL 0.29.1 仍会提示 vLLM 0.32 不在其支持列表中。含 SEP 的 TS-ASR、Target SOT
仍使用旧训练环境，转换器不会丢弃这些模型的 SEP 权重。

## 评测环境

评测由独立的 AmphionEval 提供，评测环境不加载模型权重，单独建环境，见
[使用 AmphionEval 评测](../guides/evaluation.md)。

## 下一步

- 填写 [examples/configs](../../examples/configs/README.md) 中的 YAML，先 `--dry-run` 预览。
- 训练入口见 [训练入口与复现](../guides/training.md)，部署见 [部署](../guides/deployment.md)。
