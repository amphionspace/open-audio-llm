# 任务 36：新语种（俄、日、韩、印尼、泰）基线，第 7 版打分

## 目标

下一轮要加俄、日、韩、印尼（泰语晚一些）。门槛沿用葡语那套：自己语种的标签、热词、TS 要比 11.17 好，原有语种不能比 12.05 差。

这里先用新的评测集和第 7 版打分，把 11.17 和 12.05 在这 5 个语种上的基线测出来。这件事和第八轮选哪个臂无关，所以趁 12-06 空出来的 2 个节点先跑。

## 输入

- **评测集**：amphion-eval c9a16e1（main，`feat/ml-eval-sets` 合入）登记的 34 个新语种评测集，版本 `@v1-20261204`（TS 基准另有 v2）。和阿语那 7 个一一对应：
  - `<lang>-asr-test`（普通识别）
  - `asr-babble-bench-<lang>`
  - `hotword-bench-<lang>`、`ts-asr-hotwords-<lang>`
  - `ts-asr-benchmark-<lang>` v1 / v2
  - `ts-asr-crosslingual-<lang>`（韩语没有：双语说话人太少）
- **数据**：都在 registry（`ml_eval_v1.yaml` 等）。提交前抽查了 67 个数据集：49 个 audio-index 共 980 个文件、18 个 Lhotse 清单共 285 条录音，全部在本地。
- **打分**：第 7 版（`NATIVE_SCORING_VERSION = 7`），韩语和泰语改为按字符算，和日语一样。用单独的 venv `/workspace/data/ts-overlap-20261119/ml-baseline/ae-c9a16e1-venv`（`--system-site-packages`，建法同 `ae-ca7d87f-venv`）。shared env 里的 cn2an 0.5.24、opencc 0.1.7、whisper-normalizer 0.1.15、wandb 0.30.0 正好就是 0.16.0 固定的版本。
- **模型**（ae 缓存名）：
  - 11.17 = `whitebox-merge-v18a-es116inc`
  - 12.05 = `ts-overlap-t32-noctxr7-s19332`（第七轮终版，和交付包是同一份权重）
- **推理栈**：同所有守门评测，`shared/pack-mtp-cap`，不开 MTP，关闭预测复用（`NO_REUSE=1`）。
- **原版 Qwen3-ASR**：12-03 那次用的是官方 vLLM 0.18.0 单独起服务，和我们的打包推理栈不同。按"第三方基线用官方推理方式"的规则，原版这次不放进去，以后只在 5 个普通识别集上单独补测。

## 方法

- 模板：[make_ml_templates.py](../../scripts/make_ml_templates.py) 由阿语模板（`configs/ar-templates`，任务 30）生成 `configs/ml-templates/ml/`，只改 `eval_set`。
- 分通道：每个模型一个 ACP 节点，4 条通道（每条一个普通识别服务、一个 TS 服务）。34 个评测按请求条数从多到少依次放进当前最空的通道（共 34.5 万条，每条通道约 8.6 万条）。条数取自 registry 的 record_count，记在 `ml-baseline/set-sizes.json`。
- 作业：[job_ml_baseline.sh](../../scripts/job_ml_baseline.sh)，由 `job_t31_gate_submit.sh` 提交。W&B 先离线记录再上传，不会卡住评测。

## 完成条件

- **执行完成**：两个模型的 34 个评测都 rc=0、覆盖率 100%，summary 的打分版本是 7，W&B 远端 finished 且有指标。
- 这是基线测量，不设质量门槛。

## 进展

- 12-06 10:2x UTC：提交两个 1 节点作业，都立即调度：
  - 11.17：`pt-bcl2mzws`，`AmphionASR-ml-baseline-1117-v18aes116inc-ru-ja-ko-id-th-34sets-aev7-capstack-1node`，节点 10.119.16.80
  - 12.05：`pt-y7amspob`，`AmphionASR-ml-baseline-1205-r7s19332-ru-ja-ko-id-th-34sets-aev7-capstack-1node`，节点 10.119.17.35
  - 日志：`/workspace/data/ts-overlap-20261119/ml-baseline/gate-ml-{1117,1205}/logs/`。按阿语基线的吞吐估算，约 70 分钟跑完。
- 12-06 10:29 UTC：两个模型的 `thasr`（th-asr-test）都 exit=2，ae 报 `Supervision outside audio: THA_6c31b81f09b0_2415.892_2418.729`。
  - 是评测数据的问题：gigaspeech_bench `th-eval-v1-20261203` test 里这一条的结尾比录音长 0.046 秒，ae 只容许 1 个采样点。
  - 按 ae 的容差查了 5 个 asr-test，只有这一条。ja、ru 有几条超出不到 1 个采样点，能过。
  - 评测集不由我改。已发给 amphiondata-8e，请数据侧发新版本、在 amphion-eval 登记，之后我单独补跑 thasr。其余 33 个评测照常在跑。
- 12-06 10:4x UTC：数据侧修好，发了 `asr/th-asr-test@v2-20261206`。
  - 数据是 `gigaspeech_bench@th-eval-v1.1-20261206`（adc #405）：只把那一条的 duration 从 2.837 裁到 2.791375，正好到录音结尾；其余 19,425 条和文本都不变。旧版本写了 superseded_by。
  - 固定的 c9a16e1 环境能从 `/workspace/data/ae-state/eval-sets` 读到 v2，哈希校验通过；新数据按 ae 的容差查过，没有超界的行。
  - `make_ml_templates.py` 加了 `REPLACED`，thasr 模板改指向 v2。其余 33 个模板不变，在跑的作业不受影响（thasr 在那两个作业里已经结束）。
  - 补跑：[job_ml_thasr.sh](../../scripts/job_ml_thasr.sh)，一个节点同时跑两个模型的 thasr，每个模型一张卡、只起普通识别服务。ACP `pt-ardg3sis`（`AmphionASR-ml-baseline-thasr-v2-1117-and-1205-asronly-aev7-capstack-1node`），10:51Z 提交，配额满，排队等基线节点释放。

## 结果

（待填）
