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
- 12-06 11:09–11:15 UTC：两个基线作业结束，每个模型 33 个评测 exit=0（用时 45–50 分钟）。thasr 补跑 11:09Z 拿到释放的节点，11:24Z 两个模型都 exit=0。
- 12-06 17:0x UTC：补原版 Qwen3-ASR-1.7B 的 5 个普通识别测试集。这是下一轮新语种门槛要用的参照：现在的门槛只要求"比 11.17 好"，太弱。
  - 第三方基线，按官方推荐的推理方式：模型卡上的 `vllm serve`，vLLM 0.18.0（`envs/vllm-serving`，数据侧用它服务过这个模型），不用部署包、不开 MTP。打分同上（ml venv，第 7 版），关闭复用。
  - 作业 [job_qwen3asr_ml.sh](../../scripts/job_qwen3asr_ml.sh)：一个节点，每个语种一张卡、一个服务。ACP `pt-3af3p4xn`（`AmphionASR-ml-baseline-qwen3asr-1.7b-official-vllm0.18-5langs-asrtest-1node`），排队等第八轮守门放出节点。
  - 开发机冒烟（1 号卡，限 16 GB，俄语每个来源 10 句）：40 句 WER 9.71，全部标成俄语，run 记录后端 `vllm-served`。第一次冒烟失败是没设数据目录环境变量，已按 `eval_lanes.sh` 补上。
  - 报告脚本 [ml_baseline_report.py](../../scripts/ml_baseline_report.py) 加了第三列，只有普通识别一行。
- 12-06 18:06–18:22 UTC：原版 Qwen3-ASR 基线跑完（ACP `pt-3af3p4xn`，作业记录 vLLM 0.18.0），5 个评测 exit=0、覆盖率 100%、无复用、打分版本 7。W&B 5 个 run 远端 finished、有指标（泰语那个刚传完时查到 0 项指标，是远端延迟，几分钟后重查是 30 项）。全表 [report.md](report.md) 第三列。

## 结果

**执行完成**：两个模型各 34 个评测（thasr 用 v2）都覆盖率 100%、没有复用、打分版本 7，68 个 W&B run 远端都是 finished 且有指标。核对和汇总脚本是 [ml_baseline_report.py](../../scripts/ml_baseline_report.py)，全表见 [report.md](report.md)。失败的 2 个 thasr v1 run 不算在内。

**结论：两个模型都不会这 5 个语种，12.05 在大多数项上比 11.17 更差。**

| 普通识别 | 俄 | 日 | 韩 | 印尼 | 泰 |
|---|---:|---:|---:|---:|---:|
| 错误率 11.17 | 77.4 | 68.8 | 37.3 | 39.2 | 33.9 |
| 错误率 12.05 | 105.3 | 79.1 | 69.2 | 74.3 | 72.3 |
| 标成本语种 11.17 | 11.2% | 21.5% | 1.2% | 0.0% | 15.1% |
| 标成本语种 12.05 | 1.0% | 19.7% | 4.5% | 0.0% | 0.8% |
| 错误率 原版 Qwen3-ASR（12-06 18Z 补） | 11.2 | 28.8 | 13.0 | 19.4 | 12.4 |
| 标成本语种 原版 Qwen3-ASR | 97.6% | 89.0% | 97.0% | 72.4% | 91.9% |

- 12.05 加了阿语之后更容易标成阿语：印尼语 78% 标成阿语，泰语 28%，韩语 21%。11.17 大多标成英语，俄语则多标成西语（54%）。
- TS（v1 / v2 / 跨语种）：12.05 误报少得多，漏识多得多。例如俄语 TS v2 误报 180 → 20、漏识 624 → 1,540。TS v1 / v2 的错误率除日语外都比 11.17 高（日语 TS v2 87.2 → 84.2），跨语种 TS 五个语种都更高。
- 热词：给了正确热词（gold）时 12.05 的召回大多更高（俄 28.9 → 32.4、日 39.7 → 55.9、韩 69.9 → 77.1、印尼 75.9 → 79.7、泰 36.2 → 48.7），其余模式大多更差。
- 背景人声：只有日语 12.05 更好（103.6 → 75.7），其余更差。

**对下一轮门槛的含义**：
- **原版 Qwen3-ASR 的参照已补齐**（上表第 5、6 行，官方 vLLM 推理、同一打分口径）：错误率 11–29，本语种标签 72–98%。11.17 / 12.05 的错误率是它的 2–9 倍。印尼语原版有 19% 标成马来语，标签门槛如果写成"≥ 93%"，原版自己也过不了，写门槛时要考虑这一点。
- 照葡语的写法，"新语种比 11.17 好"这条门槛在这样低的基线上很容易过，说明不了模型真的会了。普通识别还要报告和原版 Qwen3-ASR 的差距：12-03 旧打分下原版的本语种标签是 78–100%。下一轮开始前，要用官方 vLLM 推理把原版在 5 个 asr-test 上补测一遍。
- 12-03 的旧基线用的是 multilingual_asr_bench v2，测试集不同，和这里的数字不能直接比。例如日语标签 57% 对 21.5%。
