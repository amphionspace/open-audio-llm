# J. S1 连接器对齐（2026-12-14 至 12-15）

**结论**：冻结 D60 编码器（k=4，240 ms）和冻结 Qwen4-35B-A3B，只训两层 MLP 连接器（6,822,400 参数），1 个 epoch（约 2,000 h 转写语料，9,005 步，8×A800 4.8 h，约 39 GPU 时）后，中文 AISHELL-1 dev/test 字错率 8.41%/7.20%，英文 LibriSpeech dev-other/test-clean 词错率 8.28%/3.33%。按 D60 CTC 探针自己的口径（同清单、同参考、按说话人配对重抽 2,000 次），中文 8.78 对 21.61（好 12.8 [11.4, 14.3] 个百分点），英文 8.26 对 47.39（好 39.1 [36.5, 41.9]）。模型确实在用音频：正常比错配好 +96.7 / +99.4 个百分点。两个遗留问题转 S2：静音输入全部幻觉（训练无无语音样本）；接连接器后事件 mAP 52.32，比 D60 的 54.54 低 2.2 [−3.0, −1.2] 个百分点，其中约 1 个百分点来自连接器结构本身（未训练连接器 −1.0），转写训练再丢约 1.2，并在第 1128 步后不再加重。

## 决定
- 连接器用两层 MLP，取消单线性对照（用户 12-14，依据见 I-encoder-probe.md“S1 连接器结构”）。
- 跳过 MiMo-9B 全量，直接 Qwen4-35B-A3B（用户 12-14）。MiMo checkpoint-100 只用来验收评测链路：中/英子集 18.5%/18.2%。
- 早停、资源告警、坏样本处置、最终评测协议在开跑前锁定（`scratch/fd-impl/acp-s1/S1-RUNBOOK.md`，含决策记录）；GPT 6.3 评审 `scratch/fd-review-1214/s1-35b/`。

## 训练过程要点
- 跳变在第 160–190 步（约 36–42 h 音频），与 MiMo（约 40–48 h）相近；checkpoint-564 早期解码即达中 10.1% / 英 10.4%（子集）。
- 验证 loss 每 1128 步：0.863 → 0.628，单调下降；900 个日志点无非有限值。
- 显存：整卡最少余 4.16 GiB（DDP，1500 帧，expandable_segments）。主机：训练进程 anon 约 460 GiB 后持平，容器 current 到 693/944 GiB（增长是可回收页缓存）。
- 数据：yodas_ja 4 条 wav 短于声明时长导致第一次短跑崩溃，lists-v2 去掉，并交数据线复核。

## 其余评测集（AmphionEval asr，最终连接器）

| 集 | 条数 | WER % | CER % |
|---|---:|---:|---:|
| WenetSpeech test_meeting | 1000 | 15.69 | 15.79 |
| GigaSpeech test（989/1000 可读） | 989 | 17.86 | 9.81 |
| FLEURS es / pt / ru / id | 各 200 | 10.55 / 12.56 / 20.44 / 19.07 | 5.82 / 5.76 / 8.10 / 9.89 |
| FLEURS ar / ja / ko / th | 各 200 | 31.20 / 45.64 / 30.40 / 37.93 | 12.86 / 28.75 / 15.91 / 21.31 |

8 个小语种每种只有约 37.5 h 训练数据（中英各约 850 h），只作单列参考。日、泰的 WER 是 AmphionEval 分词后的词错率，看 CER 更合适。

## 事件探针（FSD50K dev 列表，200 类线性探针，3 种子，按上传者配对重抽）

| 特征 | mAP | 比 D60 |
|---|---:|---|
| D60 末层 | 54.54 | — |
| + 未训练连接器 | 53.53 | −1.0 [−1.6, −0.1] |
| + checkpoint 564 / 1128 / 2256 / 3384 | 51.84 / 52.75 / 52.32 / 52.48 | −2.7 / −1.8 / −2.2 / −2.1 |
| + 最终连接器 | 52.32 | −2.2 [−3.0, −1.2] |

探针是“整段平均 + 线性读出”，只说明线性可读的信息变少，不等于思考模型用不上；但已过事先定的风险线（>1 个百分点且区间支持），S2 不能只接着训转写。

## 产物
- 连接器：`repo/oal-live-next/runs/duplex-s1-qwen4-full/tasks/run/attempts/001/artifacts/training/trained.safetensors`（= checkpoint-9005）。
- 解码：`repo/oal-live-next/runs/duplex-s1-qwen4-final-decode-4gpu/tasks/run/attempts/001/artifacts/decode/`；打分脚本 `scratch/fd-impl/s1-data/{early_gate,ctc_protocol_score}.py`；事件探针 `scratch/fd-impl/bin/e1_{extract,probe}_conn.py`，结果 `scratch/fd-impl/probe-e1/results-s1conn-final/`。
