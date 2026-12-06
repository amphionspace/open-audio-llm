# 新语种基线：11.17、12.05（pack-mtp-cap，不开 MTP）和原版 Qwen3-ASR（官方 vLLM 0.18.0），第 7 版打分

- 11.17：34 个 run，34 个通过核对（覆盖率 100%、无复用、打分版本 7）
- 12.05：34 个 run，34 个通过核对（覆盖率 100%、无复用、打分版本 7）
- 原版 Qwen3-ASR：5 个 run，5 个通过核对（覆盖率 100%、无复用、打分版本 7）

## ru

| 评测 | 11.17 | 12.05 | 原版 Qwen3-ASR |
|---|---|---|---|
| asr（ru-asr-test） | 77.43；标Russian 11.2%（Spanish 54%, English 33%） | 105.34；标Russian 1.0%（English 58%, Spanish 26%） | 11.24；标Russian 97.6%（English 1%, Czech 0%） |
| babble（asr-babble-bench-ru） | 101.79；误报 3/400；漏识 1/1000 | 111.34；误报 3/400；漏识 1/1000 | 未跑 |
| TS v1（ts-asr-benchmark-ru） | 64.67；误报 131/6480；漏识 512/6960 | 87.64；误报 12/6480；漏识 1272/6960 | 未跑 |
| TS v2（ts-asr-benchmark-ru） | 64.58；误报 180/8640；漏识 624/8520 | 87.47；误报 20/8640；漏识 1540/8520 | 未跑 |
| 跨语种 TS（ts-asr-crosslingual-ru） | 65.48；误报 1/480；漏识 106/720 | 87.28；误报 1/480；漏识 140/720 | 未跑 |
| 热词（hotword-bench-ru） | none 74.8 / 召回 12.8 · gold 68.1 / 召回 28.9 · k50 55.2 / 召回 28.4 · k50_no_gold 59.1 / 召回 18.5 | none 96.2 / 召回 5.8 · gold 72.4 / 召回 32.4 · k50 88.9 / 召回 17.5 · k50_no_gold 91.4 / 召回 9.4 | 未跑 |
| TS 热词（ts-asr-hotwords-ru） | none 64.5 / 召回 27.5 · random 62.2 / 召回 57.4 · interferer 70.1 / 召回 49.3 | none 90.3 / 召回 18.4 · random 86.3 / 召回 38.2 · interferer 99.8 / 召回 33.4 | 未跑 |

## ja

| 评测 | 11.17 | 12.05 | 原版 Qwen3-ASR |
|---|---|---|---|
| asr（ja-asr-test） | 68.75；标Japanese 21.5%（English 49%, Chinese 19%） | 79.06；标Japanese 19.7%（English 38%, Chinese 23%） | 28.79；标Japanese 89.0%（Chinese 4%, Hindi 1%） |
| babble（asr-babble-bench-ja） | 103.63；误报 2/400；漏识 38/1000 | 75.67；误报 2/400；漏识 33/1000 | 未跑 |
| TS v1（ts-asr-benchmark-ja） | 87.84；误报 145/6480；漏识 701/6960 | 85.51；误报 40/6480；漏识 1529/6960 | 未跑 |
| TS v2（ts-asr-benchmark-ja） | 87.22；误报 200/8640；漏识 892/8520 | 84.23；误报 70/8640；漏识 1867/8520 | 未跑 |
| 跨语种 TS（ts-asr-crosslingual-ja） | 94.50；误报 2/480；漏识 60/720 | 97.75；误报 0/480；漏识 75/720 | 未跑 |
| 热词（hotword-bench-ja） | none 69.5 / 召回 16.5 · gold 58.6 / 召回 39.7 · k50 62.2 / 召回 28.5 · k50_no_gold 67.7 / 召回 18.0 | none 74.7 / 召回 13.8 · gold 54.3 / 召回 55.9 · k50 67.2 / 召回 29.0 · k50_no_gold 74.3 / 召回 15.3 | 未跑 |
| TS 热词（ts-asr-hotwords-ja） | none 94.7 / 召回 9.8 · random 82.7 / 召回 30.0 · interferer 88.4 / 召回 25.4 | none 94.6 / 召回 9.0 · random 89.9 / 召回 32.4 · interferer 98.3 / 召回 26.0 | 未跑 |

## ko

| 评测 | 11.17 | 12.05 | 原版 Qwen3-ASR |
|---|---|---|---|
| asr（ko-asr-test） | 37.31；标Korean 1.2%（English 85%, Chinese 13%） | 69.22；标Korean 4.5%（English 59%, Arabic 21%） | 12.97；标Korean 97.0%（Chinese 1%, English 1%） |
| babble（asr-babble-bench-ko） | 39.32；误报 0/400；漏识 3/1000 | 84.13；误报 0/400；漏识 0/1000 | 未跑 |
| TS v1（ts-asr-benchmark-ko） | 46.01；误报 301/6480；漏识 440/6960 | 50.54；误报 53/6480；漏识 663/6960 | 未跑 |
| TS v2（ts-asr-benchmark-ko） | 46.59；误报 380/8640；漏识 567/8400 | 51.03；误报 69/8640；漏识 827/8400 | 未跑 |
| 热词（hotword-bench-ko） | none 32.8 / 召回 37.7 · gold 24.9 / 召回 69.9 · k50 27.0 / 召回 54.5 · k50_no_gold 27.5 / 召回 41.8 | none 59.1 / 召回 28.1 · gold 36.0 / 召回 77.1 · k50 53.1 / 召回 49.0 · k50_no_gold 55.2 / 召回 30.9 | 未跑 |
| TS 热词（ts-asr-hotwords-ko） | none 51.4 / 召回 23.9 · random 45.1 / 召回 67.8 · interferer 51.2 / 召回 58.7 | none 55.4 / 召回 19.9 · random 49.3 / 召回 70.3 · interferer 55.4 / 召回 62.3 | 未跑 |

## id

| 评测 | 11.17 | 12.05 | 原版 Qwen3-ASR |
|---|---|---|---|
| asr（id-asr-test） | 39.17；标Indonesian 0.0%（English 71%, Spanish 13%） | 74.26；标Indonesian 0.0%（Arabic 78%, English 14%） | 19.38；标Indonesian 72.4%（Malay 19%, Chinese 3%） |
| babble（asr-babble-bench-id） | 73.19；误报 4/400；漏识 7/1000 | 86.03；误报 6/400；漏识 0/1000 | 未跑 |
| TS v1（ts-asr-benchmark-id） | 77.74；误报 511/6480；漏识 318/6960 | 83.44；误报 466/6480；漏识 322/6960 | 未跑 |
| TS v2（ts-asr-benchmark-id） | 77.88；误报 683/8640；漏识 408/8520 | 83.10；误报 608/8640；漏识 381/8520 | 未跑 |
| 跨语种 TS（ts-asr-crosslingual-id） | 76.35；误报 13/480；漏识 113/720 | 85.94；误报 12/480；漏识 100/720 | 未跑 |
| 热词（hotword-bench-id） | none 44.5 / 召回 34.1 · gold 35.2 / 召回 75.9 · k50 34.5 / 召回 61.6 · k50_no_gold 41.2 / 召回 36.1 | none 78.2 / 召回 13.0 · gold 51.9 / 召回 79.7 · k50 55.3 / 召回 59.5 · k50_no_gold 64.5 / 召回 26.4 | 未跑 |
| TS 热词（ts-asr-hotwords-id） | none 76.9 / 召回 42.3 · random 71.6 / 召回 76.5 · interferer 78.8 / 召回 72.6 | none 83.8 / 召回 18.2 · random 78.7 / 召回 46.5 · interferer 86.1 / 召回 41.6 | 未跑 |

## th

| 评测 | 11.17 | 12.05 | 原版 Qwen3-ASR |
|---|---|---|---|
| asr（th-asr-test） | 33.86；标Thai 15.1%（English 56%, Chinese 26%） | 72.31；标Thai 0.8%（Chinese 44%, Arabic 28%） | 12.36；标Thai 91.9%（Chinese 3%, Cantonese 2%） |
| babble（asr-babble-bench-th） | 51.23；误报 2/400；漏识 6/1000 | 84.23；误报 4/400；漏识 3/1000 | 未跑 |
| TS v1（ts-asr-benchmark-th） | 46.89；误报 199/6480；漏识 583/6960 | 61.11；误报 100/6480；漏识 725/6960 | 未跑 |
| TS v2（ts-asr-benchmark-th） | 47.51；误报 276/8640；漏识 734/8520 | 61.74；误报 143/8640；漏识 884/8520 | 未跑 |
| 跨语种 TS（ts-asr-crosslingual-th） | 65.11；误报 3/480；漏识 175/720 | 76.31；误报 1/480；漏识 172/720 | 未跑 |
| 热词（hotword-bench-th） | none 34.2 / 召回 13.1 · gold 32.6 / 召回 36.2 · k50 32.3 / 召回 21.1 · k50_no_gold 34.5 / 召回 13.3 | none 68.5 / 召回 6.4 · gold 51.3 / 召回 48.7 · k50 59.4 / 召回 17.3 · k50_no_gold 63.5 / 召回 7.7 | 未跑 |
| TS 热词（ts-asr-hotwords-th） | none 52.4 / 召回 8.8 · random 46.4 / 召回 36.5 · interferer 49.1 / 召回 24.7 | none 65.7 / 召回 6.6 · random 70.4 / 召回 29.2 · interferer 74.2 / 召回 23.2 | 未跑 |

run 目录：11.17 `/workspace/data/ae-runs/whitebox-merge-v18a-es116inc/runs/`；12.05 `/workspace/data/ae-runs/ts-overlap-t32-noctxr7-s19332/runs/`；原版 Qwen3-ASR `/workspace/data/ae-runs/qwen3-asr-1.7b/runs/`
