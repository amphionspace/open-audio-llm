"""AF-435 方案第 2 项：ctx-v1 合成 TS 子集上，"判目标不在"和"真实注册音 vs TTS 克隆混合音"的声音相似度有没有关系，
以及这个相似度落在阶段 1 硬负样本（SIM_NEG，HARD_POOL）教模型拒掉的区间的哪里（CPU，只读已有评测输出）。

相似度模型与 ts-asr-benchmark / 阶段 1 硬负样本相同：WeSpeaker ECAPA-TDNN512-LM（ONNX），经 adc voice_check.Embedder；
注册音、混合音都取整段，但先去掉 ≥10 ms 的数字静音（全 0）：这个模型对补零很敏感（一段音频后补 5 s 全 0，和原段
的余弦从 1.0 掉到 −0.03），ctx-v1 有 23 个注册音含 >0.1 s 的全 0 段（12-06 复核）。参照：
- 阶段 1 硬负样本（ft_enc_replay.py HARD_POOL 注释）：入选注册人与干扰人余弦 中位 0.56，p10 0.48，p90 0.64；
- 真实同人：first-other（11.17 run）记录里注册音对目标本人的 speaker_sims。
usage（k2 env python）：ctxv1_clone_similarity.py OUT_DIR"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, "/workspace/workspace/mingdong/repo/audio-data-contract/scripts/ts_real")
import voice_check  # noqa: E402

AE = Path("/workspace/data/ae-runs")
RUNS = {  # ctx-v1 run（同守门栈、第 6 版打分），阶段 1 中途点来自 ACP pt-s0crsqd8 / pt-46m2tpxn
    "11.17": "whitebox-merge-v18a-es116inc/runs/run-20261204T092026Z-ca8e8dcc",
    "t29-s10k": "ts-overlap-t29simnegasr-s10000/runs/run-20261205T120435Z-a0cc11e0",
    "t29-s30k": "ts-overlap-t29simnegasr-s30000/runs/run-20261205T120433Z-124d1de4",
    "encreplay-s30k": "ts-overlap-encreplay001-s30000/runs/run-20261205T120502Z-6a51cb5a",
    "t31-s20k": "ts-overlap-t31-dialog-s20000/runs/run-20261205T120533Z-81955060",
    "t31-s30k": "ts-overlap-t31-dialog-s30000/runs/run-20261205T112635Z-085a9785",
    "r7": "ts-overlap-t32-noctxr7-s19332/runs/run-20261205T045713Z-3b5ee4b2",
}
FIRST_OTHER_1117 = "whitebox-merge-v18a-es116inc/runs/run-20261204T091248Z-9a2df79a"
AUDIO = Path("/workspace/data/datasets/context_correction_zh/source/v1-20261018")
INDEX = Path("/workspace/data/datasets/context_correction_zh/versions/v1-20261018/audio-index.jsonl.gz")
EMBED_PY = "/workspace/workspace/mingdong/miniconda3/envs/k2/bin/python"
EMBED_MODEL = "/workspace/model/wespeaker-ecapa-tdnn512-LM/voxceleb_ECAPA512_LM.onnx"
HARD_NEG = {"p10": 0.48, "median": 0.56, "p90": 0.64}  # ft_enc_replay.py, HARD_POOL 注释
ZERO_RUN = 160  # 10 ms at 16 kHz: shorter runs of exact zeros are ordinary quantized quiet samples
BINS = [(-1, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.01)]


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def strip_zero_runs(w):
    z = np.concatenate([[0], (w == 0).astype(np.int8), [0]]); d = np.diff(z)
    keep = np.ones(len(w), bool)
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s >= ZERO_RUN:
            keep[s:e] = False
    return w[keep]


def empty(pred):
    return not "".join(ch for ch in (pred or "") if ch.isalnum())


def main(out):
    import gzip
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    index = {r["cut_id"]: r for r in map(json.loads, gzip.open(INDEX, "rt"))}
    samples = {x["id"]: x for x in jl(AE / RUNS["11.17"] / "samples.jsonl")}
    ts = sorted(i for i, x in samples.items() if x["task"] == "ts_asr")
    items = {}
    for i in ts:
        r = samples[i]["record"]; sl = {s["purpose"]: s["ref"]["cut_id"] for s in r["audio_slots"]}
        sib = samples.get(i.replace("synthetic_ts", "synthetic"), {}).get("record", {}).get("metadata", {})
        items[i] = dict(enroll=sl["enrollment"], mix=sl["mixture"], voice=r["metadata"]["voice_id"],
                        corpus=sib.get("voice_corpus") or r["metadata"]["enrollment_utt"].split(":")[0])
    cache = out / "embeddings-zerostrip.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); emb = dict(zip(z["keys"].tolist(), z["vectors"]))
    else:
        emb = {}
    need = sorted({v["enroll"] for v in items.values()} | {v["mix"] for v in items.values()} - set(emb))
    if need:
        embedder = voice_check.Embedder(EMBED_PY, EMBED_MODEL, threads=8)
        for n, cut in enumerate(need):
            w, sr = sf.read(Path("/workspace/data") / index[cut]["relative_path"], dtype="float32")
            assert sr == 16000, (cut, sr)
            v = embedder(strip_zero_runs(w if w.ndim == 1 else w.mean(1))); emb[cut] = v / np.linalg.norm(v)
            if n % 200 == 0:
                print(f"embedded {n}/{len(need)}", file=sys.stderr, flush=True)
        embedder.close()
        np.savez(cache, keys=np.array(list(emb)), vectors=np.stack(list(emb.values())))
    for v in items.values():
        v["cos"] = float(emb[v["enroll"]] @ emb[v["mix"]])
    preds = {}
    for name, rel in RUNS.items():
        p = {x["id"]: x for x in jl(AE / rel / "predictions.jsonl")}
        missing = [i for i in ts if i not in p]
        assert not missing, (name, len(missing))
        preds[name] = {i: empty(p[i]["prediction"]) for i in ts}

    lines = ["# ctx-v1 合成 TS：注册音对克隆混合音的声音相似度（ECAPA 余弦）与判\"不在\"", ""]
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
    q = lambda xs: " / ".join(f"{np.percentile(xs, p):.2f}" for p in (10, 50, 90))
    lines += ["## 相似度分布（p10 / 中位 / p90）", "", "| 组 | 条数 | 余弦 |", "|---|---:|---:|"]
    for corpus in sorted({v["corpus"] for v in items.values()}) + ["全部"]:
        xs = [v["cos"] for v in items.values() if corpus in ("全部", v["corpus"])]
        lines.append(f"| ctx-v1 {corpus}：注册音 vs 克隆混合音 | {len(xs)} | {q(xs)} |")
    lines.append(f"| 阶段 1 硬负样本：注册人 vs 干扰人（不同人） | — | {HARD_NEG['p10']:.2f} / {HARD_NEG['median']:.2f} / {HARD_NEG['p90']:.2f} |")
    fo = [x["record"]["metadata"] for x in jl(AE / FIRST_OTHER_1117 / "samples.jsonl")]
    same = [m["speaker_sims"][m["target_speaker"]] for m in fo if m.get("target_speaker") in m.get("speaker_sims", {})]
    other = [s for m in fo for k, s in m.get("speaker_sims", {}).items() if k != m.get("target_speaker")]
    lines.append(f"| first-other 真实会议：注册音 vs 目标本人 | {len(same)} | {q(same)} |")
    lines.append(f"| first-other 真实会议：注册音 vs 其他人 | {len(other)} | {q(other)} |")
    in_hard = sum(HARD_NEG["p10"] <= v["cos"] <= HARD_NEG["p90"] for v in items.values())
    below = sum(v["cos"] < HARD_NEG["p90"] for v in items.values())
    lines += ["", f"- 克隆混合音落在硬负样本 p10–p90 区间：{pct(in_hard, len(items))}；低于硬负 p90：{pct(below, len(items))}。", ""]

    lines += ["## 判\"不在\"比例按相似度分箱", "", "| 余弦 | 条数 | KeSpeech 占比 | " + " | ".join(RUNS) + " |",
              "|---|---:|---:|" + "---:|" * len(RUNS)]
    for lo, hi in BINS:
        ids = [i for i in ts if lo <= items[i]["cos"] < hi]
        ks = sum(items[i]["corpus"] == "kespeech" for i in ids)
        lines.append(f"| {max(lo, 0):.1f}–{min(hi, 1):.1f} | {len(ids)} | {pct(ks, len(ids))} | "
                     + " | ".join(pct(sum(preds[n][i] for i in ids), len(ids)) for n in RUNS) + " |")
    lines.append("| 全部 | %d | %s | " % (len(ts), pct(sum(items[i]["corpus"] == "kespeech" for i in ts), len(ts)))
                 + " | ".join(pct(sum(preds[n].values()), len(ts)) for n in RUNS) + " |")

    # 句子级：11.17 有输出、后来的模型判不在 的新增条目，相似度和其他条目比
    lines += ["", "## 新增判\"不在\"（11.17 有输出 → 该模型空）的相似度", "",
              "| 模型 | 新增条数 | 新增条目余弦中位 | 仍有输出条目余弦中位 | 新增里 KeSpeech |", "|---|---:|---:|---:|---:|"]
    for n in RUNS:
        if n == "11.17":
            continue
        new = [i for i in ts if not preds["11.17"][i] and preds[n][i]]
        kept = [i for i in ts if not preds["11.17"][i] and not preds[n][i]]
        lines.append(f"| {n} | {len(new)} | {np.median([items[i]['cos'] for i in new]):.2f} | "
                     f"{np.median([items[i]['cos'] for i in kept]):.2f} | {pct(sum(items[i]['corpus'] == 'kespeech' for i in new), len(new))} |")

    # 声音级：每个声音的平均相似度与判不在比例（Spearman），语料内也算
    def spearman(a, b):
        ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])
    by_voice = collections.defaultdict(list)
    for i in ts:
        by_voice[items[i]["voice"]].append(i)
    lines += ["", "## 声音级（60 个声音）：平均相似度 vs 判\"不在\"比例，Spearman", "", "| 模型 | 全部 | KeSpeech 内 | AISHELL-3 内 |", "|---|---:|---:|---:|"]
    for n in RUNS:
        row = []
        for corpus in (None, "kespeech", "aishell3"):
            vs = [v for v, ids in by_voice.items() if corpus in (None, items[ids[0]]["corpus"])]
            if len(vs) < 5:
                row.append("-"); continue
            row.append(f"{spearman([np.mean([items[i]['cos'] for i in by_voice[v]]) for v in vs], [np.mean([preds[n][i] for i in by_voice[v]]) for v in vs]):+.2f}")
        lines.append(f"| {n} | " + " | ".join(row) + " |")
    corpora = collections.Counter(items[ids[0]]["corpus"] for ids in by_voice.values())
    lines += ["", f"声音来源：{dict(corpora)}", ""]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    with open(out / "items.jsonl", "w") as f:
        for i in ts:
            f.write(json.dumps({"id": i, **items[i], **{f"empty_{n}": preds[n][i] for n in RUNS}}, ensure_ascii=False) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
