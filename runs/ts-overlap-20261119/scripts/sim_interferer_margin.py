"""AF-435 第 1 项（跟错人）下一步：阶段 1 仿真流（tse_data train_final4，同 sim_enroll_similarity.py）里，注册音对目标本人
和对最像的那个干扰人的 ECAPA 余弦，以及两者之差 margin = 目标 − 最像的干扰人；对照 first-other 真实会议（11.17 run 的
记录里 speaker_sims / target_speaker，同一种差）。看仿真流里"目标不是最像的人"有多少：如果几乎没有，模型学到的就是
"跟最像的人"，真实会议里注册音不像本人时就会跟错。
每个说话人轨单独渲染（同 stems_lib.stems：RMS 归一、房间响应、增益；余弦与整体缩放无关，不乘混音系数、不加噪声），
算嵌入前去掉 ≥10 ms 的全 0 段（这个模型对补零很敏感）。CPU，只抽有干扰人的在场场景。
usage（oal-train python）：sim_interferer_margin.py OUT.json [N]"""
import json
import random
import sys

import numpy as np

RUNTIME = "/workspace/data/ts-overlap-20261119/task31-stage1/runtime"
sys.path.insert(0, RUNTIME + "/tse"); sys.path.insert(0, RUNTIME)
sys.path.insert(0, "/workspace/workspace/mingdong/repo/audio-data-contract/scripts/ts_real")
import tse_data, voice_check  # noqa: E402
from tse_data import build, mixer  # noqa: E402

FIRST_OTHER_1117 = "/workspace/data/ae-runs/whitebox-merge-v18a-es116inc/runs/run-20261204T091248Z-9a2df79a/samples.jsonl"
SR = mixer.SAMPLE_RATE
MIN_SECONDS = 1.0  # shorter speech gives an unreliable embedding (as sim_enroll_similarity.py)


def strip_zero_runs(w, run=160):
    z = np.concatenate([[0], (w == 0).astype(np.int8), [0]]); d = np.diff(z)
    keep = np.ones(len(w), bool)
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s >= run:
            keep[s:e] = False
    return w[keep]


def track_image(track, total):
    out = np.zeros(total, np.float32); rir = build.read_audio(track.rir) if track.rir else None
    for utt, start in track.items:
        w = mixer.normalize_rms(build.read_audio(utt.path))
        if rir is not None:
            w = mixer.apply_rir(w, rir)
        begin = int(start * SR); end = min(begin + len(w), total)
        if end > begin:
            out[begin:end] += w[: end - begin] * 10.0 ** (track.gain_db / 20.0)
    return out


def scenes(n, emb):
    recipe, pools, splits, _ = tse_data.setup("train_final4")
    rng = random.Random(20261207); out = []; unit = lambda v: v / np.linalg.norm(v)
    while len(out) < n:
        split = rng.choice(splits)
        try:
            plan = mixer.plan_scene(rng, split["params"], pools, None)
        except (mixer.PlanError, IndexError, ValueError):
            continue
        tracks = plan["tracks"]
        if plan["params"].get("mix_effect") or not any(t.role == "target" for t in tracks) or len(tracks) < 2:
            continue
        load = lambda utt: build.read_audio(utt.path)
        enroll = mixer.render_enrollment(plan, load, lambda p: tse_data.sf.read(p, dtype="float32")[0],
                                         lambda kind, path: build._cached_noise(path))[: 5 * SR]
        enroll = strip_zero_runs(enroll.astype(np.float32))
        total = int(plan["total"] * SR)
        images = [(t.role, t.speaker, strip_zero_runs(track_image(t, total))) for t in tracks]
        if len(enroll) < MIN_SECONDS * SR or any(len(w) < MIN_SECONDS * SR for _, _, w in images):
            continue
        e = unit(emb(enroll))
        sims = [(role, spk, float(e @ unit(emb(w)))) for role, spk, w in images]
        target = next(s for r, _, s in sims if r == "target"); others = [s for r, _, s in sims if r != "target"]
        out.append({"split": split["name"], "target": target, "max_other": max(others), "n_other": len(others),
                    "margin": target - max(others)})
        if len(out) % 50 == 0:
            print(len(out), file=sys.stderr, flush=True)
    return out


def real():
    out = []
    for line in open(FIRST_OTHER_1117):
        m = json.loads(line)["record"]["metadata"]; sims = m.get("speaker_sims") or {}
        if m.get("target_speaker") in sims and len(sims) > 1:
            t = sims[m["target_speaker"]]; o = max(v for k, v in sims.items() if k != m["target_speaker"])
            out.append({"target": t, "max_other": o, "margin": t - o})
    return out


def describe(name, rows):
    t = np.array([r["target"] for r in rows]); o = np.array([r["max_other"] for r in rows]); d = t - o
    q = lambda x: " / ".join(f"{v:.2f}" for v in np.percentile(x, [10, 50, 90]))
    return (f"| {name} | {len(rows)} | {q(t)} | {q(o)} | {q(d)} | {100 * (d < 0).mean():.1f}% | {100 * (d < 0.1).mean():.1f}% "
            f"| {100 * ((t < 0.4) & (d < 0.1)).mean():.1f}% |")


def main(path, n):
    emb = voice_check.Embedder("/workspace/workspace/mingdong/miniconda3/envs/k2/bin/python",
                               "/workspace/model/wespeaker-ecapa-tdnn512-LM/voxceleb_ECAPA512_LM.onnx", threads=8)
    sim = scenes(n, emb); emb.close(); rr = real()
    json.dump({"sim": sim, "real_first_other_1117": rr}, open(path, "w"))
    lines = ["| 来源 | 条数 | 对目标本人（p10 / 中位 / p90） | 对最像的干扰人 | 差（目标 − 干扰） | 差 < 0（干扰人更像） | 差 < 0.1 | 目标 < 0.4 且差 < 0.1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|", describe("阶段 1 仿真流（有干扰人的在场场景）", sim),
             describe("first-other 真实会议（11.17 记录）", rr)]
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500)
