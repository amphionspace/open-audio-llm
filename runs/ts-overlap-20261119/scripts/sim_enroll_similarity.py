"""AF-435 第 1 项（跟错人）：阶段 1 仿真流（tse_data train_final4，任务 31 运行时副本）里，注册音和混合音中目标本人
（target image）的 ECAPA 相似度分布，对照 first-other 真实会议的 target_sim。CPU，抽样 N 个在场场景。
两边都先去掉 ≥10 ms 的全 0 段（注册音补零到 5 s，目标音在目标不说话处为 0；这个模型对补零很敏感）。
usage（oal-train python）：sim_enroll_similarity.py OUT.json [N]"""
import json, random, sys
import numpy as np
RUNTIME = "/workspace/data/ts-overlap-20261119/task31-stage1/runtime"
sys.path.insert(0, RUNTIME + "/tse"); sys.path.insert(0, RUNTIME)
sys.path.insert(0, "/workspace/workspace/mingdong/repo/audio-data-contract/scripts/ts_real")
import tse_data, voice_check  # noqa: E402
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
recipe, pools, splits, n_spk = tse_data.setup("train_final4")
emb = voice_check.Embedder("/workspace/workspace/mingdong/miniconda3/envs/k2/bin/python",
                           "/workspace/model/wespeaker-ecapa-tdnn512-LM/voxceleb_ECAPA512_LM.onnx", threads=8)
rng = random.Random(20261206); out = []
unit = lambda v: v / np.linalg.norm(v)


def strip_zero_runs(w, run=160):
    z = np.concatenate([[0], (w == 0).astype(np.int8), [0]]); d = np.diff(z)
    keep = np.ones(len(w), bool)
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s >= run:
            keep[s:e] = False
    return w[keep]


while len(out) < N:
    name, enroll, mix, target = tse_data.scene(rng, pools, splits)
    if np.abs(target).max() < 1e-4:
        continue
    enroll, target = strip_zero_runs(enroll), strip_zero_runs(target)
    if len(enroll) < 16000 or len(target) < 16000:
        continue
    e, t = unit(emb(enroll)), unit(emb(target))
    out.append({"split": name, "cos": float(e @ t), "mix_s": len(mix) / 16000})
    if len(out) % 50 == 0:
        print(len(out), file=sys.stderr, flush=True)
emb.close()
json.dump(out, open(sys.argv[1], "w"))
xs = np.array([o["cos"] for o in out])
print("n", len(xs), "p10/50/90", *np.round(np.percentile(xs, [10, 50, 90]), 3), "share<0.4", round(float((xs < 0.4).mean()), 3), "share<0.6", round(float((xs < 0.6).mean()), 3))
