"""白盒：ctx-v1 合成 TS 子集 60 条注册音（真实录音）的简单声学统计，对比 r7 判不在比例（CPU，只读音频）。
用法：python3 whitebox_ts_enroll_audio.py
"""
import json, collections, math
import numpy as np, soundfile as sf

A = "/workspace/data/ae-runs/"
R7 = A + "ts-overlap-t32-noctxr7-s19332/runs/run-20261205T045713Z-3b5ee4b2"
E = A + "whitebox-merge-v18a-es116inc/runs/run-20261204T092026Z-ca8e8dcc"
SRC = "/workspace/data/datasets/context_correction_zh/source/v1-20261018/"
ENROLL_S = 5.0  # 评测请求把注册音截/补零到 5 秒

def jl(p): return [json.loads(l) for l in open(p)]
s = {x["id"]: x for x in jl(R7 + "/samples.jsonl")}
p7 = {x["id"]: x for x in jl(R7 + "/predictions.jsonl")}
p0 = {x["id"]: x for x in jl(E + "/predictions.jsonl")}
v = collections.defaultdict(lambda: dict(n=0, e7=0, e0=0, corpus=None, mixes=[]))
for i, x in s.items():
    if x["task"] != "ts_asr": continue
    m = x["record"]["metadata"]; d = v[m["voice_id"]]; d["n"] += 1
    d["e7"] += not p7[i]["prediction"].strip(); d["e0"] += not p0[i]["prediction"].strip()
    d["corpus"] = s[i.replace("synthetic_ts", "synthetic")]["record"]["metadata"].get("voice_corpus")
    d["mixes"].append(x["record"]["audio_slots"][1]["ref"]["cut_id"])

def feats(w, sr):
    w = w.astype(np.float64)
    fr = w[: len(w) // 320 * 320].reshape(-1, 320); e = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    act = e > e.max() - 30
    lead = (np.argmax(act) * 320 / sr) if act.any() else len(w) / sr
    sp = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2; f = np.fft.rfftfreq(len(w), 1 / sr)
    hi = sp[f >= 4000].sum() / sp.sum()
    noise = np.percentile(e, 10); sig = np.percentile(e, 90)
    return dict(dbfs=10 * math.log10((w ** 2).mean() + 1e-12), act=act.mean(), lead=lead, hi4k=hi, snr=sig - noise)

rows = []
for vid, d in v.items():
    w, sr = sf.read(f"{SRC}enrollment/{vid}.wav"); full = len(w) / sr
    c = w[: int(ENROLL_S * sr)]
    f = feats(c, sr)
    mf = [feats(sf.read(f"{SRC}audio/{cid.split(':')[-1] if ':' in cid else cid}.wav")[0], 16000) for cid in d["mixes"][:6]]
    rows.append(dict(voice=vid, corpus=d["corpus"], n=d["n"], r7=d["e7"] / d["n"], r11=d["e0"] / d["n"], enroll_full=full,
                     **{"en_" + k: x for k, x in f.items()}, mix_dbfs=np.mean([x["dbfs"] for x in mf]), mix_hi4k=np.mean([x["hi4k"] for x in mf])))
def corr(a, b):
    a = np.array(a); b = np.array(b); return float(np.corrcoef(a, b)[0, 1])
print("| 语料 | 声音数 | r7 空>=50% 的声音数 | 注册音(前5s) dBFS 均值 | 有声比例 | 前导静音s | 4kHz以上能量占比 | 粗 SNR(dB) | TTS 句 4kHz+占比 |\n|---|---|---|---|---|---|---|---|---|")
for corp in ["kespeech", "aishell3"]:
    for grp, sel in [("全部", lambda r: True), ("r7>=50%空", lambda r: r["r7"] >= .5), ("r7<50%空", lambda r: r["r7"] < .5)]:
        rr = [r for r in rows if r["corpus"] == corp and sel(r)]
        if not rr: continue
        mean = lambda k: np.mean([r[k] for r in rr])
        print(f"| {corp} {grp} | {len(rr)} | {sum(r['r7']>=.5 for r in rr)} | {mean('en_dbfs'):.1f} | {mean('en_act'):.2f} | {mean('en_lead'):.2f} | {mean('en_hi4k'):.3f} | {mean('en_snr'):.1f} | {mean('mix_hi4k'):.3f} |")
print()
ke = [r for r in rows if r["corpus"] == "kespeech"]
for k in ["en_dbfs", "en_act", "en_lead", "en_hi4k", "en_snr", "enroll_full", "mix_dbfs", "mix_hi4k"]:
    print(f"kespeech 30 个声音内：r7 空比例 与 {k} 的相关系数 = {corr([r['r7'] for r in ke],[r[k] for r in ke]):+.2f}；11.17 空比例与之 = {corr([r['r11'] for r in ke],[r[k] for r in ke]):+.2f}")
print("\nkespeech 30 个声音 r7 空比例分布（升序）：", " ".join(f"{100*r['r7']:.0f}" for r in sorted(ke, key=lambda r: r["r7"])))
print("kespeech 声音 11.17 空比例分布（升序）：", " ".join(f"{100*r['r11']:.0f}" for r in sorted(ke, key=lambda r: r["r11"])))
