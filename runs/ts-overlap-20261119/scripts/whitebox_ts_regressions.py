"""白盒：ctx-v1 合成 TS 子集 / first-other 的 r7 回退来源（只读已有评测输出，CPU）。
用法：/workspace/data/ts-overlap-20261119/ar-baseline/ae-ca7d87f-venv/bin/python whitebox_ts_regressions.py > out.txt
"""
import json, re, collections, math
from rapidfuzz.distance import LCSseq, Levenshtein

A = "/workspace/data/ae-runs/"
CTX = {
 "11.17": "whitebox-merge-v18a-es116inc/runs/run-20261204T092026Z-ca8e8dcc",
 "r1": "ts-overlap-t32-noctx-s10290/runs/run-20261130T042608Z-3f2f30a2",
 "r5": "ts-overlap-t32-noctxr5-s18545/runs/run-20261202T083740Z-45b21f72",
 "r6": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T042847Z-59d2eb51",
 "r7": "ts-overlap-t32-noctxr7-s19332/runs/run-20261205T045713Z-3b5ee4b2",
 "s2r6(带ctx线)": "ts-overlap-t32-s2r6-s18947/runs/run-20261203T050223Z-3ea86f34",
}
FO = {
 "11.17": "whitebox-merge-v18a-es116inc/runs/run-20261204T091248Z-9a2df79a",
 "r1": "ts-overlap-t32-noctx-s10290/runs/run-20261130T041844Z-21fdb8bb",
 "r5": "ts-overlap-t32-noctxr5-s18545/runs/run-20261202T083011Z-a6d3c2c3",
 "r6": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T042122Z-4b8dbc4d",
 "r7": "ts-overlap-t32-noctxr7-s19332/runs/run-20261205T044947Z-41e4ea30",
}
PUNCT = re.compile(r"[\s\W_]+", re.U)
norm = lambda t: PUNCT.sub("", t or "").lower()

def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]

def load(rel):
    s = {x["id"]: x for x in jl(A + rel + "/samples.jsonl")}
    p = {x["id"]: x for x in jl(A + rel + "/predictions.jsonl")}
    return s, p

def empty(p):
    return not norm(p["prediction"])

def pct(a, b):
    return f"{100*a/b:.1f}% ({a}/{b})" if b else "-"

def table(title, rows, header):
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")

def eta2(flip, bins):
    """flip 对分箱的解释方差比例（0-1）。"""
    n = len(flip); m = sum(flip) / n
    tot = sum((f - m) ** 2 for f in flip)
    g = collections.defaultdict(list)
    for f, b in zip(flip, bins): g[b].append(f)
    between = sum(len(v) * (sum(v) / len(v) - m) ** 2 for v in g.values())
    return between / tot if tot else 0

# ================= Q1: ctx-v1 合成 TS =================
print("# Q1 ctx-v1 合成 TS 子集（task=ts_asr，1532 条）")
data = {k: load(v) for k, v in CTX.items()}
s0, _ = data["11.17"]
ts = [i for i in s0 if s0[i]["task"] == "ts_asr"]
asr_s = s0
rows = []
for k, (s, p) in data.items():
    e = sum(empty(p[i]) for i in ts)
    ea = sum(empty(p[i.replace("synthetic_ts", "synthetic")]) for i in ts if i.replace("synthetic_ts", "synthetic") in p)
    rows.append([k, pct(e, len(ts)), pct(ea, len(ts))])
table("各模型判\"目标不在\"（空正文）比例；对照：同句普通 ASR 请求为空的比例", rows, ["模型", "TS 空正文", "同句普通 ASR 空"])

E, R7, R6 = data["11.17"][1], data["r7"][1], data["r6"][1]
def feats(i):
    r = s0[i]["record"]; sl = r["audio_slots"]; lab = r["labels"]["context_correction"]
    en = sl[0]["ref"]["duration"]; mx = sl[1]["ref"]["duration"]
    aid = i.replace("synthetic_ts", "synthetic")
    am = asr_s[aid]["record"]["metadata"] if aid in asr_s else {}
    return dict(
        enroll_s=en, mix_s=mx, chars=len(norm(s0[i]["reference"])),
        kind=lab["kind"], category=lab["category"], subtype=lab.get("subtype"), distance=lab.get("distance"),
        position=lab.get("position"), voice=r["metadata"].get("voice_id"), gender=am.get("gender"),
        corpus=am.get("voice_corpus"), pinyin_err=r["metadata"].get("qc_pinyin_error"),
        entity=lab.get("entity_type"))
F = {i: feats(i) for i in ts}
def binner(name, f):
    def g(i):
        v = F[i][name]
        for lo, hi, lab in f:
            if lo <= v < hi: return lab
        return "?"
    return g
BINS = {
 "注册音时长(秒;请求截/补零到5s)": binner("enroll_s", [(0, 4.5, "<4.5"), (4.5, 5, "4.5-5"), (5, 6, "5-6"), (6, 8, "6-8"), (8, 99, ">=8")]),
 "混合音(句子)时长(秒)": binner("mix_s", [(0, 4, "<4"), (4, 6, "4-6"), (6, 8, "6-8"), (8, 11, "8-11"), (11, 99, ">=11")]),
 "参考字数": binner("chars", [(0, 15, "<15"), (15, 25, "15-25"), (25, 35, "25-35"), (35, 50, "35-50"), (50, 999, ">=50")]),
 "kind": lambda i: F[i]["kind"], "category": lambda i: F[i]["category"], "subtype": lambda i: F[i]["subtype"],
 "distance": lambda i: F[i]["distance"], "position": lambda i: F[i]["position"], "gender": lambda i: F[i]["gender"],
 "voice_corpus": lambda i: F[i]["corpus"],
 "qc_pinyin_error": binner("pinyin_err", [(-1, 0.001, "0"), (0.001, 0.1, "0-0.1"), (0.1, 0.2, "0.1-0.2"), (0.2, 9, ">=0.2")]),
 "voice(60个)": lambda i: F[i]["voice"],
}
kept = [i for i in ts if not empty(E[i])]
flipped = [i for i in kept if empty(R7[i])]
flipped6 = [i for i in kept if empty(R6[i])]
back = [i for i in ts if empty(E[i]) and not empty(R7[i])]
table("11.17 与 r7 的空正文交叉", [
    ["11.17 识别 → r7 识别", len(kept) - len(flipped)], ["11.17 识别 → r7 判不在（新增）", len(flipped)],
    ["11.17 判不在 → r7 识别", len(back)], ["两者都判不在", sum(1 for i in ts if empty(E[i]) and empty(R7[i]))],
    ["r6 新增判不在（11.17 识别）", len(flipped6)], ["r6∩r7 新增", len(set(flipped) & set(flipped6))]], ["格", "条数"])
eta = []
for name, g in BINS.items():
    bins = [g(i) for i in kept]; flip = [1 if empty(R7[i]) else 0 for i in kept]
    flip6 = [1 if empty(R6[i]) else 0 for i in kept]
    eta.append((eta2(flip, bins), eta2(flip6, bins), name, len(set(bins))))
    if name.startswith("voice"): continue
    cnt = collections.Counter(bins); order = sorted(cnt, key=lambda b: str(b))
    rows = []
    for b in order:
        idx = [i for i, bb in zip(kept, bins) if bb == b]
        n = len(idx); f7 = sum(empty(R7[i]) for i in idx); f6 = sum(empty(R6[i]) for i in idx)
        e_all = [i for i in ts if g(i) == b]
        rows.append([b, n, pct(f6, n), pct(f7, n), pct(sum(empty(E[i]) for i in e_all), len(e_all))])
    table(f"分箱：{name}（分母=11.17 识别的 {len(kept)} 条；列=r6/r7 新判不在比例；末列=11.17 本身空比例，分母=该箱全部）", rows, ["箱", "n", "r6 新增不在", "r7 新增不在", "11.17 空"])
table("各因素对\"r7/r6 新判不在\"的解释方差 eta²（越大越能区分；voice 箱数多，会虚高）", [[f"{a:.3f}", f"{b:.3f}", n, k] for a, b, n, k in sorted(eta, reverse=True)], ["eta² r7", "eta² r6", "因素", "箱数"])
# voice concentration
vg = collections.defaultdict(lambda: [0, 0, 0, 0])
for i in ts:
    v = F[i]["voice"]; vg[v][0] += 1; vg[v][1] += empty(E[i]); vg[v][2] += empty(R6[i]); vg[v][3] += empty(R7[i])
vs = sorted(vg.items(), key=lambda kv: -kv[1][3] / kv[1][0])
table("声音（=注册音）级：r7 空比例最高 10 个 / 最低 5 个（每个声音只有 1 条注册音，按 voice 汇总）",
      [[v, c[0], pct(c[1], c[0]), pct(c[2], c[0]), pct(c[3], c[0]), F[[i for i in ts if F[i]['voice']==v][0]]["enroll_s"]] for v, c in vs[:10] + vs[-5:]],
      ["voice", "n", "11.17 空", "r6 空", "r7 空", "注册音秒"])
import statistics
x = [c[1] / c[0] for _, c in vg.items()]; y = [c[3] / c[0] for _, c in vg.items()]; z = [c[2] / c[0] for _, c in vg.items()]
def corr(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
print(f"\n声音级空比例相关：11.17 vs r7 = {corr(x,y):.2f}；r6 vs r7 = {corr(z,y):.2f}；n=60 个声音")
hi = [v for v, c in vg.items() if c[3] / c[0] >= 0.5]
print(f"r7 空比例>=50% 的声音：{len(hi)} 个，占 r7 空总数 {sum(vg[v][3] for v in hi)}/{sum(c[3] for c in vg.values())}；它们 11.17 空 {sum(vg[v][1] for v in hi)}/{sum(vg[v][0] for v in hi)}")
# 注册音时长 vs 声音
ev = collections.defaultdict(set)
for i in ts: ev[round(F[i]["enroll_s"], 2)].add(F[i]["voice"])
print("注册音时长与 voice 一一对应：", all(len(set(F[i]['voice'] for i in ts if round(F[i]['enroll_s'],2)==d))>=1 for d in ev), f"（{len(ev)} 种时长，60 个 voice）")
# 同一句在 TS 与 普通 ASR 两种请求下，r7 TS空而 普通有输出
print(f"r7 判不在的 {sum(empty(R7[i]) for i in ts)} 条里，同句普通 ASR 请求 r7 输出非空：{sum(1 for i in ts if empty(R7[i]) and not empty(R7[i.replace('synthetic_ts','synthetic')]))} 条")
# 以 r7 TS 输出非空的 CER 对比（识别后质量）
def cer(p, ref):
    r = norm(ref); return Levenshtein.distance(norm(p["prediction"]), r), len(r)
for k in ["11.17", "r7"]:
    pp = data[k][1]; ne = sum(cer(pp[i], s0[i]["reference"])[0] for i in ts if not empty(pp[i])); dn = sum(cer(pp[i], s0[i]["reference"])[1] for i in ts if not empty(pp[i]))
    print(f"{k} 仅非空条的 CER = {100*ne/dn:.2f}%（{ne}/{dn}）；全部条（空=全漏）CER = {100*(ne+sum(cer(pp[i], s0[i]['reference'])[1] for i in ts if empty(pp[i])))/sum(cer(pp[i], s0[i]['reference'])[1] for i in ts):.2f}%")
# 新增判不在 vs 仍识别：11.17 自身输出对参考的 CER（难度代理）
def c1(i): a, b = cer(E[i], s0[i]["reference"]); return a / max(b, 1)
print(f"难度代理：11.17 对这些句子的逐句 CER 均值：r7 新增不在 {sum(c1(i) for i in flipped)/len(flipped):.3f}（n={len(flipped)}）vs 仍识别 {sum(c1(i) for i in kept if i not in set(flipped))/(len(kept)-len(flipped)):.3f}")

# ================= Q3/Q4: first-other =================
print("\n\n# Q3 first-other")
fo = {k: load(v) for k, v in FO.items()}
fs = fo["11.17"][0]
def lab(i): return fs[i]["record"]["labels"]
def grp(i):
    sc = lab(i)["scenario"]; return sc.split("-")[0] if not sc.startswith("crowded-lowsim") else "crowded-lowsim"
def corpus(i): return lab(i)["corpus"] if "corpus" in lab(i) else lab(i).get("family")
ids = list(fs)
def ref_target(i): return norm(fs[i]["reference"])
def others_by_spk(i):
    r = fs[i]["record"]; tgt = r["metadata"].get("target_speaker"); d = collections.defaultdict(str)
    for u in r["metadata"].get("window_utts", []):
        if u["speaker"] != tgt: d[u["speaker"]] += norm(u["text"])
    return d
OTH = {i: others_by_spk(i) for i in ids}
def cls(i, p):
    """neg: wrong_spk / halluc；pos: miss / ok / wrong_spk。"""
    pr = norm(p[i]["prediction"])
    if not pr: return "empty"
    lt = LCSseq.similarity(pr, ref_target(i)) / len(pr) if lab(i)["kind"] == "pos" else 0
    lo = max([LCSseq.similarity(pr, t) / len(pr) for t in OTH[i].values()] or [0])
    allo = LCSseq.similarity(pr, "".join(OTH[i].values())) / len(pr) if OTH[i] else 0
    if lab(i)["kind"] == "neg": return "wrong_spk" if lo >= 0.5 or allo >= 0.6 else ("partial" if allo >= 0.3 else "halluc")
    return "wrong_spk" if (lo > lt + 0.15 and lt < 0.5) else "ok"
G = ["crowded", "crowded-lowsim", "control"]
rows = []
for g in G:
    for kind in ["pos", "neg"]:
        sel = [i for i in ids if grp(i) == g and lab(i)["kind"] == kind]
        if not sel: continue
        row = [g, kind, len(sel)]
        for k, (s, p) in fo.items():
            em = sum(empty(p[i]) for i in sel)
            if kind == "pos":
                ne = sum(Levenshtein.distance(norm(p[i]["prediction"]), ref_target(i)) for i in sel); dn = sum(len(ref_target(i)) for i in sel)
                row.append(f"CER {100*ne/dn:.2f} / 漏识 {100*em/len(sel):.2f}")
            else: row.append(f"误报 {100*(len(sel)-em)/len(sel):.2f}")
        rows.append(row)
table("各子集 CER / 漏识（目标在场 pos）与误报（目标缺席 neg），本脚本自算口径（去标点小写字符编辑距离，与官方 scoring v6 可能差细节）", rows, ["子集", "kind", "n"] + list(fo))
tot = []
for k, (s, p) in fo.items():
    neg = [i for i in ids if lab(i)["kind"] == "neg"]; pos = [i for i in ids if lab(i)["kind"] == "pos"]
    tot.append([k, f"{100*sum(not empty(p[i]) for i in neg)/len(neg):.2f}%", f"{100*sum(empty(p[i]) for i in pos)/len(pos):.2f}%",
                f"{100*sum(Levenshtein.distance(norm(p[i]['prediction']), ref_target(i)) for i in pos)/sum(len(ref_target(i)) for i in pos):.2f}%"])
table(f"合并（neg {sum(lab(i)['kind']=='neg' for i in ids)} 条 / pos {sum(lab(i)['kind']=='pos' for i in ids)} 条）", tot, ["模型", "neg 误报", "pos 漏识", "pos CER"])
# 误报类型
for g in G:
    rows = []
    for k, (s, p) in fo.items():
        sel = [i for i in ids if grp(i) == g and lab(i)["kind"] == "neg"]
        if not sel: continue
        c = collections.Counter(cls(i, p) for i in sel)
        rows.append([k, len(sel), c["empty"], c["wrong_spk"], c["partial"], c["halluc"]])
    if rows: table(f"neg（目标缺席）输出分类 — {g}：wrong_spk=输出与某非目标说话人文本重合>=50%(或与整窗>=60%)，partial=整窗重合30-60%，halluc=<30%", rows, ["模型", "n", "空(正确)", "wrong_spk", "partial", "halluc"])
# 新增误报
neg = [i for i in ids if lab(i)["kind"] == "neg"]
for k in ["r6", "r7"]:
    p = fo[k][1]; E_ = fo["11.17"][1]
    new = [i for i in neg if empty(E_[i]) and not empty(p[i])]; gone = [i for i in neg if not empty(E_[i]) and empty(p[i])]
    c = collections.Counter(cls(i, p) for i in new)
    print(f"\n{k} 相对 11.17：neg 新增误报 {len(new)} 条（消除 {len(gone)} 条），类型 {dict(c)}；其中 crowded {sum(grp(i)=='crowded' for i in new)}、control {sum(grp(i)=='control' for i in new)}")
    c11 = collections.Counter(cls(i, E_) for i in neg if not empty(E_[i])); print(f"  11.17 自身误报类型 {dict(c11)}")
# 误报与 impostor_sim / opener 等
def b2(v, cuts):
    for c in cuts:
        if v < c: return f"<{c}"
    return f">={cuts[-1]}"
for key, cuts in [("impostor_sim", [0.2, 0.3, 0.4, 0.5]), ("target_overlap_ratio", [0.05, 0.3, 0.6]), ("enroll_seconds", [5, 8, 12]), ("duration_s", [20, 30, 40]), ("n_interferers", [2, 3, 4])]:
    rows = []
    sel = [i for i in neg if lab(i).get(key) is not None] if key not in ("target_overlap_ratio",) else []
    if key == "target_overlap_ratio":
        sel = []
    bins = collections.defaultdict(list)
    for i in sel: bins[b2(lab(i)[key], cuts)].append(i)
    for b in sorted(bins, key=lambda x: (len(x), x)):
        ix = bins[b]; rows.append([b, len(ix)] + [pct(sum(not empty(fo[k][1][i]) for i in ix), len(ix)) for k in ["11.17", "r6", "r7"]])
    if rows: table(f"neg 误报按 {key} 分箱", rows, ["箱", "n", "11.17", "r6", "r7"])
print("\nneg 标签字段示例：", sorted(lab(neg[0]).keys()))
# pos: 按 target_sim 分箱的 漏识 / 错人
pos = [i for i in ids if lab(i)["kind"] == "pos"]
for key, cuts in [("target_sim", [0.3, 0.4, 0.5, 0.6]), ("target_overlap_ratio", [0.05, 0.3, 0.5]), ("target_seconds", [5, 10, 20])]:
    bins = collections.defaultdict(list)
    for i in pos:
        if lab(i).get(key) is not None: bins[b2(lab(i)[key], cuts)].append(i)
    rows = []
    for b in sorted(bins, key=lambda x: (len(x), x)):
        ix = bins[b]; r = [b, len(ix)]
        for k in ["11.17", "r6", "r7"]:
            p = fo[k][1]; c = collections.Counter(cls(i, p) for i in ix)
            r.append(f"漏{100*c['empty']/len(ix):.1f} 错人{100*c['wrong_spk']/len(ix):.1f}")
        rows.append(r)
    table(f"pos 按 {key} 分箱：漏识% / 错人%（输出与非目标说话人更像）", rows, ["箱", "n", "11.17", "r6", "r7"])
rows = []
for k, (s, p) in fo.items():
    c = collections.Counter(cls(i, p) for i in pos); rows.append([k, len(pos), c["empty"], c["wrong_spk"], c["ok"]])
table("pos 全部：漏识 / 错人 / 正常 条数", rows, ["模型", "n", "漏识", "错人", "正常"])
# first_speaker
for fsp in ["other", "target"]:
    sel = [i for i in ids if lab(i).get("first_speaker") == fsp]
    if not sel: continue
    rows = []
    for k, (s, p) in fo.items():
        n_ = [i for i in sel if lab(i)["kind"] == "neg"]; p_ = [i for i in sel if lab(i)["kind"] == "pos"]
        rows.append([k, f"neg误报 {pct(sum(not empty(p[i]) for i in n_), len(n_))}", f"pos漏识 {pct(sum(empty(p[i]) for i in p_), len(p_))}", f"pos错人 {pct(sum(cls(i,p)=='wrong_spk' for i in p_), len(p_))}"])
    table(f"first_speaker={fsp}", rows, ["模型", "neg", "pos漏识", "pos错人"])

# ================= Q4: 判别力 =================
print("\n\n# Q4 阈值 vs 判别力")
rows = []
for k, (s, p) in fo.items():
    for g in G:
        n_ = [i for i in ids if grp(i) == g and lab(i)["kind"] == "neg"]; p_ = [i for i in ids if grp(i) == g and lab(i)["kind"] == "pos"]
        if not n_: continue
        tpr = sum(not empty(p[i]) for i in p_) / len(p_); fpr = sum(not empty(p[i]) for i in n_) / len(n_)
        tpr_c = sum(cls(i, p) == "ok" for i in p_) / len(p_)   # 要求输出像目标而非别人
        rows.append([k, g, f"{100*tpr:.2f}", f"{100*fpr:.2f}", f"{100*(tpr-fpr):.2f}", f"{100*tpr_c:.2f}", f"{100*(tpr_c-fpr):.2f}"])
table("first-other 判别：在场时有输出率(TPR)、缺席时有输出率(FPR)、J=TPR-FPR；TPRc=在场且输出像目标；Jc=TPRc-FPR", rows, ["模型", "子集", "TPR", "FPR", "J", "TPRc", "Jc"])

# ================= Q3b: pos CER 回退的构成 =================
print("\n\n# Q3b first-other pos（目标在场）错误构成（字符级 ins/del/sub）")
def ops(p, ref):
    c = collections.Counter(o.tag for o in Levenshtein.editops(norm(p["prediction"]), ref)); return c
rows = []
for k, (s, p) in fo.items():
    c = collections.Counter()
    for i in pos: c.update(ops(p[i], ref_target(i)))
    dn = sum(len(ref_target(i)) for i in pos)
    rows.append([k, f"{100*c['insert']/dn:.2f}", f"{100*c['delete']/dn:.2f}", f"{100*c['replace']/dn:.2f}", f"{100*(c['insert']+c['delete']+c['replace'])/dn:.2f}"])
table(f"pos 全部（参考 {sum(len(ref_target(i)) for i in pos)} 字）：插入/删除/替换占参考字数%", rows, ["模型", "插入", "删除", "替换", "合计"])
Ep, P7 = fo["11.17"][1], fo["r7"][1]
d = sorted(((Levenshtein.distance(norm(P7[i]["prediction"]), ref_target(i)) - Levenshtein.distance(norm(Ep[i]["prediction"]), ref_target(i)), i) for i in pos), reverse=True)
tot = sum(x for x, _ in d); up = [x for x, _ in d if x > 0]; dn_ = [x for x, _ in d if x < 0]
print(f"\n逐句错误数 r7-11.17：净 {tot}；变差的句子 {len(up)} 条共 +{sum(up)}，变好的 {len(dn_)} 条共 {sum(dn_)}；变差最多的前 100 条贡献 +{sum(x for x,_ in d[:100])}（占变差总量 {100*sum(x for x,_ in d[:100])/sum(up):.0f}%）")
big = [i for x, i in d if x >= 20]
cc = collections.Counter(); 
for i in big:
    cc[(cls(i, P7), cls(i, Ep))] += 1
print(f"变差>=20 字的句子 {len(big)} 条：(r7 类别, 11.17 类别) 计数 {dict(cc)}")
# 与 r1.. 的稳定性：r7 的变差是否 r1 已有
P1 = fo["r1"][1]
cer1 = sum(Levenshtein.distance(norm(P1[i]["prediction"]), ref_target(i)) for i in pos) - sum(Levenshtein.distance(norm(Ep[i]["prediction"]), ref_target(i)) for i in pos)
cer7 = sum(Levenshtein.distance(norm(P7[i]["prediction"]), ref_target(i)) for i in pos) - sum(Levenshtein.distance(norm(Ep[i]["prediction"]), ref_target(i)) for i in pos)
print(f"pos 总错误数相对 11.17 的增量：r1 +{cer1}，r7 +{cer7}（r1 已占 {100*cer1/cer7:.0f}%）")
# 部分串扰：pos 输出里非目标成分（输出字符中，不在目标参考的 LCS 里、却被非目标文本覆盖的部分）近似
ins_share = []
for i in pos:
    pr = norm(Ep[i]["prediction"]); pr7 = norm(P7[i]["prediction"])
    ins_share.append((len(pr) / max(len(ref_target(i)), 1), len(pr7) / max(len(ref_target(i)), 1)))
print(f"pos 输出长度 / 参考长度（均值）：11.17 {sum(a for a,_ in ins_share)/len(ins_share):.3f}，r7 {sum(b for _,b in ins_share)/len(ins_share):.3f}；输出长度>1.3 倍参考的句子：11.17 {sum(a>1.3 for a,_ in ins_share)}，r7 {sum(b>1.3 for _,b in ins_share)}")

# ================= 补：全部终版 / 中途点 在两组上的位置 =================
print("\n\n# 补：各阶段 2 终版与 t34-pt 中途点（ctx-v1 TS 空比例 / first-other neg 误报、pos 漏识、pos 字错）")
ARMS = {  # 名称: (ctx-v1 run, first-other run)
 "11.17(11-17 原评测)": ("whitebox-merge-v18a-es116inc/runs/run-20261117T044257Z-8a7c2040", "whitebox-merge-v18a-es116inc/runs/run-20261117T033758Z-644cd966"),
 "11.17(12-04 重测)": (CTX["11.17"], FO["11.17"]),
 "r1 noctx": (CTX["r1"], FO["r1"]),
 "noctx-allspk": ("ts-overlap-t32-noctxallspk-s11319/runs/run-20261130T213021Z-a1b96e6f", "ts-overlap-t32-noctxallspk-s11319/runs/run-20261130T212251Z-7a6e3bb6"),
 "noctx-lid": ("ts-overlap-t32-noctxlid-s10290/runs/run-20261130T123500Z-8989347a", "ts-overlap-t32-noctxlid-s10290/runs/run-20261130T122730Z-4b1cefd8"),
 "noctx-asrce": ("ts-overlap-t32-noctxasrce-s14149/runs/run-20261201T140639Z-e62eedd0", "ts-overlap-t32-noctxasrce-s14149/runs/run-20261201T135909Z-52339891"),
 "noctx r5": (CTX["r5"], FO["r5"]), "noctx r6": (CTX["r6"], FO["r6"]), "noctx r7": (CTX["r7"], FO["r7"]),
 "s2(带ctx) r1": ("ts-overlap-t32-s2-s10290/runs/run-20261130T023010Z-5f05b440", "ts-overlap-t32-s2-s10290/runs/run-20261130T022239Z-ef2cdc23"),
 "s2 r6": (CTX["s2r6(带ctx线)"], "ts-overlap-t32-s2r6-s18947/runs/run-20261203T045453Z-e13e684c"),
 "t34-pt ck4848": ("ts-overlap-t34-pt-ck4848/runs/run-20261204T014822Z-127d2707", None),
 "t34-pt ck9696": ("ts-overlap-t34-pt-ck9696/runs/run-20261204T014822Z-bbb55acf", None),
 "t34-pt final": ("ts-overlap-t34-pt-s19393/runs/run-20261203T215949Z-641a630c", "ts-overlap-t34-pt-s19393/runs/run-20261203T215222Z-ad04262b"),
}
rows = []
for name, (c, f) in ARMS.items():
    cs, cp = load(c); tsi = [i for i in cs if cs[i]["task"] == "ts_asr"]
    r = [name, f"{100*sum(empty(cp[i]) for i in tsi)/len(tsi):.1f}"]
    if f:
        fs_, fp = load(f); n_ = [i for i in fs_ if fs_[i]["record"]["labels"]["kind"] == "neg"]; p_ = [i for i in fs_ if fs_[i]["record"]["labels"]["kind"] == "pos"]
        r += [f"{100*sum(not empty(fp[i]) for i in n_)/len(n_):.2f}", f"{100*sum(empty(fp[i]) for i in p_)/len(p_):.2f}",
              f"{100*sum(Levenshtein.distance(norm(fp[i]['prediction']), norm(fs_[i]['reference'])) for i in p_)/sum(len(norm(fs_[i]['reference'])) for i in p_):.2f}"]
    else: r += ["-", "-", "-"]
    rows.append(r)
table("（自算口径；ctx-v1 分母 1532，first-other neg 4026 / pos 5004）", rows, ["模型", "ctx-v1 TS 判不在%", "FO neg 误报%", "FO pos 漏识%", "FO pos CER%"])

# ================= 补：声音级是否单调（阈值型） =================
print("\n\n# 补：ctx-v1 声音级排序是否保持（阈值型特征）")
def spearman(a, b):
    ra = {k: r for r, k in enumerate(sorted(range(len(a)), key=lambda i: a[i]))}; rb = {k: r for r, k in enumerate(sorted(range(len(b)), key=lambda i: b[i]))}
    return corr([ra[i] for i in range(len(a))], [rb[i] for i in range(len(b))])
vk = sorted(vg)
a = [vg[v][1] / vg[v][0] for v in vk]; b = [vg[v][2] / vg[v][0] for v in vk]; c = [vg[v][3] / vg[v][0] for v in vk]
print(f"60 个声音：Spearman(11.17,r7)={spearman(a,c):.2f}，Spearman(11.17,r6)={spearman(a,b):.2f}；r7 空比例 < 11.17 的声音数 {sum(y < x - 0.05 for x, y in zip(a, c))}，> 11.17+0.05 的声音数 {sum(y > x + 0.05 for x, y in zip(a, c))}")
mid = [i for i, x in enumerate(a) if 0.05 < x < 0.95]
print(f"11.17 空比例在 5%-95%（句子级摇摆）的声音 {len(mid)} 个，其 r7 空比例均值 {100*sum(c[i] for i in mid)/len(mid):.0f}%（11.17 均值 {100*sum(a[i] for i in mid)/len(mid):.0f}%）")
print(f"11.17 空比例=0 的声音 {sum(x == 0 for x in a)} 个，r7 里其中变成 >=50% 空的 {sum(1 for x, y in zip(a, c) if x == 0 and y >= .5)} 个、>0 的 {sum(1 for x, y in zip(a, c) if x == 0 and y > 0)} 个")
# 语料拆分
for corp in ["kespeech", "aishell3"]:
    ix = [i for i in ts if F[i]["corpus"] == corp]
    print(f"{corp}：n={len(ix)} 条；11.17 空 {pct(sum(empty(E[i]) for i in ix), len(ix))}；r6 空 {pct(sum(empty(R6[i]) for i in ix), len(ix))}；r7 空 {pct(sum(empty(R7[i]) for i in ix), len(ix))}")
kx = [i for i in ts if F[i]["corpus"] == "kespeech" and not empty(E[i])]
print(f"kespeech 且 11.17 识别 {len(kx)} 条里，r7 新增判不在 {pct(sum(empty(R7[i]) for i in kx), len(kx))}")
ax = [i for i in ts if F[i]["corpus"] == "aishell3" and not empty(E[i])]
print(f"aishell3 且 11.17 识别 {len(ax)} 条里，r7 新增判不在 {pct(sum(empty(R7[i]) for i in ax), len(ax))}")
print(f"kespeech 在 r7 新增 {len(flipped)} 条中占 {sum(F[i]['corpus']=='kespeech' for i in flipped)} 条")
# 如果 ctx-v1 去掉 kespeech 部分，漏识/CER 回退多少（仅 TS 子集，用自算口径）
def ce(pp, ix):
    n = sum(Levenshtein.distance(norm(pp[i]["prediction"]), norm(s0[i]["reference"])) for i in ix); d = sum(len(norm(s0[i]["reference"])) for i in ix); return 100 * n / d
for corp in ["kespeech", "aishell3"]:
    ix = [i for i in ts if F[i]["corpus"] == corp]
    print(f"{corp} TS 子集 CER（自算，空=全漏）：11.17 {ce(E, ix):.2f} → r7 {ce(R7, ix):.2f}")
