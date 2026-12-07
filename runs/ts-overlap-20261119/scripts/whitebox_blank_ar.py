"""Whitebox 12-05 Q1: where do r7's Arabic (and new Chinese) outputs on GigaSpeech blank-stratum segments come from.
CPU only. Reads existing predictions + segment audio; writes a feature cache and prints a summary.
usage: python3 whitebox_blank_ar.py OUTDIR
"""
import collections, gzip, json, os, sys
from multiprocessing import Pool
import numpy as np

A = "/workspace/data/ae-runs"
E = "/workspace/workspace/mingdong/repo/oal-clean-teacher/runs/ts-overlap-20261119"
STRATA = E + "/tasks/34-stage3-llm-portuguese/cause-1204/gigaspeech-test-empty-strata-v1.tsv"
GIGA = "/workspace/data/datasets/gigaspeech/versions/legacy-20260804"
RUNS = {  # label -> asr-benchmark run (same data_config as r7's)
    "r1117": "whitebox-merge-v18a-es116inc/runs/run-20261128T184945Z-da779d94",
    "stage1": "ts-overlap-t31-dialog-s30000/runs/run-20261129T214934Z-40193a08",
    "noctx": "ts-overlap-t32-noctx-s10290/runs/run-20261130T034442Z-ab6cb022",
    "noctxlid": "ts-overlap-t32-noctxlid-s10290/runs/run-20261130T115353Z-26639441",
    "noctxasrce": "ts-overlap-t32-noctxasrce-s14149/runs/run-20261201T121503Z-1cad6e93",
    "noctxallspk": "ts-overlap-t32-noctxallspk-s11319/runs/run-20261130T202003Z-4820a7a7",
    "r5": "ts-overlap-t32-noctxr5-s18545/runs/run-20261202T064605Z-e9d34ba4",
    "r6": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T034735Z-6dce7766",
    "r7": "ts-overlap-t32-noctxr7-s19332/runs/run-20261205T025012Z-f3294c6e",
}
FRAME = 320  # 20 ms at 16 kHz


def judged_none(p):
    return (p.get("raw_text") or "").startswith("language None") or not (p.get("prediction") or "").strip()


def load_blank():
    stratum = {}
    for line in open(STRATA):
        seg, s = line.rstrip("\n").split("\t")
        stratum[seg.rsplit(":", 1)[1]] = s
    res = {}
    for lab, run in RUNS.items():
        d = {}
        for l in open(f"{A}/{run}/predictions.jsonl"):
            if "gigaspeech@icefall-20260908:test:" not in l[:80]:
                continue
            p = json.loads(l)
            if p.get("status") != "success" or (p.get("reference") or "").strip():
                continue
            seg = p["id"].rsplit(":", 1)[1]
            if stratum.get(seg) != "blank":
                continue
            none = judged_none(p)
            d[seg] = (None if none else (p.get("predicted_language") or "?"), "" if none else p["prediction"].strip())
        res[lab] = d
    return res


def seg_table():
    sup = {}
    for l in gzip.open(GIGA + "/test_sup_0/gigaspeech_supervisions_TEST.jsonl.gz", "rt"):
        j = json.loads(l)
        sup[j["id"]] = (j["recording_id"], j["start"], j["duration"])
    rec = {}
    for l in gzip.open(GIGA + "/test_rec_0/gigaspeech_recordings_TEST.jsonl.gz", "rt"):
        j = json.loads(l)
        rec[j["id"]] = j["sources"][0]["source"]
    return sup, rec


def feats_for_recording(args):
    import soundfile as sf
    path, segs = args
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    n = len(x) // FRAME
    fr = 20 * np.log10(np.sqrt((x[:n * FRAME].reshape(n, FRAME) ** 2).mean(1)) + 1e-9)
    p90 = float(np.percentile(fr, 90))
    out = {}
    for seg, st, du in segs:
        y = x[int(st * sr):int((st + du) * sr)]
        if len(y) < FRAME:
            out[seg] = None
            continue
        m = len(y) // FRAME
        f = 20 * np.log10(np.sqrt((y[:m * FRAME].reshape(m, FRAME) ** 2).mean(1)) + 1e-9)
        out[seg] = dict(dur=du, rms=float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)),
                        peak=float(20 * np.log10(np.abs(y).max() + 1e-9)),
                        f50=float((f > -50).mean()), f40=float((f > -40).mean()),
                        rel=float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)) - p90, recp90=p90)
    return out


def features(segs, outdir):
    cache = outdir + "/blank-audio-feats.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    sup, rec = seg_table()
    by = collections.defaultdict(list)
    for s in segs:
        r, st, du = sup[s]
        by[r].append((s, st, du))
    with Pool(8) as pool:
        parts = pool.map(feats_for_recording, [(rec[r], v) for r, v in by.items()], chunksize=1)
    F = {}
    for d in parts:
        F.update(d)
    json.dump(F, open(cache, "w"))
    return F


def cat(v):
    return "none" if v is None or v[0] is None else {"English": "en", "Chinese": "zh", "Arabic": "ar"}.get(v[0], "other:" + str(v[0]))


def q(a, qs=(10, 50, 90)):
    return " ".join(f"{np.percentile(a, k):7.2f}" for k in qs) if len(a) else "-"


def crosstab(res, segs, labels, title):
    print(f"\n#### {title} (n={len(segs)}): 各模型在这些段上的输出类别")
    cats = ["none", "en", "zh", "ar", "other"]
    print("model        " + " ".join(f"{c:>6s}" for c in cats))
    for lab in labels:
        c = collections.Counter(("other" if cat(res[lab].get(s)).startswith("other") else cat(res[lab].get(s))) for s in segs)
        print(f"{lab:12s} " + " ".join(f"{c[k]:6d}" for k in cats))


def main():
    outdir = sys.argv[1]
    res = load_blank()
    segs = sorted(set.intersection(*[set(d) for d in res.values()]))
    print(f"blank segments in all {len(RUNS)} runs: {len(segs)}")
    labels = list(RUNS)
    for lab in labels:
        c = collections.Counter(cat(res[lab][s]) for s in segs)
        print(f"{lab:12s} output {len(segs) - c['none']:4d}  " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))
    r7ar = [s for s in segs if cat(res["r7"][s]) == "ar"]
    new = [s for s in segs if res["r7"][s][0] and not res["r1117"][s][0]]
    new_zh = [s for s in new if cat(res["r7"][s]) == "zh"]
    crosstab(res, r7ar, labels, "r7 输出阿语")
    crosstab(res, new, labels, "r7 新增（r7 有输出、11.17 无）")
    crosstab(res, new_zh, labels, "r7 新增且输出中文")
    # first round that outputs Arabic on these segments
    print("\n#### r7 阿语 176 段：各模型是否也输出阿语（任一阶段-2 之前模型）")
    for lab in labels[:-1]:
        print(f"{lab:12s} ar-output on the same segs: {sum(cat(res[lab][s]) == 'ar' for s in r7ar)}")
    print("\n#### 全部 blank 段：11.17 状态 (行) x r7 状态 (列)")
    cs = ["none", "en", "zh", "ar", "other"]
    for rows_lab in ("r1117", "stage1"):
        print(f"-- 行 {rows_lab}, 列 r7")
        print("      " + " ".join(f"{c:>6s}" for c in cs))
        for a in cs:
            sub = [s for s in segs if (cat(res[rows_lab][s]) if not cat(res[rows_lab][s]).startswith("other") else "other") == a]
            c = collections.Counter(cat(res["r7"][s]) if not cat(res["r7"][s]).startswith("other") else "other" for s in sub)
            print(f"{a:5s} " + " ".join(f"{c[k]:6d}" for k in cs) + f"   (行合计 {len(sub)})")
    # audio features
    F = features(segs, outdir)
    grp = {"A r7=阿语": r7ar,
           "B r7=英/中": [s for s in segs if cat(res["r7"][s]) in ("en", "zh")],
           "C 两边都无输出(r7&11.17)": [s for s in segs if not res["r7"][s][0] and not res["r1117"][s][0]],
           "D r7 新增中文": new_zh,
           "E r7=阿语且11.17=英": [s for s in r7ar if cat(res["r1117"][s]) == "en"],
           "F r7=阿语且11.17 无": [s for s in r7ar if cat(res["r1117"][s]) == "none"],
           "ALL blank": segs}
    print("\n#### 来源前缀 (POD/YOU/AUD)")
    for g, v in grp.items():
        c = collections.Counter(s[:3] for s in v)
        print(f"{g:26s} n={len(v):5d} " + " ".join(f"{k}={c[k]}({100 * c[k] / max(len(v), 1):.0f}%)" for k in ("POD", "YOU", "AUD")))
    print("\n#### 按来源前缀的输出率 (分母=该来源 blank 段数)")
    for pre in ("POD", "YOU"):
        v = [s for s in segs if s.startswith(pre)]
        n = len(v)
        print(f"{pre} n={n}  r7_ar {sum(cat(res['r7'][s]) == 'ar' for s in v)} ({100 * sum(cat(res['r7'][s]) == 'ar' for s in v) / n:.1f}%)  r7_en/zh {sum(cat(res['r7'][s]) in ('en', 'zh') for s in v)} ({100 * sum(cat(res['r7'][s]) in ('en', 'zh') for s in v) / n:.1f}%)  r1117_out {sum(res['r1117'][s][0] is not None for s in v)} ({100 * sum(res['r1117'][s][0] is not None for s in v) / n:.1f}%)")
    print("-- 同上，限 RMS>-40dBFS 的段")
    for pre in ("POD", "YOU"):
        v = [s for s in segs if s.startswith(pre) and F.get(s) and F[s]["rms"] > -40]
        n = len(v)
        print(f"{pre} n={n}  r7_ar {sum(cat(res['r7'][s]) == 'ar' for s in v)} ({100 * sum(cat(res['r7'][s]) == 'ar' for s in v) / n:.1f}%)  r7_en/zh {sum(cat(res['r7'][s]) in ('en', 'zh') for s in v)} ({100 * sum(cat(res['r7'][s]) in ('en', 'zh') for s in v) / n:.1f}%)  r1117_out {sum(res['r1117'][s][0] is not None for s in v)} ({100 * sum(res['r1117'][s][0] is not None for s in v) / n:.1f}%)")
    print("\n#### 时长/电平 分位 P10/P50/P90")
    for key, nm in [("dur", "时长 s"), ("rms", "RMS dBFS"), ("peak", "峰值 dBFS"), ("f50", "帧比例>-50dBFS"), ("f40", "帧比例>-40dBFS"), ("rel", "RMS-录音P90帧电平 dB")]:
        print(f"-- {nm}")
        for g, v in grp.items():
            a = np.array([F[s][key] for s in v if F.get(s)])
            print(f"   {g:26s} n={len(a):5d} {q(a)}  mean={a.mean():8.3f}")
    # durations bins
    print("\n#### 时长分箱：每箱 blank 段数 / r7 输出阿语占比 / r7 输出英中占比 / 11.17 输出占比")
    bins = [0, 0.5, 1, 2, 3, 5, 10, 100]
    for lo, hi in zip(bins, bins[1:]):
        v = [s for s in segs if F.get(s) and lo <= F[s]["dur"] < hi]
        n = max(len(v), 1)
        ar = sum(cat(res["r7"][s]) == "ar" for s in v)
        enzh = sum(cat(res["r7"][s]) in ("en", "zh") for s in v)
        b = sum(res["r1117"][s][0] is not None for s in v)
        print(f"{lo:4}-{hi:<4} n={len(v):5d}  r7_ar {ar:4d} ({100 * ar / n:4.1f}%)  r7_en/zh {enzh:4d} ({100 * enzh / n:4.1f}%)  r1117_out {b:4d} ({100 * b / n:4.1f}%)")
    print("\n#### 电平分箱 (RMS dBFS)")
    bins = [-200, -70, -60, -50, -40, -30, 0]
    for lo, hi in zip(bins, bins[1:]):
        v = [s for s in segs if F.get(s) and lo <= F[s]["rms"] < hi]
        n = max(len(v), 1)
        ar = sum(cat(res["r7"][s]) == "ar" for s in v)
        enzh = sum(cat(res["r7"][s]) in ("en", "zh") for s in v)
        b = sum(res["r1117"][s][0] is not None for s in v)
        print(f"{lo:5}..{hi:<4} n={len(v):5d}  r7_ar {ar:4d} ({100 * ar / n:4.1f}%)  r7_en/zh {enzh:4d} ({100 * enzh / n:4.1f}%)  r1117_out {b:4d} ({100 * b / n:4.1f}%)")
    # texts
    print("\n#### r7 阿语输出文本（长度 / 最常见）")
    ar_t = [res["r7"][s][1] for s in r7ar]
    json.dump({s: res["r7"][s][1] for s in r7ar}, open(outdir + "/r7-ar-texts.json", "w"), ensure_ascii=False)
    ln = np.array([len(t) for t in ar_t]); wd = np.array([len(t.split()) for t in ar_t])
    print(f"chars P10/50/90/max {q(ln)} {ln.max()}  words {q(wd)} {wd.max()}; words<=2: {(wd <= 2).sum()}, <=4: {(wd <= 4).sum()}, >=10: {(wd >= 10).sum()}")
    for t, c in collections.Counter(ar_t).most_common(15):
        print(f"  {c:3d} x {t[:70]}")
    print("\n#### r7 新增中文输出文本")
    zt = [res["r7"][s][1] for s in new_zh]
    for t, c in collections.Counter(zt).most_common(12):
        print(f"  {c:3d} x {t[:40]}")
    print("11.17 中文输出（156 段）里 r7 也输出中文的:", sum(cat(res["r1117"][s]) == "zh" and cat(res["r7"][s]) == "zh" for s in segs),
          "; 11.17 中文且 r7 输出英/阿/无:", collections.Counter(cat(res["r7"][s]) for s in segs if cat(res["r1117"][s]) == "zh"))
    print("\n#### 11.17 的英文输出文本 vs r7 阿语 (英文输出文本最常见, 在 A 组 E 子组)")
    for t, c in collections.Counter(res["r1117"][s][1].lower() for s in grp["E r7=阿语且11.17=英"]).most_common(10):
        print(f"  {c:3d} x {t[:60]}")
    # keep per-seg table
    with open(outdir + "/blank-seg-table.tsv", "w") as f:
        for s in segs:
            f.write(s + "\t" + "\t".join(f"{cat(res[l][s])}" for l in labels) + "\t" + json.dumps(res["r7"][s][1], ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
