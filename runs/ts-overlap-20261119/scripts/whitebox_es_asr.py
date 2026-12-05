"""Whitebox 12-05 Q2: where does the Spanish plain-ASR WER rise (11.17 -> r6 -> r7) come from. CPU only.
Per-sentence S/D/I with amphion_eval tokenize_text + edit_distance (run with the pinned ae venv python, -I).
usage: python3 whitebox_es_asr.py
"""
import collections, json, sys
import numpy as np
sys.path.insert(0, "/workspace/data/ts-overlap-20261119/ar-baseline/amphion-eval-0.15.0-ca7d87f")
from amphion_eval.normalize import tokenize_text
from amphion_eval.score import edit_distance

A = "/workspace/data/ae-runs"
RUNS = {
    "r1117": "whitebox-merge-v18a-es116inc/runs/run-20261128T191341Z-42ceeab6",
    "stage1": "ts-overlap-t31-dialog-s30000/runs/run-20261129T214934Z-f3ef929c",
    "r6": "ts-overlap-t32-noctxr6-s18947/runs/run-20261203T034815Z-abce8518",
    "r7": "ts-overlap-t32-noctxr7-s19332/runs/run-20261205T025012Z-8b379878",
}
SHORT = {"common_voice_es": "CV", "fleurs_es": "FLEURS", "mls_es": "MLS"}


def load(run):
    d = {}
    for l in open(f"{A}/{run}/predictions.jsonl"):
        p = json.loads(l)
        a = tokenize_text(p["reference"], "es")
        b = tokenize_text(p["prediction"], "es")
        s, de, i, c = edit_distance(a, b)
        d[p["id"]] = dict(src=SHORT[p["source"].split("@")[0]], ref=p["reference"], hyp=p["prediction"], lang=p.get("predicted_language"),
                          s=s, d=de, i=i, n=len(a), empty=not p["prediction"].strip(), fin=p.get("finish_reason"), ntok=p.get("completion_tokens"))
    return d


def agg(rows):
    n = sum(r["n"] for r in rows)
    s, d, i = (sum(r[k] for r in rows) for k in "sdi")
    return n, s, d, i


def main():
    R = {k: load(v) for k, v in RUNS.items()}
    ids = sorted(set.intersection(*[set(v) for v in R.values()]))
    print(f"sentences {len(ids)}; (ref units/err from my tokenization; official 11.17 14172/269556, r7 14453/269556)")
    print("\n#### 按来源 WER 与替换/删除/插入 (错误数; 括号内=占该来源参考词数%)")
    for src in ("ALL", "CV", "FLEURS", "MLS"):
        sel = [i for i in ids if src == "ALL" or R["r1117"][i]["src"] == src]
        n0 = agg([R["r1117"][i] for i in sel])[0]
        print(f"-- {src}: {len(sel)} 句, {n0} 词")
        for k in R:
            n, s, d, i_ = agg([R[k][i] for i in sel])
            print(f"   {k:7s} err {s + d + i_:6d} ({100 * (s + d + i_) / n:.3f}%)  S {s:6d} ({100 * s / n:.3f}%)  D {d:5d} ({100 * d / n:.3f}%)  I {i_:5d} ({100 * i_ / n:.3f}%)")
        b, c = agg([R["r1117"][i] for i in sel]), agg([R["r7"][i] for i in sel])
        print(f"   r7-11.17: dErr {sum(c[1:]) - sum(b[1:]):+d} = S {c[1] - b[1]:+d} D {c[2] - b[2]:+d} I {c[3] - b[3]:+d}; r7-r6: " +
              f"{sum(c[1:]) - sum(agg([R['r6'][i] for i in sel])[1:]):+d}")
    print("\n#### 语种标签非 Spanish 的句子")
    for k in R:
        bad = [i for i in ids if R[k][i]["lang"] != "Spanish"]
        e = sum(R[k][i]["s"] + R[k][i]["d"] + R[k][i]["i"] for i in bad)
        print(f"{k:7s} 非 Spanish 标签 {len(bad)} 句 ({collections.Counter(R[k][i]['lang'] for i in bad).most_common(4)}), 贡献错误 {e} (占全部 {100 * e / sum(R[k][i]['s'] + R[k][i]['d'] + R[k][i]['i'] for i in ids):.1f}%), 这些句子在 11.17 上错误 {sum(R['r1117'][i]['s'] + R['r1117'][i]['d'] + R['r1117'][i]['i'] for i in bad)}")
    print("\n#### r7 误差差 (r7-11.17) 按 r7 输出语种标签分解，以及 r6->r7、stage1 对 11.17")
    def E(k, sel): return sum(R[k][i]["s"] + R[k][i]["d"] + R[k][i]["i"] for i in sel)
    for k in ("stage1", "r6", "r7"):
        parts = collections.OrderedDict()
        for g in ("Spanish", "English", "Arabic", "other"):
            sel = [i for i in ids if (R[k][i]["lang"] if R[k][i]["lang"] in ("Spanish", "English", "Arabic") else "other") == g]
            parts[g] = (len(sel), E(k, sel) - E("r1117", sel))
        print(f"{k:7s} vs 11.17 总 {E(k, ids) - E('r1117', ids):+d}; 按 {k} 标签: " + "; ".join(f"{g} {n}句 {d:+d}" for g, (n, d) in parts.items()))
    ar = [i for i in ids if R["r7"][i]["lang"] == "Arabic"]
    print(f"r7 标签 Arabic {len(ar)} 句: r7 错误 {E('r7', ar)} (参考词 {sum(R['r7'][i]['n'] for i in ar)}), 11.17 {E('r1117', ar)}, stage1 {E('stage1', ar)}, r6 {E('r6', ar)}, 这 30 句占 CV 句数 {100 * len(ar) / 15900:.2f}%; 其中输出含阿拉伯字母的 {sum(any(chr(0x600) <= c <= chr(0x6ff) for c in R['r7'][i]['hyp']) for i in ids)} 句(全集)")
    ex = [i for i in ids if R["r7"][i]["lang"] != "Spanish"]
    print(f"r7 非 Spanish 标签 {len(ex)} 句，去掉后 r7-11.17 = {E('r7', ids) - E('r1117', ids) - (E('r7', ex) - E('r1117', ex)):+d}（去掉前 {E('r7', ids) - E('r1117', ids):+d}）, 对应 WER 差 {100 * (E('r7', ids) - E('r1117', ids) - (E('r7', ex) - E('r1117', ex))) / sum(R['r1117'][i]['n'] for i in ids):+.3f} pt")
    print(f"Arabic 标签句子在 r6 vs r7 里各来源: " + str(collections.Counter(R['r7'][i]['src'] for i in ar)))
    print("\n#### 空输出句子")
    for k in R:
        em = [i for i in ids if R[k][i]["empty"]]
        print(f"{k:7s} 空输出 {len(em)} 句, 错误 {sum(R[k][i]['n'] for i in em)}")
    print("\n#### 逐句错误数变化 r7 vs 11.17 / r6")
    for base in ("r1117", "r6"):
        dl = np.array([(R["r7"][i]["s"] + R["r7"][i]["d"] + R["r7"][i]["i"]) - (R[base][i]["s"] + R[base][i]["d"] + R[base][i]["i"]) for i in ids])
        print(f"r7 vs {base}: 变差 {int((dl > 0).sum())} 句 (+{int(dl[dl > 0].sum())}), 变好 {int((dl < 0).sum())} 句 ({int(dl[dl < 0].sum())}), 不变 {int((dl == 0).sum())}; 净 {int(dl.sum()):+d}")
        order = np.sort(dl)[::-1]
        print(f"   变差最多的 20 句合计 {int(order[:20].sum()):+d}; 变化>=3 的句子 {int((dl >= 3).sum())} 句 合计 {int(dl[dl >= 3].sum()):+d}; |变化|<=2 的句子净 {int(dl[np.abs(dl) <= 2].sum()):+d}")
        n = np.array([R["r1117"][i]["n"] for i in ids])
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(2000):
            ix = rng.integers(0, len(ids), len(ids))
            boots.append(100 * dl[ix].sum() / n[ix].sum())
        print(f"   WER 差 {100 * dl.sum() / n.sum():+.3f} pt, 配对 bootstrap 95% CI [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}]")
    # by ref length / by first-token capitalisation etc.
    print("\n#### 按参考长度(词)分箱 r7-11.17 错误差")
    for lo, hi in [(0, 4), (4, 7), (7, 10), (10, 15), (15, 25), (25, 1000)]:
        sel = [i for i in ids if lo <= R["r1117"][i]["n"] < hi]
        b = sum(agg([R["r1117"][i] for i in sel])[1:]); c = sum(agg([R["r7"][i] for i in sel])[1:]); n = agg([R["r1117"][i] for i in sel])[0]
        print(f"   {lo}-{hi}: {len(sel):6d} 句 {n:7d} 词  11.17 {100 * b / n:.2f}%  r7 {100 * c / n:.2f}%  dErr {c - b:+d}")
    print("\n#### 变差最多的 20 句 (r7 vs 11.17): id | err 11.17->r7 | 参考 | 11.17 输出 | r7 输出 (各前60字)")
    def err(k, i): return R[k][i]["s"] + R[k][i]["d"] + R[k][i]["i"]
    for i in sorted(ids, key=lambda i: -(err("r7", i) - err("r1117", i)))[:20]:
        r = R["r7"][i]
        print(f"{i.split(':')[-1]} | {err('r1117', i)}->{err('r7', i)} [{r['src']}, lang={r['lang']}] | {r['ref'][:60]} | {R['r1117'][i]['hyp'][:60]} | {r['hyp'][:60]}")
    print("\n#### r7 变差句子中 r7 输出 token 数过长(>=3倍参考词)或重复的:")
    long_ = [i for i in ids if R["r7"][i]["i"] >= 5 and err("r7", i) - err("r1117", i) > 0]
    print(len(long_), "sentences with >=5 insertions and worse than 11.17; total delta", sum(err("r7", i) - err("r1117", i) for i in long_))
    # tokens-level top changed words (11.17 vs r7 on worse sentences): substitution pair counts via naive diff
    import difflib
    pairs = collections.Counter()
    for i in ids:
        a = tokenize_text(R["r7"][i]["ref"], "es"); b1 = tokenize_text(R["r1117"][i]["hyp"], "es"); b7 = tokenize_text(R["r7"][i]["hyp"], "es")
        if b1 == b7:
            continue
        sm = difflib.SequenceMatcher(None, b1, b7, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                pairs[(" ".join(b1[i1:i2]), " ".join(b7[j1:j2]))] += 1
    print("\n#### 11.17 与 r7 输出不同处最常见 (11.17 片段 -> r7 片段), 共 %d 句输出不同" % sum(1 for i in ids if tokenize_text(R['r1117'][i]['hyp'], 'es') != tokenize_text(R['r7'][i]['hyp'], 'es')))
    for (x, y), c in pairs.most_common(15):
        print(f"   {c:4d}  '{x}' -> '{y}'")


if __name__ == "__main__":
    main()
