"""Whitebox 12-05 Q1 addendum: language flips of the same blank segments across rounds (reads blank-seg-table.tsv). usage: python3 whitebox_blank_flip.py TABLE_TSV"""
import collections, sys, json
L = ["r1117", "stage1", "noctx", "noctxlid", "noctxasrce", "noctxallspk", "r5", "r6", "r7"]
rows = []
for l in open(sys.argv[1]):
    f = l.rstrip("\n").split("\t")
    rows.append((f[0], dict(zip(L, [("other" if x.startswith("other") else x) for x in f[1:10]])), json.loads(f[10])))
cs = ["none", "en", "zh", "ar", "other"]
for a in ("r6", "r5"):
    print(f"-- 行 {a} 列 r7 (全部 {len(rows)} 段)")
    print("      " + " ".join(f"{c:>6s}" for c in cs))
    for x in cs:
        sub = [r for r in rows if r[1][a] == x]
        c = collections.Counter(r[1]["r7"] for r in sub)
        print(f"{x:5s} " + " ".join(f"{c[k]:6d}" for k in cs) + f"  ({len(sub)})")
r7out = [r for r in rows if r[1]["r7"] != "none"]
anyout = [r for r in rows if any(v != "none" for v in r[1].values())]
stage2 = [r for r in rows if any(r[1][k] != "none" for k in L[2:])]
print(f"r7 有输出 {len(r7out)}; 9 个模型任一有输出 {len(anyout)}; 阶段2 各轮任一有输出 {len(stage2)}; 11.17/阶段1 任一有输出 {sum(1 for r in rows if r[1]['r1117'] != 'none' or r[1]['stage1'] != 'none')}")
mixed = [r for r in r7out if len({r[1][k] for k in L[2:] if r[1][k] != 'none'}) > 1]
print(f"r7 有输出的 {len(r7out)} 段中，阶段 2 各轮输出过 >=2 种语种的: {len(mixed)}")
# r7 输出段在阶段 2 其他 6 轮(noctx..r6)中被输出的轮数
c = collections.Counter(sum(r[1][k] != "none" for k in L[2:8]) for r in r7out)
print("r7 输出段在阶段 2 的其他 6 轮里被输出的轮数分布:", sorted(c.items()))
c = collections.Counter(sum(r[1][k] != "none" for k in L[2:8]) for r in rows if r[1]["r7"] == "none")
print("r7 不输出的段在其他 6 轮里被输出的轮数分布:", sorted(c.items()))
