"""Whitebox 12-05 Q1c: which r7 Arabic training source do the r7 Arabic outputs on GigaSpeech blank segments copy.
Streams the 7 Arabic ASR training sources of configs/t32-ce-data-noctx-r7.yaml (text, clean.pass, r7 exclude list) and looks up
the r7 Arabic output texts (r7-ar-texts.json from whitebox_blank_ar.py). CPU only.
usage: python3 whitebox_ar_trainmatch.py R7_AR_TEXTS_JSON OUT_JSON
"""
import collections, gzip, json, re, sys
from multiprocessing import Pool

D = "/workspace/data/datasets"
X = "/workspace/data/ts-overlap-20261119/task32-stage2/exclude-r7-ar-empty-audio"
SRC = {  # name -> (supervision file, exclude file, qualified id prefix)
    "common_voice_ar": (D + "/common_voice_ar/versions/ar-train-v1-20261128/cv-ar_supervisions_train.jsonl.gz", "common_voice_ar-exclude.txt", "common_voice_ar@ar-train-v1-20261128:train:"),
    "fleurs_ar": (D + "/fleurs_ar/versions/ar-train-v1-20261128/" + "fleurs-ar_supervisions_train.jsonl.gz", "fleurs_ar-exclude.txt", "fleurs_ar@ar-train-v1-20261128:train:"),
    "mgb2": (D + "/mgb2/versions/ar-train-v1-20261128/mgb2_supervisions_train.jsonl.gz", "mgb2-exclude.txt", "mgb2@ar-train-v1-20261128:train:"),
    "yodas_ar": (D + "/yodas_ar/versions/ar-train-lid-20261130/yodas-ar_supervisions_train.jsonl.gz", "yodas_ar-exclude.txt", "yodas_ar@ar-train-lid-20261130:train:"),
    "masc": (D + "/masc/versions/ar-train-lid-20261130/masc_supervisions_train.jsonl.gz", "masc-exclude.txt", "masc@ar-train-lid-20261130:train:"),
    "opendatalab_multilingual": (D + "/opendatalab_multilingual/versions/ar-train-v1-20261128/opendatalab-multilingual_supervisions_train.jsonl.gz", "opendatalab_multilingual-exclude.txt", "opendatalab_multilingual@ar-train-v1-20261128:train:"),
    "emilia2": (D + "/emilia2/versions/ar-train-v1-20261128/emilia2-ar_supervisions_train.jsonl.gz", "emilia2-exclude.txt", "emilia2@ar-train-v1-20261128:train:"),
}
TEXT = re.compile(r', "text": "((?:[^"\\]|\\.)*)"')
KEEP = re.compile(r"[^ء-ي0-9a-zA-Z]")


def key(t):
    return KEEP.sub("", t)


def scan(args):
    name, exact, norm = args
    import glob
    sup, exf, pre = SRC[name]
    if not glob.glob(sup):
        sup = glob.glob(sup.rsplit("/", 1)[0] + "/*supervisions_train.jsonl.gz")[0]
    ex = set(l.strip() for l in open(f"{X}/{exf}"))
    out = {"rows": 0, "kept": 0, "exact_kept": collections.Counter(), "exact_any": collections.Counter(),
           "norm_kept": collections.Counter(), "norm_any": collections.Counter()}
    for line in gzip.open(sup, "rt"):
        out["rows"] += 1
        m = TEXT.search(line)
        if not m:
            continue
        t = m.group(1)
        if "\\" in t:
            t = json.loads('"' + t + '"')
        e = t in exact
        k = key(t)
        n = k in norm
        if not (e or n):
            continue
        j = json.loads(line)
        kept = j.get("custom", {}).get("clean", {}).get("pass") is True and (pre + j["id"]) not in ex
        if e:
            out["exact_any"][t] += 1
            if kept:
                out["exact_kept"][t] += 1
        if n:
            out["norm_any"][k] += 1
            if kept:
                out["norm_kept"][k] += 1
    return name, out


def main():
    texts = json.load(open(sys.argv[1]))
    exact = set(texts.values())
    norm = {key(t) for t in exact}
    with Pool(7) as pool:
        res = dict(pool.map(scan, [(n, exact, norm) for n in SRC], chunksize=1))
    segs = list(texts)
    print(f"r7 Arabic outputs: {len(segs)} segments, {len(exact)} unique texts, {len(norm)} unique normalized keys")
    print("source                      rows  | exact: kept-match segs / uniq texts / train rows | exact incl. excluded or not-clean | norm(no punct/diacritics): kept-match segs")
    owners = collections.defaultdict(set); nowners = collections.defaultdict(set)
    for n, o in res.items():
        es = [s for s in segs if texts[s] in o["exact_kept"]]
        ea = [s for s in segs if texts[s] in o["exact_any"]]
        ns = [s for s in segs if key(texts[s]) in o["norm_kept"]]
        for s in es:
            owners[s].add(n)
        for s in ns:
            nowners[s].add(n)
        print(f"{n:26s} {o['rows']:9d} | {len(es):4d} / {len({texts[s] for s in es}):4d} / {sum(o['exact_kept'][texts[s]] for s in es):7d} | {len(ea):4d} | {len(ns):4d}")
    print(f"exact kept-match any source: {len(owners)} segments; normalized kept-match any source: {len(nowners)}; both none: {len(segs) - len(set(owners) | set(nowners))}")
    c = collections.Counter(tuple(sorted(v)) for v in owners.values())
    print("exact owners (set of sources) -> segs:", dict(c))
    # per matched text: sources and train-row counts
    print("\nexact-matched texts (segs, text, {source: train rows kept}):")
    rows = collections.Counter(texts[s] for s in owners)
    for t, nseg in rows.most_common(60):
        print(f"  {nseg:2d} | {t[:50]:50s} | " + ", ".join(f"{n}:{o['exact_kept'][t]}" for n, o in res.items() if o["exact_kept"][t]))
    json.dump({"owners": {s: sorted(v) for s, v in owners.items()}, "nowners": {s: sorted(v) for s, v in nowners.items()}}, open(sys.argv[2], "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
