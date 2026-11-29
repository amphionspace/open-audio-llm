"""tasks/32 G1 / G2 (ctx stage-2 spec section 3). usage: python3 -I ctx_g12.py RUN_DIR [RUN_DIR ...]
G1 / G2 subsets of a ctx-v2 run (think off): Emilia mined items, G1 = train_overlap unseen (1,680),
G2 = corpus transcript already correct x explicit (662; gate.py's mined grouping)."""
import gzip, json, sys
MINED = [f"/workspace/data/datasets/context_correction_zh/versions/{v}/records/mined_real.jsonl.gz" for v in ("v1-20261018", "v2-20261116")]
need = {}
for p in MINED:
    for l in gzip.open(p, "rt"):
        r = json.loads(l); need[r["id"]] = not r["metadata"]["corpus_transcript_correct"]
for run in sys.argv[1:]:
    rows = [x for x in map(json.loads, open(run + "/context-correction-scores.jsonl")) if x["mode"] == "asr" and x["kind"] == "mined" and x["source"].endswith("emilia_zh")]
    g1 = [x["target_ok"] for x in rows if x["train_overlap"] == "unseen"]
    g2 = [x["target_ok"] for x in rows if not need[x["id"]] and x["category"] == "explicit"]
    print(run.split("/")[-3], run.split("/")[-1], f"G1 {len(g1)} {100*sum(g1)/len(g1):.2f}", f"G2 {len(g2)} {100*sum(g2)/len(g2):.2f}", "sources", sorted({x["source"] for x in rows}))
