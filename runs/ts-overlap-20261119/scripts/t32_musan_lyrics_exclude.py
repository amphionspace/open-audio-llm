"""docs/guides/empty-audio.md: singing with words is transcribed, so a MUSAN music clip with intelligible lyrics must not be
an empty target. Over the two engines' raw outputs on the 24,000 music clips of ts_nonspeech_pool v1 (amphiondata
musan-judge-20261204, Qwen3-ASR-1.7B and FireRedASR2-AED), a clip has intelligible words when both engines write 3+
tokens and the two texts agree (difflib ratio >= 0.6) -- the rule of the GigaSpeech empty-reference strata
(t34_empty_strata.py); a single engine writing over music is common and stays empty (README "第七轮").
Writes OUT_DIR/ts_nonspeech_pool-musan-music-exclude.txt (pool record ids, for the CE rows of that version) and
OUT_DIR/musan-music-exclude-media.txt (the MUSAN files holding such a clip, for musan music in nonspeech_sources, whose
windows are empty targets in the TS absent-target scenes).

usage: python -I t32_musan_lyrics_exclude.py JUDGE_OUT_JSONL_GZ OUT_DIR
"""
import collections
import difflib
import gzip
import json
import re
import sys
from pathlib import Path

DATA = Path("/workspace/data")
POOL = DATA / "datasets/ts_nonspeech_pool/versions/v1-20261016"
MIN_TOKENS, AGREE = 3, 0.6
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def norm(text):
    return re.sub(r"[^\w ]", "", (text or "").lower()).strip()


def tokens(text):
    """Words, with each CJK character counted as one."""
    return len(CJK.findall(text)) + len(CJK.sub(" ", text).split())


def main():
    judged, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for line in gzip.open(POOL / "records_all.jsonl.gz", "rt"):
        r = json.loads(line)
        if r["metadata"]["source_dataset"] == "musan:music":
            records[r["id"].rsplit(":", 1)[1]] = r
    paths = {}
    for line in gzip.open(POOL / "audio_index_all.jsonl.gz", "rt"):
        a = json.loads(line)
        paths[a["cut_id"]] = str(DATA / a["relative_path"])
    seen, hit, lang = 0, [], collections.Counter()
    for line in gzip.open(judged, "rt"):
        j = json.loads(line)
        seen += 1
        q, f = norm(j.get("qwen3")), norm(j.get("firered"))
        if tokens(q) >= MIN_TOKENS and tokens(f) >= MIN_TOKENS and difflib.SequenceMatcher(None, q, f).ratio() >= AGREE:
            hit.append(records[j["id"]])
            lang[j.get("qwen3_language")] += 1
    assert seen == len(records), (seen, len(records))
    (out / "ts_nonspeech_pool-musan-music-exclude.txt").write_text("".join(f"{r['id']}\n" for r in sorted(hit, key=lambda r: r["id"])))
    files = sorted({paths[r["audio_slots"][0]["ref"]["cut_id"]] for r in hit})
    (out / "musan-music-exclude-media.txt").write_text("".join(f"{p}\n" for p in files))
    print(f"{seen} music clips judged: {len(hit)} with intelligible words ({100 * len(hit) / seen:.1f}%), by language"
          f" {dict(lang.most_common(6))}; {len(files)} of {len(set(paths[r['audio_slots'][0]['ref']['cut_id']] for r in records.values()))} files")


main()
