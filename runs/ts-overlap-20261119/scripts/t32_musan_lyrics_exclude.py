"""docs/guides/empty-audio.md: singing with words is transcribed, so a MUSAN music clip with intelligible lyrics must not be
an empty target. Over the two engines' raw outputs on the 24,000 music clips of ts_nonspeech_pool v1 (amphiondata
musan-judge-20261204, Qwen3-ASR-1.7B and FireRedASR2-AED), a clip has intelligible words when both engines write 3+
tokens and the two texts agree (difflib ratio >= 0.6) -- the rule of the GigaSpeech empty-reference strata
(t34_empty_strata.py); a single engine writing over music is common and stays empty (README "第七轮").
Clips FireRed has not answered (its dev run slowed to ~400 clips/h on crowded GPUs, 12-04) are excluded when Qwen3 alone
writes 3+ tokens: leaving out an empty target never mislabels anything, so missing judgements fall on the safe side.
Writes OUT_DIR/ts_nonspeech_pool-musan-music-exclude.txt (pool record ids, for the CE rows of that version) and
OUT_DIR/musan-music-exclude-media.txt (the MUSAN files holding such a clip, for musan music in nonspeech_sources, whose
windows are empty targets in the TS absent-target scenes).

usage: python -I t32_musan_lyrics_exclude.py JUDGE_ANSWERS_DIR OUT_DIR [KIND]   (answers/<KIND>: qwen3.jsonl, firered-*.jsonl)
KIND is music (default) or noise (12-05, task 35: the same rule on the 24,000 MUSAN noise clips of the pool).
"""
import collections
import difflib
import glob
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
    kind = sys.argv[3] if len(sys.argv) > 3 else "music"
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for line in gzip.open(POOL / "records_all.jsonl.gz", "rt"):
        r = json.loads(line)
        if r["metadata"]["source_dataset"] == f"musan:{kind}":
            records[r["id"].rsplit(":", 1)[1]] = r
    paths = {}
    for line in gzip.open(POOL / "audio_index_all.jsonl.gz", "rt"):
        a = json.loads(line)
        paths[a["cut_id"]] = str(DATA / a["relative_path"])
    qwen3 = {}
    for line in open(judged / "qwen3.jsonl"):
        j = json.loads(line)
        head, _, text = j["raw"].partition("<asr_text>")  # "language <X><asr_text><text>", as musan_judge.split_qwen
        qwen3[j["id"].rsplit(":", 1)[1]] = (head.strip().removeprefix("language").strip() or None, text if _ else head)
    fire = {}
    for path in sorted(glob.glob(str(judged / "firered-*.jsonl"))):
        for line in open(path):
            j = json.loads(line)
            if j["status"] == "success":
                fire[j["id"].rsplit(":", 1)[1]] = j["text"]
    assert set(qwen3) == set(records), (len(qwen3), len(records))
    hit, lang, how = [], collections.Counter(), collections.Counter()
    for key, (language, text) in qwen3.items():
        q = norm(text)
        if key in fire:
            f = norm(fire[key])
            lyric = tokens(q) >= MIN_TOKENS and tokens(f) >= MIN_TOKENS and difflib.SequenceMatcher(None, q, f).ratio() >= AGREE
            how["two engines agree" if lyric else "two engines, empty"] += 1
        else:
            lyric = tokens(q) >= MIN_TOKENS
            how["no FireRed, Qwen3 3+ tokens" if lyric else "no FireRed, Qwen3 short"] += 1
        if lyric:
            hit.append(records[key])
            lang[language] += 1
    seen = len(qwen3)
    (out / f"ts_nonspeech_pool-musan-{kind}-exclude.txt").write_text("".join(f"{r['id']}\n" for r in sorted(hit, key=lambda r: r["id"])))
    files = sorted({paths[r["audio_slots"][0]["ref"]["cut_id"]] for r in hit})
    (out / f"musan-{kind}-exclude-media.txt").write_text("".join(f"{p}\n" for p in files))
    print(f"{seen} {kind} clips ({dict(how)}): {len(hit)} excluded ({100 * len(hit) / seen:.1f}%), by language"
          f" {dict(lang.most_common(6))}; {len(files)} of {len(set(paths[r['audio_slots'][0]['ref']['cut_id']] for r in records.values()))} files")


main()
