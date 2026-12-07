"""tasks/32 white-box (12-05): the language-token distribution of a served model on GigaSpeech test clips.

Round 7 outputs text on 657 of the 4,678 blank-stratum clips (11.17: 577), 176 of them Arabic. This asks whether the
model's probability of "language None" dropped across the board (a calibration shift a decision rule could undo) or
only Arabic took mass on some sounds. It sends each clip the way the plain-ASR evaluation does (amphion-eval ca7d87f:
same catalog loader, prepare_audio, encode_for_server, empty system prompt, greedy) and keeps the top-20 log-probs of
the first OUT_TOKENS generated tokens plus the greedy text.

Clips: the frozen strata (blank / speech) plus N_SPEECH non-empty GigaSpeech test clips (fixed seed), the speech side
any decision rule has to keep.
usage: lang_logprob_probe.py DATA_CONFIG STRATA_TSV URL MODEL OUT_JSONL [N_SPEECH=2000] [OUT_TOKENS=24]
(amphion-eval python; DATA_CONFIG = the asr-benchmark data config, only its gigaspeech source is read)
"""
import base64
import json
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml
from amphion_eval.integrations.open_audio_llm.catalog import EvaluationDataset, read_config
from amphion_eval.integrations.open_audio_llm.native import encode_for_server, prepare_audio

SEED = 20261205


def main():
    data_config, strata_tsv, url, model, out = sys.argv[1:6]
    n_speech = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
    out_tokens = int(sys.argv[7]) if len(sys.argv) > 7 else 24
    config = yaml.safe_load(Path(data_config).read_text(encoding="utf-8"))
    config["evaluation"] = [s for s in config["evaluation"] if s["dataset_id"] == "gigaspeech"]
    config.pop("groups", None)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(config, f, allow_unicode=True)
    dataset = EvaluationDataset(read_config(f.name), "evaluation")
    strata = dict(line.rstrip("\n").split("\t") for line in open(strata_tsv, encoding="utf-8") if line.strip())
    index = {row.record.id: i for i, row in enumerate(dataset.records)}
    picks = [(sid, stratum) for sid, stratum in strata.items() if sid in index]
    missing = len(strata) - len(picks)
    speech = sorted(sid for sid, i in index.items() if sid not in strata and dataset.records[i].record.target.strip())
    random.Random(SEED).shuffle(speech)
    picks += [(sid, "ref_speech") for sid in speech[:n_speech]]
    print(f"{len(picks)} clips ({missing} strata ids not in the config)", flush=True)
    session = requests.Session()

    def one(pick):
        sid, stratum = pick
        waveform, _ = prepare_audio(dataset, index[sid])
        audio = base64.b64encode(encode_for_server(waveform, dataset.sampling_rate)).decode("ascii")
        body = {"model": model, "temperature": 0.0, "max_tokens": out_tokens, "seed": 42,
                "logprobs": True, "top_logprobs": 20,
                "messages": [{"role": "system", "content": ""},
                             {"role": "user", "content": [{"type": "input_audio",
                                                           "input_audio": {"data": audio, "format": "wav"}}]}]}
        choice = session.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=300).json()["choices"][0]
        steps = [{"token": t["token"], "logprob": t["logprob"],
                  "top": {c["token"]: round(c["logprob"], 4) for c in t["top_logprobs"]}}
                 for t in (choice.get("logprobs") or {}).get("content") or []]
        return {"id": sid, "stratum": stratum, "seconds": round(len(waveform) / dataset.sampling_rate, 3),
                "reference": dataset.records[index[sid]].record.target, "text": choice["message"]["content"] or "",
                "finish_reason": choice.get("finish_reason"), "steps": steps}

    with ThreadPoolExecutor(32) as pool, open(out, "w", encoding="utf-8") as f:
        for row in pool.map(one, picks):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
