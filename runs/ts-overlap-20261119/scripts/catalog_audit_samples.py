"""Listening-audit samples of a trainer-owned catalog data config, drawn and rendered by the trainer's own data code
(code-v7 CatalogSwiftDataset and its training sampler, no encoding): what the model is really fed, with its answer.
Generator for open_audio_llm.data_streams.render_audit (FILE:samples); the data config comes from AUDIT_DATA_CONFIG.
usage: run_catalog_audit.sh (loads main's data_streams.py by path, code-v7 on PYTHONPATH)"""
import os

import numpy as np


def _wave(x):
    if isinstance(x, (bytes, bytearray)):
        import io
        import soundfile as sf
        return sf.read(io.BytesIO(x), dtype="float32")[0]
    return np.asarray(x, dtype=np.float32)


def samples(n, seed):
    from open_audio_llm.data.catalog_dataset import CatalogSwiftDataset, read_data_config

    from itertools import islice

    from open_audio_llm.data.catalog_sampler import CatalogBatchSampler

    ds = CatalogSwiftDataset(read_data_config(os.environ["AUDIT_DATA_CONFIG"]), encode=None, message_format="qwen3_asr")
    # The training sampler (source weights and mixing as trained); seed k skips the first k*n batches.
    order = (batch[0] for batch in CatalogBatchSampler(ds, batch_size=1, rank=0, world_size=1, shuffle=True))
    for k, idx in enumerate(islice(order, seed * n, seed * n + n)):
        s = ds[idx]
        answer = next((m["content"] for m in s["messages"] if m["role"] == "assistant"), "")
        system = next((m["content"] for m in s["messages"] if m["role"] == "system"), "")
        if s.get("mix_wav") is not None:
            audio, enroll = _wave(s["mix_wav"]), _wave(s["audios"][0])
        else:
            audio, enroll = _wave(s["audios"][-1]), None
        yield {"id": f"{k:03d}-{s.get('task', '')}", "audio": audio, "enrollment": enroll, "sample_rate": 16000,
               "answer": answer, "segments": [], "mode": f"{s.get('task', '')} | {s.get('dataset_id', '')} | {system[:80]}"}
