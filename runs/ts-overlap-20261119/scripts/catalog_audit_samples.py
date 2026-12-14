"""Listening-audit samples of a trainer-owned catalog data config, drawn and rendered by the trainer's own data code
(code-v7 CatalogSwiftDataset and its training sampler, no encoding): what the model is really fed, with its answer.
Generator for open_audio_llm.data_streams.render_audit (FILE:samples); the data config comes from AUDIT_DATA_CONFIG.
With AUDIT_CLEAN_DIR, online-mixed target-speaker samples also leave the target track before mixing there (<id>.wav,
the training clean-teacher track; keeping it does not change the sample), so the answer can be checked on it. Training
keeps no such track for one-speaker source records (scene pool "1spk": the slot is the target utterance itself, mixed
with drawn interferers); for those the target as build_mixture placed it is kept (before level and noise).
The mode line also names the augmentation noise clip(s) mixed in, so a sound that the answer misses can be traced.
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
    import open_audio_llm.data.catalog_dataset as catalog_dataset
    from open_audio_llm.data.catalog_dataset import CatalogSwiftDataset, read_data_config

    from itertools import islice

    from open_audio_llm.data.catalog_sampler import CatalogBatchSampler

    ds = CatalogSwiftDataset(read_data_config(os.environ["AUDIT_DATA_CONFIG"]), encode=None, message_format="qwen3_asr")
    clean_dir = os.environ.get("AUDIT_CLEAN_DIR")
    ds.clean_teacher = bool(clean_dir)
    record = {}
    resolve = ds._resolve_audio

    def _resolve_audio(resolved, rng):  # remember the record, so a wrong answer can be traced to its source
        record.clear()
        record.update(id=resolved.record.id, metadata=resolved.record.metadata)
        return resolve(resolved, rng)

    build = catalog_dataset.build_mixture

    def build_mixture(*args, info=None, **kwargs):
        out = build(*args, info=info, **kwargs)
        record["placed"] = None if info is None else info.get("clean")
        return out

    choose = catalog_dataset.choose_from_groups

    def choose_from_groups(rng, groups, weights=None):
        item = choose(rng, groups, weights)
        if groups is ds.noise_groups:
            record.setdefault("noise", []).append(str(getattr(item, "id", item))[:80])
        return item

    ds._resolve_audio = _resolve_audio
    catalog_dataset.build_mixture = build_mixture
    catalog_dataset.choose_from_groups = choose_from_groups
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
        item = f"{k:03d}-{s.get('task', '')}"
        meta = record.get("metadata", {})
        clean = s.get("clean_mix_wav")
        if clean is None and meta.get("online_mix") and "target_speaker" in meta and "window_utts" not in meta:
            clean = record.get("placed")  # a one-speaker source record: the target alone (None when absent)
        if clean_dir and clean is not None:
            import soundfile as sf
            sf.write(f"{clean_dir}/{item}.wav", _wave(clean), 16000)
        yield {"id": item, "audio": audio, "enrollment": enroll, "sample_rate": 16000, "answer": answer, "segments": [],
               "mode": f"{s.get('task', '')} | {s.get('dataset_id', '')} | {record.get('id', '')} | {system[:80]}"
                       f" | noise: {', '.join(record.get('noise', [])) or '-'}"}
