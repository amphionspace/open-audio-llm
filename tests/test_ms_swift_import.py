import subprocess
import sys
from threading import Event

import pytest

from open_audio_llm.integrations.ms_swift.template import normalize_audio_sample


def test_ms_swift_template_normalizes_audio_column():
    sample = normalize_audio_sample({"audio": "a.wav", "task": "asr"})
    assert sample.audios == ["a.wav"]
    assert sample.task == "asr"


def test_checkpoint_upload_preserves_plain_transformers_callbacks():
    subprocess.run([sys.executable, "-c", """
from transformers import TrainerControl, TrainerState, TrainingArguments, trainer

callbacks = tuple(trainer.DEFAULT_CALLBACKS)
progress = trainer.DEFAULT_PROGRESS_CALLBACK
from open_audio_llm.integrations.ms_swift.checkpoint_upload import CheckpointUploadCallback

assert tuple(trainer.DEFAULT_CALLBACKS) == callbacks
assert trainer.DEFAULT_PROGRESS_CALLBACK is progress
args = TrainingArguments(output_dir=".", use_cpu=True, report_to=[])
for callback in trainer.DEFAULT_CALLBACKS:
    callback().on_epoch_end(args, TrainerState(epoch=1.0), TrainerControl())
"""], check=True)


def test_swift_training_still_installs_grpo_patches():
    from open_audio_llm.integrations.ms_swift import train
    from swift.rlhf_trainers.grpo_trainer import GRPOTrainer
    from swift.template.base import Template

    assert train.CatalogGRPO
    assert Template.prepare_generate_kwargs._open_audio_llm_patched
    assert GRPOTrainer._log_rollout._open_audio_llm_patched


def test_grpo_prepares_catalog_once_during_model_load(monkeypatch):
    from open_audio_llm.integrations.ms_swift import train

    ready, loading = Event(), Event()
    datasets = (object(), None)

    def prepare(pipeline):
        assert not ready.is_set()
        ready.set()
        assert loading.wait(5)
        return datasets

    def load(pipeline):
        assert ready.wait(5)
        loading.set()

    monkeypatch.setenv("OAL_PARALLEL_STARTUP", "1")
    monkeypatch.setattr(train.CatalogTrainingMixin, "_prepare_dataset", prepare)
    monkeypatch.setattr(train.SwiftRLHF, "_prepare_model_tokenizer", load)
    pipeline = object.__new__(train.CatalogGRPO)
    pipeline._prepare_model_tokenizer()
    assert pipeline._prepare_dataset() is datasets
    assert not hasattr(pipeline, "_prepared_catalog")


@pytest.mark.parametrize("parallel", [False, True])
def test_grpo_catalog_failure_propagates(monkeypatch, parallel):
    from open_audio_llm.integrations.ms_swift import train

    def fail(pipeline):
        raise ValueError("invalid catalog")

    monkeypatch.setenv("OAL_PARALLEL_STARTUP", str(int(parallel)))
    monkeypatch.setattr(train.CatalogTrainingMixin, "_prepare_dataset", fail)
    monkeypatch.setattr(train.SwiftRLHF, "_prepare_model_tokenizer", lambda pipeline: None)
    pipeline = object.__new__(train.CatalogGRPO)
    if not parallel:
        pipeline._prepare_model_tokenizer()
    with pytest.raises(ValueError, match="invalid catalog"):
        if parallel:
            pipeline._prepare_model_tokenizer()
        else:
            pipeline._prepare_dataset()
    assert not hasattr(pipeline, "_prepared_catalog")
