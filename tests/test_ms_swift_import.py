import subprocess
import sys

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
