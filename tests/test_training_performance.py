from types import SimpleNamespace

import torch

from open_audio_llm.integrations.ms_swift.performance import (
    PerformanceCallback, PerformanceCollator, TrainingProgressCallback, install_performance_logging,
)


def test_acp_progress_tracks_completed_updates_only_in_current_session(tmp_path):
    from open_audio_llm.cluster import training_progress

    directory = tmp_path / 'logs'
    directory.mkdir()
    (tmp_path / 'status.json').write_text('{"started": "now"}')
    state = SimpleNamespace(global_step=0)
    TrainingProgressCallback(directory, 'previous').on_train_end(
        SimpleNamespace(process_index=1, world_size=2), state, None)
    assert training_progress(tmp_path) is None
    callback = TrainingProgressCallback(directory, 'now')
    args = SimpleNamespace(process_index=0, world_size=2)
    callback.on_train_begin(args, state, None)
    state.global_step = 1
    callback.on_step_end(args, state, None)
    progress = training_progress(tmp_path)
    assert progress['missing_ranks'] == [1]
    assert progress['ranks'][0]['step'] == 1
    state.global_step = 2
    callback.on_train_end(args, state, None)
    assert training_progress(tmp_path)['ranks'][0]['phase'] == 'finished'


def test_gpu_monitor_uses_one_file_per_node(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import shutil
    import subprocess

    monitor = Mock()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(shutil, 'which', lambda binary: binary)
    monkeypatch.setattr(subprocess, 'Popen', monitor)
    for rank in range(4):
        args = SimpleNamespace(process_index=rank, output_dir=str(tmp_path))
        state = SimpleNamespace(global_step=0, is_local_process_zero=rank % 2 == 0, is_world_process_zero=rank == 0)
        callback = PerformanceCallback(None)
        callback.on_train_begin(args, state, None)
        callback.close()
    assert monitor.call_count == 2
    assert {path.name for path in tmp_path.glob('*.csv')} == {'gpu.csv', 'gpu-rank2.csv'}


def test_collator_counts_actual_samples_and_strips_metadata():
    def collate(rows):
        assert all('_performance' not in row for row in rows)
        return {'attention_mask': torch.tensor([[1, 1, 0], [1, 1, 1]]),
                'labels': torch.tensor([[-100, 2, -100], [-100, 2, 3]])}
    rows = [{'input_ids': [1, 2], '_performance': {
        'dataset_id': 'speech', 'audio_seconds': d, 'decode_s': .01,
        'wave_augment_s': .02, 'encode_s': .03, 'prepare_s': .07,
    }} for d in (1.0, 2.0)]
    rows[0]['_performance'].update(enrollment_slots=1, enrollment_guard=1)
    result = PerformanceCollator(collate)(rows)
    meta = result['_performance']
    assert meta['enrollment_source/speech/slots'] == meta['enrollment_source/speech/guard'] == 1
    assert meta['samples'] == 2 and meta['audio_seconds'] == 3
    assert meta['tokens'] == 5 and meta['tokens_capacity'] == 6
    assert meta['supervised_tokens'] == 3 and meta['sources'] == {'speech': 2}
    assert '_performance' in rows[0]


def test_metrics_do_not_reach_model_or_change_training_output(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    seen = []
    def step(model, inputs, *args, **kwargs):
        seen.append(inputs)
        return torch.tensor(2.)
    trainer = SimpleNamespace(training_step=step, get_batch_samples=lambda: 'batch',
                              add_callback=lambda c: None)
    callback = install_performance_logging(trainer)
    assert trainer.get_batch_samples() == 'batch'
    result = trainer.training_step(None, {'labels': [1], '_performance': {
        'samples': 2, 'audio_seconds': 3., 'sources': {'speech': 2}}})
    assert result.item() == 2 and seen == [{'labels': [1]}]
    assert callback.totals['samples'] == 2
    assert callback.sources == {'speech': 2}


def test_native_audio_gradient_hook_uses_real_convolution():
    import pytest
    pytest.importorskip('qwen_asr')
    from open_audio_llm.integrations.ms_swift.register_qwen3_asr import Qwen3ASRLoader
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoder
    Qwen3ASRLoader._import_qwen_asr()
    tower = Qwen3ASRAudioEncoder.__new__(Qwen3ASRAudioEncoder)
    torch.nn.Module.__init__(tower)
    tower.conv2d1 = torch.nn.Conv2d(1, 2, 3)
    tower.requires_grad_(False)
    tower.disable_input_require_grads()
    assert tower.get_input_embeddings() is tower.conv2d1
    tower.enable_input_require_grads()
    assert tower.conv2d1(torch.ones(1, 1, 5, 5)).requires_grad
    tower.disable_input_require_grads()
    tower.disable_input_require_grads()
    assert not tower.conv2d1(torch.ones(1, 1, 5, 5)).requires_grad
    replacement = torch.nn.Conv2d(1, 3, 3)
    tower.set_input_embeddings(replacement)
    assert tower.get_input_embeddings() is replacement


def test_top_level_forward_lists_position_ids_for_swift_pre_forward_hook():
    import inspect
    import pytest
    pytest.importorskip('qwen_asr')
    from open_audio_llm.integrations.ms_swift.register_qwen3_asr import Qwen3ASRLoader
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
    Qwen3ASRLoader._import_qwen_asr()
    # Template.pre_forward_hook pops position_ids unless the base model's forward names it.
    assert 'position_ids' in inspect.signature(Qwen3ASRForConditionalGeneration.forward).parameters


def test_torch_profile_window_covers_exactly_the_requested_updates(monkeypatch, tmp_path):
    from open_audio_llm.integrations.ms_swift.performance import TorchProfileCallback

    log = []

    class Profiler:
        def __init__(self, activities):
            assert activities == [torch.profiler.ProfilerActivity.CUDA]
        def start(self):
            log.append(('start', state.global_step + 1))
        def stop(self):
            log.append(('stop', state.global_step))
        def export_chrome_trace(self, path):
            log.append(('export', path))

    monkeypatch.setattr(torch.profiler, 'profile', Profiler)
    args = SimpleNamespace(output_dir=str(tmp_path), process_index=3)
    state = SimpleNamespace(global_step=0)
    callback = TorchProfileCallback(3, 4)
    for _ in range(6):
        callback.on_step_begin(args, state, None)
        state.global_step += 1
        callback.on_step_end(args, state, None)
    callback.on_train_end(args, state, None)
    assert log == [('start', 3), ('stop', 4), ('export', str(tmp_path / 'torch-profile-rank3.json.gz'))]
