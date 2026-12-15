from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from open_audio_llm.integrations.ms_swift.grpo_contrast import (
    contrast_indices,
    install_presence_contrast,
    presence_directions,
)

EMPTY = "language None<asr_text>"
SPEECH = "language Chinese<asr_text>你好"


@pytest.mark.parametrize("speech", ["language Arabic<asr_text>مرحبا", "language Russian<asr_text>Привет"])
def test_multilingual_speech_is_distinct_from_silence(speech):
    outputs = [speech, speech, EMPTY, EMPTY, speech, EMPTY]
    solutions = [EMPTY, EMPTY, speech, speech, speech, speech]
    assert contrast_indices(outputs, solutions, 2) == [1, 3]


def test_only_groups_that_all_decide_wrongly_get_a_contrast():
    outputs = [
        SPEECH, SPEECH,  # target absent, both write: wrong
        EMPTY, SPEECH,  # target absent, one right: on-policy
        EMPTY, EMPTY,  # speech, both empty: wrong
        SPEECH, EMPTY,  # speech, one right: on-policy
        SPEECH, SPEECH,  # speech, both write, even with different errors: on-policy
        EMPTY, EMPTY,  # target absent, both right: on-policy
    ]
    solutions = [EMPTY] * 4 + [SPEECH] * 6 + [EMPTY] * 2
    assert contrast_indices(outputs, solutions, 2) == [1, 5]


def test_a_mixed_group_means_the_rollout_order_is_not_what_grpo_assumes():
    with pytest.raises(ValueError, match="mixes prompts"):
        contrast_indices([EMPTY, EMPTY], [EMPTY, SPEECH], 2)


def sample(content, ids, finish="stop"):
    return SimpleNamespace(
        messages=[{"role": "user", "content": "<audio>"}, {"role": "assistant", "content": content}],
        response_token_ids=ids, rollout_logprobs=[[-0.1]], finish_reason=finish, extra={"solution": EMPTY},
    )


def contrast_trainer(samples, rank=0):
    trainer = SimpleNamespace(
        args=SimpleNamespace(per_device_train_batch_size=len(samples), steps_per_generation=1),
        accelerator=SimpleNamespace(process_index=rank), model=SimpleNamespace(training=True),
        template=SimpleNamespace(tokenizer=SimpleNamespace(all_special_ids=[99], encode=Mock(return_value=[1, 2]))),
        num_generations=2, _metrics={"train": defaultdict(list)}, _rollout_samples=lambda inputs: samples,
    )
    install_presence_contrast(trainer)
    return trainer


def test_the_reference_ends_like_a_finished_generation_of_its_group():
    group = [sample(SPEECH, [5, 6, 99]), sample(SPEECH, [7, 8], "length")]
    trainer = contrast_trainer(group)
    with patch("accelerate.utils.gather_object") as gather:
        trainer._rollout_samples([])
        gather.assert_not_called()
    assert trainer._metrics["train"]["presence_contrast/groups"] == [1]
    assert group[1].response_token_ids == [1, 2, 99]
    assert group[1].messages[-1] == {"role": "assistant", "content": EMPTY}
    assert group[1].finish_reason == "stop"
    assert group[0].response_token_ids == [5, 6, 99]


def test_no_replacement_when_no_generation_finished():
    group = [sample(SPEECH, [5], "length"), sample(SPEECH, [6], "length")]
    trainer = contrast_trainer(group)
    trainer._rollout_samples([])
    assert trainer._metrics["train"]["presence_contrast/groups"] == [0]
    assert group[1].response_token_ids == [6]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("first_output, replaced", [(SPEECH, True), (EMPTY, False)])
def test_split_group_uses_the_remote_stop_token_and_rewrites_only_the_owner(rank, first_output, replaced):
    shards = [([first_output], [EMPTY], [99]), ([SPEECH], [EMPTY], [None])]
    local = sample(first_output, [5, 99]) if rank == 0 else sample(SPEECH, [6], "length")
    trainer = contrast_trainer([local], rank)
    with patch("accelerate.utils.gather_object", return_value=shards) as gather:
        assert trainer._rollout_samples([]) == [local]
        gather.assert_called_once_with([shards[rank]])
    assert trainer._metrics["train"]["presence_contrast/groups"] == [int(replaced)]
    assert trainer._metrics["train"]["presence_direction/toward_empty"] == [1]
    if rank == 1 and replaced:
        trainer.template.tokenizer.encode.assert_called_once_with(EMPTY, add_special_tokens=False)
        assert local.response_token_ids == [1, 2, 99]
        assert local.rollout_logprobs == []
    else:
        trainer.template.tokenizer.encode.assert_not_called()
        assert local.rollout_logprobs == [[-0.1]]


def test_presence_directions_count_only_groups_that_disagree_on_writing():
    outputs = [
        SPEECH, EMPTY,  # target absent, mixed: pushed toward empty output
        SPEECH, SPEECH,  # target absent, all write: no presence signal among the samples
        EMPTY, SPEECH,  # speech, mixed: pushed toward writing
        SPEECH, "language Chinese<asr_text>您好",  # speech, all write: accuracy only
    ]
    solutions = [EMPTY] * 4 + [SPEECH] * 4
    assert presence_directions(outputs, solutions, 2) == (1, 1)
