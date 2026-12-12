"""Give GRPO groups that all make the wrong presence decision something to learn from.

GRPO z-scores rewards inside each group of generations. When every sample of a target-free prompt
writes text, or every sample of a speech prompt writes nothing, the rewards tie, the advantages are
all zero and the worst behaviour gets no policy gradient. In such a group the last sample is replaced
by the reference before scoring, so the group holds one right decision to reinforce and the rest to
push down. Groups with any correct decision stay on-policy.
"""

from __future__ import annotations

from typing import Callable

from .rewards import qwen3_asr


def contrast_indices(outputs: list[str], solutions: list[str], group_size: int) -> list[int]:
    """Index of the sample to replace in each group whose outputs all decide presence wrongly."""
    if group_size < 2 or len(outputs) != len(solutions) or len(outputs) % group_size:
        raise ValueError(f"{len(outputs)} outputs and {len(solutions)} solutions in groups of {group_size}")
    indices = []
    for start in range(0, len(outputs), group_size):
        group = range(start, start + group_size)
        if len({solutions[i] for i in group}) != 1:
            raise ValueError(f"Group at {start} mixes prompts: GRPO rollouts must keep generations together")
        speech = bool(qwen3_asr.units(qwen3_asr.transcript(solutions[start])))
        if all(bool(qwen3_asr.units(qwen3_asr.transcript(outputs[i]))) != speech for i in group):
            indices.append(group[-1])
    return indices


def presence_directions(outputs: list[str], solutions: list[str], group_size: int) -> tuple[int, int]:
    """Groups whose samples disagree on writing text: (pushed toward empty output, pushed toward writing).

    Only these groups move the presence decision; z-scored advantages give each about the same weight, so the
    two counts show which way the step leans (round 5 leaned toward empty output 3.7 : 1 in plain ASR).
    """
    toward_empty = toward_speaking = 0
    for start in range(0, len(outputs), group_size):
        writes = {bool(qwen3_asr.units(qwen3_asr.transcript(o))) for o in outputs[start:start + group_size]}
        if len(writes) == 2:
            if qwen3_asr.units(qwen3_asr.transcript(solutions[start])):
                toward_speaking += 1
            else:
                toward_empty += 1
    return toward_empty, toward_speaking


def replace_with_reference(sample, end: int, encode: Callable[[str], list[int]], special_ids) -> None:
    """Rewrite ``sample`` as the reference, ending like a finished generation of its group."""
    solution = sample.extra["solution"]
    sample.response_token_ids = encode(solution) + ([end] if end in special_ids else [])
    sample.rollout_logprobs = []
    sample.finish_reason = "stop"
    sample.messages = [*sample.messages[:-1], {"role": "assistant", "content": solution}]


def install_presence_contrast(trainer) -> None:
    rollout = trainer._rollout_samples
    tokenizer = trainer.template.tokenizer
    special_ids = set(tokenizer.all_special_ids)
    size = trainer.num_generations
    per_rank = trainer.args.per_device_train_batch_size * trainer.args.steps_per_generation

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    def rollout_with_contrast(inputs):
        samples = rollout(inputs)
        if not trainer.model.training:
            return samples
        outputs = [sample.messages[-1]["content"] for sample in samples]
        solutions = [sample.extra["solution"] for sample in samples]
        ends = [sample.response_token_ids[-1] if sample.finish_reason == "stop" and sample.response_token_ids else None
                for sample in samples]
        offset = 0
        if per_rank % size:
            from accelerate.utils import gather_object

            # GRPO shards the repeated prompts in rank order. Exchange no audio or full token sequences.
            shards = gather_object([(outputs, solutions, ends)])
            offset = sum(len(shard[0]) for shard in shards[:trainer.accelerator.process_index])
            outputs, solutions, ends = ([value for part in column for value in part] for column in zip(*shards))
        replaced = 0
        for index in contrast_indices(outputs, solutions, size):
            end = next((token for token in ends[index - size + 1:index + 1] if token is not None), None)
            if end is None:
                continue
            if offset <= index < offset + len(samples):
                replace_with_reference(samples[index - offset], end, encode, special_ids)
            outputs[index] = solutions[index]
            replaced += 1
        trainer._metrics["train"]["presence_contrast/groups"].append(replaced)
        toward_empty, toward_speaking = presence_directions(outputs, solutions, size)
        trainer._metrics["train"]["presence_direction/toward_empty"].append(toward_empty)
        trainer._metrics["train"]["presence_direction/toward_speaking"].append(toward_speaking)
        return samples

    trainer._rollout_samples = rollout_with_contrast
