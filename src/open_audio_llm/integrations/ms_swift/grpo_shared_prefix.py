"""Score a GRPO micro-batch as one sequence: the shared prompt once, then every completion.

A micro-batch holds the generations of one prompt: the same audio and prompt tokens, then ~18 completion
tokens each. ms-swift scores every row separately, so the audio encoder, the ~200-300 prompt positions and
the LM head run once per generation, in the old-policy, reference and training forwards and in backward.
Here the rows become ``prompt + completion_1 + ... + completion_n`` with a mask that lets each completion
see the prompt and its own earlier tokens only, and position ids that restart after the prompt for every
completion. Each completion then sees exactly what it saw alone, so the log-probabilities are the same
function of the weights (up to kernel rounding), and backward sums the prompt's gradient over completions.

With one optimizer step per generation, the old-policy forward of ms-swift 4.5.3 recomputes what the
training forward already yields (``old = logps.detach()`` when it is missing), so it is skipped.

Rows that do not share a prompt, audio and per-row extras fall back to ms-swift's path.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from itertools import chain

import torch
from trl.trainer.utils import selective_log_softmax

from .activation_checkpointing import skip_layer_recomputation

# Model inputs that are one per row and must agree across the packed rows.
_PER_ROW = ("input_features", "feature_attention_mask", "enroll_n_frames", "catalog_task")
_AUDIO_MODULES = ("audio_tower", "multi_modal_projector")


def _audio_state(policy, reference):
    return tuple((id(value), value._version, value.requires_grad, value.device, value.dtype)
                 for model in (policy, reference) for name in _AUDIO_MODULES
                 for module in (getattr(model.model, name),) for value in chain(module.parameters(), module.buffers()))


def _native_asr(model):
    return (type(model).__module__ == "transformers.models.qwen3_asr.modeling_qwen3_asr"
            and type(model).__name__ == "Qwen3ASRForConditionalGeneration")


def _matching_audio(policy, reference):
    """Check both frozen paths after checkpoint loading and device placement."""
    if not _native_asr(policy) or type(policy) is not type(reference):
        return False
    config = policy.model.audio_tower.config
    other = reference.model.audio_tower.config
    if (config.to_dict() != other.to_dict() or config._attn_implementation != other._attn_implementation
            or any(getattr(config, key, 0) for key in ("dropout", "attention_dropout", "activation_dropout"))):
        return False
    for name in _AUDIO_MODULES:
        left, right = getattr(policy.model, name), getattr(reference.model, name)
        if type(left) is not type(right):
            return False
        student = dict(left.named_parameters()) | dict(left.named_buffers())
        teacher = dict(right.named_parameters()) | dict(right.named_buffers())
        if student.keys() != teacher.keys() or any(
            value.requires_grad or teacher[key].requires_grad or value.device != teacher[key].device
            or value.dtype != teacher[key].dtype or not torch.equal(value, teacher[key])
            for key, value in student.items()
        ):
            return False
    return True


def _audio_hook(trainer, model, inputs, batch, state):
    """Keep reference projections on their GRPO micro-batch until the policy consumes them."""
    features = inputs.get("input_features")
    mask = inputs.get("input_features_mask")
    if (features is None or mask is None or features.requires_grad or features.is_inference() or mask.is_inference()
            or set(inputs) - {"input_ids", "attention_mask", "input_features", "input_features_mask",
                              "use_cache", "logits_to_keep"}):
        return nullcontext()
    versions = features._version, mask._version
    if model is trainer.ref_model and not torch.is_grad_enabled():
        def capture(module, args, output):
            batch._reference_audio = features, mask, versions, output.detach()

        return model.model.multi_modal_projector.register_forward_hook(capture)
    cached = getattr(batch, "_reference_audio", None)
    if cached is None or getattr(model, "module", model) is not trainer.model or not torch.is_grad_enabled():
        return nullcontext()
    del batch._reference_audio
    if (features is not cached[0] or mask is not cached[1] or versions != cached[2]
            or state != _audio_state(trainer.model, trainer.ref_model)):
        return nullcontext()

    def inject(module, args, kwargs):
        audio = cached[3]
        ids = kwargs["input_ids"]
        embeds = module.get_input_embeddings()(ids)
        placeholders = module.get_placeholder_mask(ids, inputs_embeds=embeds, audio_features=audio)
        kwargs.update(input_features=None, input_features_mask=None,
                      inputs_embeds=embeds.masked_scatter(placeholders, audio.to(embeds)))
        trainer._metrics["train"]["efficient_logps/shared_audio"].append(1.0)
        return args, kwargs

    return trainer.model.model.register_forward_pre_hook(inject, with_kwargs=True)


def _supports_completion_logits(trainer, model, inputs):
    base = getattr(model, "module", model)
    if _native_asr(base):
        return not trainer.args.deepspeed and "input_features_mask" in inputs
    if (type(base).__module__ != "qwen_asr.core.transformers_backend.modeling_qwen3_asr"
            or type(base).__name__ != "Qwen3ASRForConditionalGeneration" or "feature_attention_mask" not in inputs):
        return False
    if not trainer.args.deepspeed:
        return True
    plugin = getattr(trainer.accelerator.state, "deepspeed_plugin", None)
    return getattr(plugin, "zero_stage", None) == 1


def _retain_decoder_activations(model, padded_tokens, budget):
    """Temporarily skip recomputation for a suffix of the legacy ASR policy's text layers."""
    base = getattr(model, "module", model)
    thinker = getattr(base, "thinker", None)
    layers = getattr(getattr(thinker, "model", None), "layers", ())
    count = min(len(layers), budget // padded_tokens) if padded_tokens else 0
    if count <= 0 or not torch.is_grad_enabled() or not base.training:
        return nullcontext(0)
    return skip_layer_recomputation(list(layers)[-count:])


def _completion_logps(model, inputs, mask, temperature, entropy_fn=None):
    """Project only the hidden states predicting supervised tokens, in ms-swift mask order."""
    width = mask.shape[1]
    rows, columns = mask.nonzero(as_tuple=True)
    if not len(rows) or width >= inputs["input_ids"].shape[1]:
        return None

    def select(module, args):
        hidden = args[0][:, -(width + 1):-1]
        return (hidden[rows, columns].unsqueeze(0),)

    base = getattr(model, "module", model)
    decoder = getattr(base, "thinker", base)
    kwargs = dict(inputs, use_cache=False)
    if decoder is base:
        kwargs["logits_to_keep"] = width + 1
    with decoder.lm_head.register_forward_pre_hook(select):
        logits = model(**kwargs).logits
    logits.div_(temperature)
    tokens = inputs["input_ids"][:, -width:][rows, columns]

    def restore(values):
        return values.new_zeros(mask.shape).index_put((rows, columns), values.flatten())

    logps = selective_log_softmax(logits, tokens.unsqueeze(0))
    return restore(logps), restore(entropy_fn(logits)) if entropy_fn else None


def pack_shared_prefix(model_inputs: dict, logits_to_keep: int, dtype: torch.dtype):
    """Packed inputs and the logit row that predicts each completion token, or None to fall back."""
    ids, mask = model_inputs["input_ids"], model_inputs.get("attention_mask")
    # ms-swift writes use_cache / logits_to_keep into the shared dict on its own forwards.
    if mask is None or mask.dim() != 2 or set(model_inputs) - {"input_ids", "attention_mask", "use_cache",
                                                               "logits_to_keep", *_PER_ROW}:
        return None
    rows, length = ids.shape
    prompt = length - logits_to_keep
    if rows < 2 or prompt <= 0 or not bool(mask[:, :prompt].all()):
        return None
    if not torch.equal(ids[:, :prompt], ids[:1, :prompt].expand(rows, -1)):
        return None
    tail = mask[:, prompt:]
    lens = tail.sum(1)
    columns = torch.arange(tail.shape[1], device=tail.device)
    if not torch.equal(tail.bool(), columns[None] < lens[:, None]):
        return None  # completions are not right-padded runs
    packed = {}
    for key in _PER_ROW:
        value = model_inputs.get(key)
        if value is None:
            continue
        if value.shape[0] != rows or not torch.equal(value, value[:1].expand_as(value)):
            return None
        packed[key] = value[:1]
    device = ids.device
    lens_list = lens.tolist()
    starts = torch.tensor([0, *lens_list[:-1]], device=device).cumsum(0) + prompt
    tokens = torch.cat([ids[row, prompt:prompt + n] for row, n in enumerate(lens_list)])
    total = prompt + len(tokens)
    segment = torch.cat([torch.zeros(prompt, dtype=torch.long, device=device),
                         torch.repeat_interleave(torch.arange(1, rows + 1, device=device), lens)])
    position = torch.cat([torch.arange(prompt, device=device),
                          *(torch.arange(prompt, prompt + n, device=device) for n in lens_list)])
    order = torch.arange(total, device=device)
    allowed = (order[None, :] <= order[:, None]) & ((segment[None, :] == 0) | (segment[None, :] == segment[:, None]))
    attention = torch.zeros(1, 1, total, total, dtype=dtype, device=device)
    attention.masked_fill_(~allowed, torch.finfo(dtype).min)
    # Token j of a completion is predicted at the prompt's last position (j = 0) or at its own token j - 1.
    within = torch.cat([torch.arange(n, device=device) for n in lens_list])
    start = torch.repeat_interleave(starts, lens)
    predictor = torch.where(within == 0, torch.full_like(within, prompt - 1), start + within - 1)
    packed.update(input_ids=torch.cat([ids[0, :prompt], tokens])[None], attention_mask=attention,
                  position_ids=position[None])
    return packed, predictor, tokens, lens


def shared_prefix_logps(model, packed, predictor, tokens, lens, logits_to_keep, temperature,
                        compute_entropy=False, entropy_fn=None):
    """Per-token log-probabilities [rows, logits_to_keep] (zeros past each completion), as ms-swift returns."""
    logits = model(**packed, use_cache=False).logits[0].index_select(0, predictor)
    logits = logits / temperature
    flat = selective_log_softmax(logits, tokens)
    rows = len(lens)
    out = flat.new_zeros(rows, logits_to_keep)
    column = torch.cat([torch.arange(n, device=flat.device) for n in lens.tolist()])
    row = torch.repeat_interleave(torch.arange(rows, device=flat.device), lens)
    out = out.index_put((row, column), flat)
    entropies = None
    if compute_entropy:
        entropies = flat.new_zeros(rows, logits_to_keep).index_put((row, column), entropy_fn(logits))
    return out, entropies


def install_efficient_logps(trainer) -> None:
    """Shared-prefix scoring and no redundant old-policy forward (env GRPO_EFFICIENT_LOGPS=1).

    GRPO_EFFICIENT_LOGPS_VERIFY=N also runs ms-swift's own path for the first N gradient-free packed
    forwards and logs the difference as ``efficient_logps/max_abs_diff`` and ``mean_abs_diff``, next to
    ``noise_*``: the same ms-swift path run one row at a time against the whole batch.
    """
    original_local = trainer._get_logps_via_local_forward
    original_logps = trainer._get_per_token_logps_and_entropies
    verify = [int(os.environ.get("GRPO_EFFICIENT_LOGPS_VERIFY", "0"))]
    audio_state = None
    completion_logits = os.environ.get("GRPO_COMPLETION_LOGITS") == "1"
    activation_budget = int(os.environ.get("GRPO_ACTIVATION_TOKEN_LAYERS", "0"))
    if activation_budget < 0 or (activation_budget and not completion_logits):
        raise ValueError("GRPO_ACTIVATION_TOKEN_LAYERS must be non-negative and requires GRPO_COMPLETION_LOGITS=1")

    def log(name, value):
        trainer._metrics["train"][f"efficient_logps/{name}"].append(value)
    try:
        from trl.trainer.utils import entropy_from_logits
    except ImportError:  # pragma: no cover - older trl
        from swift.rlhf_trainers.utils import entropy_from_logits

    def per_token_logps(model, model_inputs, grpo_batch, compute_entropy=False, origin_data=None):
        nonlocal audio_state
        on_policy = not trainer.old_policy() and not getattr(trainer, "kl_in_reward", False)
        if (on_policy and model is trainer.model and trainer.ref_model is not None
                and not torch.is_grad_enabled() and trainer.model.training):
            log("old_policy_forward_skipped", 1.0)
            return None, None
        context = nullcontext()
        if on_policy and trainer.model.training and "input_features_mask" in model_inputs:
            if audio_state is None:
                audio_state = ()
                if (not trainer.dynamic_num_samples and trainer.template.sequence_parallel_size == 1
                        and not trainer.args.deepspeed and not trainer.args.sync_ref_model
                        and not getattr(trainer, "is_fsdp_enabled", False)
                        and _matching_audio(trainer.model, trainer.ref_model)):
                    audio_state = _audio_state(trainer.model, trainer.ref_model)
            if audio_state:
                context = _audio_hook(trainer, model, model_inputs, grpo_batch, audio_state)
        with context:
            if (completion_logits and on_policy and trainer.model.training and not trainer.dynamic_num_samples
                    and not trainer.template.padding_free and trainer.template.sequence_parallel_size == 1
                    and not getattr(trainer, "is_fsdp_enabled", False)
                    and _supports_completion_logits(trainer, model, model_inputs)):
                retention = (_retain_decoder_activations(model, model_inputs["input_ids"].numel(), activation_budget)
                             if activation_budget else nullcontext(0))
                with retention as retained:
                    result = _completion_logps(model, model_inputs, grpo_batch.completion_mask, trainer.temperature,
                                               entropy_from_logits if compute_entropy else None)
                if result is not None:
                    if activation_budget and torch.is_grad_enabled():
                        log("retained_layers", float(retained))
                    log("completion_logits", 1.0)
                    return result
            return original_logps(model, model_inputs, grpo_batch, compute_entropy=compute_entropy,
                                  origin_data=origin_data)

    def local_forward(model, model_inputs, logits_to_keep, input_ids, compute_entropy=False):
        dtype = next(model.parameters()).dtype
        packed = pack_shared_prefix(model_inputs, logits_to_keep, dtype)
        if packed is None:
            log("packed", 0.0)
            return original_local(model, model_inputs, logits_to_keep, input_ids, compute_entropy=compute_entropy)
        log("packed", 1.0)
        logps, entropies = shared_prefix_logps(model, *packed, logits_to_keep, trainer.temperature,
                                               compute_entropy, entropy_from_logits)
        if verify[0] > 0 and not torch.is_grad_enabled():
            verify[0] -= 1
            reference, _ = original_local(model, dict(model_inputs), logits_to_keep, input_ids)
            # Noise floor: the same ms-swift path one row at a time differs from the whole batch by BF16
            # kernel and padding choices alone.
            single = torch.cat([
                original_local(model, {k: v[row:row + 1] if torch.is_tensor(v) and v.dim() else v
                                       for k, v in model_inputs.items()},
                               logits_to_keep, input_ids[row:row + 1])[0]
                for row in range(len(input_ids))])
            tail = model_inputs["attention_mask"][:, -logits_to_keep:].bool()
            diff = (logps - reference).abs()[tail]
            noise = (single - reference).abs()[tail]
            log("max_abs_diff", diff.max().item())
            log("mean_abs_diff", diff.mean().item())
            log("noise_max_abs_diff", noise.max().item())
            log("noise_mean_abs_diff", noise.mean().item())
        return logps, entropies

    trainer._get_per_token_logps_and_entropies = per_token_logps
    trainer._get_logps_via_local_forward = local_forward
