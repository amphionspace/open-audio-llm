"""Align exported language model weights with the audio tokenizer."""

import torch


def align_vocabulary(model, weights, tokenizer_size):
    embeddings = model.get_input_embeddings()
    head = model.get_output_embeddings()
    names = {module: f"language_model.{name}" for name, module in model.named_modules()}
    input_key = f"{names[embeddings]}.weight"
    output_key = f"{names[head]}.weight"
    bias_key = f"{names[head]}.bias"
    if (
        input_key in weights and output_key in weights and input_key != output_key
        and weights[input_key].data_ptr() == weights[output_key].data_ptr()
    ):
        del weights[output_key]
    keys = [key for key in (input_key, output_key, bias_key) if key in weights]
    size = max(model.config.vocab_size, tokenizer_size, *(weights[key].shape[0] for key in keys))
    for key in keys:
        tensor = weights[key]
        missing = size - tensor.shape[0]
        if missing:
            weights[key] = torch.cat((tensor, tensor.new_zeros(missing, *tensor.shape[1:])))
    return size
