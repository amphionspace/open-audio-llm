import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from open_audio_llm import AudioLLMForConditionalGeneration
from open_audio_llm.constants import SPECIAL_TOKENS
from open_audio_llm.integrations.hf.convert_legacy_checkpoint import (
    build_parser,
    convert_checkpoint,
)


@pytest.mark.parametrize("vocab_size, tied", [(8, False), (8, True), (16, False)])
def test_conversion_preserves_text_rows_and_embeds_added_audio_tokens(
    tmp_path, vocab_size, tied
):
    source = tmp_path / "base"
    output = tmp_path / "converted"
    tokens = ["[UNK]", "[PAD]", "[EOS]", "a", "b", "c", "d", "e"]
    vocab = {token: index for index, token in enumerate(tokens)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
    )
    tokenizer.save_pretrained(source)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, tie_word_embeddings=tied, eos_token_id=2, pad_token_id=1,
    ))
    base.save_pretrained(source)
    args = build_parser().parse_args([
        "--llm-path", str(source), "--output-dir", str(output),
        "--audio-tower-type", "identity", "--audio-input-dim", "4", "--audio-output-dim", "4",
    ])
    convert_checkpoint(args)
    converted = AudioLLMForConditionalGeneration.from_pretrained(output)
    tokenizer = AutoTokenizer.from_pretrained(output)
    ids = tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS)
    assert ids == list(range(len(tokens), len(tokens) + len(SPECIAL_TOKENS)))
    assert converted.config.default_speech_token_id == ids[0]
    assert converted.get_input_embeddings()(torch.tensor(ids)).shape == (len(ids), 16)
    size = max(vocab_size, len(tokenizer))
    assert converted.config.text_config.vocab_size == size
    inputs = converted.get_input_embeddings().weight
    outputs = converted.get_output_embeddings().weight
    assert (inputs.data_ptr() == outputs.data_ptr()) == tied
    for original, restored in (
        (base.get_input_embeddings(), converted.get_input_embeddings()),
        (base.get_output_embeddings(), converted.get_output_embeddings()),
    ):
        assert restored.weight.shape == (size, 16)
        torch.testing.assert_close(restored.weight[:vocab_size], original.weight)
