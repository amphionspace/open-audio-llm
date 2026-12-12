# Compatibility Matrix

| Area | Default | Optional / Legacy |
| --- | --- | --- |
| Python | 3.10+ | 3.11 recommended for ms-swift |
| Model API | Hugging Face `PreTrainedModel` | legacy `.pt` conversion |
| LLM | `AutoModelForCausalLM` with `inputs_embeds` | unsupported LMs need adapters |
| Audio encoders | Qwen3-ASR, Qwen3-Omni adapters | Zipformer legacy adapter |
| Training | ms-swift SFT/GRPO | legacy `src/train.py` during migration |
| Serving | vLLM 0.32.0 (CUDA 12.9), including GRPO rollout | HF `generate` is a separate backend; see [training environment limits](../get-started/installation.md) |
| k2 | not required | legacy Zipformer training only |
