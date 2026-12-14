import io

import numpy as np
import soundfile as sf

from open_audio_llm.duplex.align import FRAME_SAMPLES, REPLY_HEADER, AlignmentDataset, frame_budget
from open_audio_llm.duplex.sequence import IGNORE

PAD, START, END = 0, 1, 2


class CharTokenizer:
    """One id per character after the three control ids; control strings map to themselves."""

    controls = {"<|im_start|>": START, "<|im_end|>": END}

    def encode(self, text, add_special_tokens=False):
        ids = []
        while text:
            for name, value in self.controls.items():
                if text.startswith(name):
                    ids.append(value)
                    text = text[len(name):]
                    break
            else:
                ids.append(3 + ord(text[0]) % 1000)
                text = text[1:]
        return ids


def wav_bytes(samples):
    buffer = io.BytesIO()
    sf.write(buffer, samples, 16000, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def test_alignment_sample_listens_then_answers():
    frames = 5
    wave = np.random.default_rng(0).standard_normal(frames * FRAME_SAMPLES + 300).astype(np.float32) * 0.1
    source = [{"messages": [{"role": "user", "content": "Transcribe:<audio>"},
                            {"role": "assistant", "content": "ab"}],
               "audios": [wav_bytes(wave)]}]
    tokenizer = CharTokenizer()
    item = AlignmentDataset(source, tokenizer, pad_id=PAD, turn_start_id=START, turn_end_id=END,
                            frames=[frames])[0]
    header = tokenizer.encode(REPLY_HEADER)
    prompt = len(tokenizer.encode("<|im_start|>system\nTranscribe:<|im_end|>"))
    slots = item["frame_slots"].tolist()
    assert slots == list(range(prompt, prompt + frames))
    assert item["closed"][slots].all() and int(item["closed"].sum()) == frames
    # frames read padding; the first out slot reads <|im_start|>, written by the last frame
    assert item["input_ids"][slots].tolist() == [PAD] * frames
    assert item["input_ids"][prompt + frames].item() == START
    supervised = (item["labels"] != IGNORE).nonzero().flatten().tolist()
    first_answer = prompt + frames + len(header)
    assert supervised == [first_answer, first_answer + 1, first_answer + 2]
    assert item["labels"][supervised].tolist() == tokenizer.encode("ab") + [END]
    assert (item["yield_targets"] == -1).all() and not item["writing"].any()
    assert item["input_features"].shape[0] == frames * 8


def test_frame_budget_takes_slowest_cost_and_checks_fastest_length():
    rate, factors = 16000, (0.9, 1.0, 1.1)
    cost = lambda raw: raw / 0.9 + 1 / rate  # what the Catalog record index stores
    budget, short = frame_budget([cost(8.0), cost(0.085), cost(0.1)], rate, factors)
    assert budget[0] == 112  # 8 s slowed to 0.9 is 111.1 frames; not stretched twice
    assert short.tolist() == [False, True, False]  # 85 ms at 1.1x is under one frame
    budget, short = frame_budget([0.085 + 1 / rate], rate)
    assert budget.tolist() == [2] and short.tolist() == [False]
