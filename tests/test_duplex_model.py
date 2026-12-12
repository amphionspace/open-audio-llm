import pytest
import torch
import torch.nn.functional as F

from open_audio_llm.duplex.configuration_duplex import DuplexConfig
from open_audio_llm.duplex.modeling_duplex import (
    DuplexStream,
    DuplexThinker,
    apply_lora,
    set_trainable,
)
from open_audio_llm.duplex.modules import WindowLayer
from open_audio_llm.duplex.sequence import IGNORE, build_slot_sequence, speaking_frames

PAD, START, END = 0, 1, 2


def tiny_model(seed: int = 0) -> DuplexThinker:
    torch.manual_seed(seed)
    config = DuplexConfig(
        audio_tower_config={"type": "identity", "input_dim": 16, "output_dim": 16},
        connector_config={"type": "ln_mlp", "input_dim": 16, "output_dim": 32},
        text_config={"model_type": "gpt2", "n_embd": 32, "n_layer": 2, "n_head": 2,
                     "vocab_size": 64, "n_positions": 256},
        frame_pad_token_id=PAD,
        turn_start_token_id=START,
        turn_end_token_id=END,
        fusion_dim=16, fusion_window=5, fusion_heads=2,
        yield_dim=16, yield_window=5, yield_layers=2, yield_heads=2,
        lm_loss_chunk=7,
    )
    model = DuplexThinker(config)
    # The gates and the readout start at zero; open them so the tests exercise every path.
    with torch.no_grad():
        model.fusion.residual_scale.fill_(0.5)
        model.fusion.open_user_scale.fill_(0.3)
        model.fusion.window_pad.normal_()
        model.yield_head.null_hidden.normal_()
        model.yield_head.readout[-1].weight.normal_()
        for module in model.modules():
            if isinstance(module, WindowLayer):
                module.relative_bias.normal_()
    return model


def session():
    """A reply with a header block, a yield, and a typed message in between."""
    slots = [
        ("prompt", 10, False, -1), ("prompt", 11, False, -1),
        ("frame", PAD, True, 0), ("frame", PAD, True, 0),
        ("frame", START, True, 0), ("out", 20, True, -1), ("out", 21, True, -1),
        ("frame", 22, True, 0), ("frame", PAD, True, 0), ("frame", 23, True, 1),
        ("frame", PAD, True, 0),
        ("in", 30, False, -1), ("in", 31, False, -1),
        ("frame", PAD, True, 0), ("frame", START, True, 0), ("out", 24, True, -1),
        ("frame", END, True, 0), ("frame", PAD, True, 0),
    ]
    kinds, tokens, supervised, labels = map(list, zip(*slots))
    return build_slot_sequence(
        kinds, tokens, supervised, labels, pad_id=PAD, turn_start_id=START, turn_end_id=END
    ), kinds, tokens


def batch_of(sequence, features):
    frames = sequence.frame_slots.shape[0]
    return {
        "input_ids": sequence.input_ids[None],
        "attention_mask": torch.ones(1, sequence.input_ids.shape[0], dtype=torch.long),
        "closed": sequence.closed[None],
        "after_yield": sequence.after_yield[None],
        "input_features": features[None],
        "feature_lens": torch.tensor([frames]),
        "frame_slots": sequence.frame_slots[None],
        "frame_mask": torch.ones(1, frames, dtype=torch.bool),
        "writing": sequence.writing[None],
        "labels": sequence.labels[None],
        "yield_targets": sequence.yield_targets[None],
    }


def test_blocked_window_attention_matches_full_mask():
    torch.manual_seed(0)
    layer = WindowLayer(dim=16, num_heads=2, ffn_dim=32, lookback=3, block=4)
    with torch.no_grad():
        layer.relative_bias.normal_()
    x = torch.randn(2, 11, 16)
    q, k, v = layer.qkv(layer.norm1(x)).view(2, 11, 3, 2, 8).permute(2, 0, 3, 1, 4)
    full = layer._attend(q, k, v, 0)
    y = x + layer.out_proj(full.transpose(1, 2).reshape(2, 11, 16))
    expected = y + layer.linear2(F.gelu(layer.linear1(layer.norm2(y))))
    assert torch.allclose(layer(x), expected, atol=1e-5)


def test_slot_sequence_inputs_follow_the_serving_loop():
    sequence, kinds, _ = session()
    # prompt and inserted text read their own token; frames and out slots read the last written one
    assert sequence.input_ids.tolist() == [
        10, 11, PAD, PAD, PAD, START, 20, 21, 22, PAD, PAD, 30, 31, PAD, PAD, START, 24, END
    ]
    assert sequence.labels[:2].tolist() == [IGNORE, IGNORE]
    assert sequence.labels[11:13].tolist() == [IGNORE, IGNORE]
    assert sequence.labels[4].item() == START and sequence.labels[7].item() == 22
    frame_slots = sequence.frame_slots.tolist()
    assert frame_slots == [i for i, kind in enumerate(kinds) if kind == "frame"]
    closed = [bool(sequence.closed[i]) for i in frame_slots]
    # listening, listening, listening | text in, pad in (closed), text in... | after yield (open)
    assert closed == [True, True, True, False, False, True, False, True, True, False, False]
    assert sequence.after_yield.nonzero().flatten().tolist() == [frame_slots[6]]
    # the frame that yields drops its token: the next frames read the yield slot, then padding
    assert sequence.input_ids[frame_slots[6]].item() == PAD
    assert sequence.yield_targets.tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert sequence.writing.tolist() == [not c for c in closed]


def test_speaking_frames_limit_the_yield_loss():
    turns = [
        {"reply_decision_frame": 2, "assistant_text": "hi", "assistant_end_sample": 5 * 1280,
         "yield_decision_frame": None},
        {"reply_decision_frame": 7, "assistant_text": "long", "assistant_end_sample": 20 * 1280,
         "yield_decision_frame": 8},
        {"reply_decision_frame": 9, "assistant_text": "", "assistant_end_sample": 9 * 1280 + 1},
    ]
    speaking = speaking_frames(turns, 11, 1280)
    assert speaking.nonzero().flatten().tolist() == [2, 3, 4, 7, 8]


def test_training_forward_backpropagates_through_checkpointed_loss():
    model = tiny_model()
    sequence, _, _ = session()
    features = torch.randn(sequence.frame_slots.shape[0], 16)
    model.train()
    output = model(**batch_of(sequence, features))
    assert torch.isfinite(output.loss)
    assert set(model.last_metrics) == {"text_token_acc", "pad_token_acc", "yield_loss", "text_loss"}
    output.loss.backward()
    assert model.fusion.residual_scale.grad is not None
    assert model.yield_head.readout[-1].weight.grad.abs().sum() > 0
    assert model.language_model.transformer.wte.weight.grad.abs().sum() > 0


def test_text_loss_weights_padding_down_and_turn_tokens_up():
    model = tiny_model().eval()
    model.config.turn_token_loss_weight = 20.0
    sequence, _, _ = session()
    features = torch.randn(sequence.frame_slots.shape[0], 16)
    batch = batch_of(sequence, features)
    batch.pop("yield_targets")
    hidden = model(**batch).hidden[0]
    head = model.language_model.get_output_embeddings()
    keep = sequence.labels != IGNORE
    targets = sequence.labels[keep]
    losses = F.cross_entropy(head(hidden[keep]), targets, reduction="none")
    weights = torch.ones(targets.shape)
    weights[targets == PAD] = 0.05
    weights[(targets == START) | (targets == END)] = 20.0
    assert (weights == 20.0).sum() == 3 and (weights == 1.0).sum() > 0
    expected = (losses * weights).sum() / weights.sum()
    assert torch.allclose(model(**batch).loss, expected, atol=1e-5)


def test_yield_loss_weights_the_rare_positive_frame():
    model = tiny_model().eval()
    model.config.yield_pos_weight = 20.0
    sequence, _, _ = session()
    batch = batch_of(sequence, torch.randn(sequence.frame_slots.shape[0], 16))
    batch.pop("labels")
    output = model(**batch)
    logits, targets = output.yield_logits[0], sequence.yield_targets
    expected = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=torch.tensor(20.0))
    assert torch.allclose(output.loss, expected, atol=1e-6)
    model.config.yield_pos_weight = 1.0
    assert model(**batch).loss < output.loss


def test_stream_matches_teacher_forced_forward():
    model = tiny_model().eval()
    sequence, kinds, _ = session()
    frames = sequence.frame_slots.shape[0]
    features = torch.randn(frames, 16)
    output = model(**batch_of(sequence, features))
    head = model.language_model.get_output_embeddings()
    stream = DuplexStream(model)
    frame = 0
    for i, kind in enumerate(kinds):
        encoder_frame = None
        if kind == "frame":
            encoder_frame = features[frame]
        logits, hidden = stream.slot(
            int(sequence.input_ids[i]), encoder_frame,
            closed=bool(sequence.closed[i]), after_yield=bool(sequence.after_yield[i]),
        )
        assert torch.allclose(hidden, output.hidden[0, i], atol=1e-4), i
        assert torch.allclose(logits, head(output.hidden[0, i]), atol=1e-4), i
        if kind == "frame":
            logit = stream.yield_logit(hidden, encoder_frame, writing=bool(sequence.writing[frame]))
            assert torch.allclose(logit, output.yield_logits[0, frame], atol=1e-4), frame
            frame += 1


def test_later_audio_does_not_change_earlier_slots():
    model = tiny_model().eval()
    sequence, _, _ = session()
    frames = sequence.frame_slots.shape[0]
    features = torch.randn(frames, 16)
    changed = features.clone()
    changed[6:] = torch.randn(frames - 6, 16)
    first = model(**batch_of(sequence, features))
    second = model(**batch_of(sequence, changed))
    slot = int(sequence.frame_slots[6])
    assert torch.allclose(first.hidden[0, :slot], second.hidden[0, :slot], atol=1e-5)
    assert torch.allclose(first.yield_logits[0, :6], second.yield_logits[0, :6], atol=1e-5)
    assert not torch.allclose(first.hidden[0, slot:], second.hidden[0, slot:], atol=1e-5)


def test_padding_a_batch_keeps_each_session():
    model = tiny_model().eval()
    sequence, _, _ = session()
    frames = sequence.frame_slots.shape[0]
    features = torch.randn(frames, 16)
    single = model(**batch_of(sequence, features))
    batch = batch_of(sequence, features)
    pad_slots, pad_frames = 3, 2
    padded = {
        "input_ids": F.pad(batch["input_ids"], (0, pad_slots), value=PAD),
        "attention_mask": F.pad(batch["attention_mask"], (0, pad_slots)),
        "closed": F.pad(batch["closed"], (0, pad_slots)),
        "after_yield": F.pad(batch["after_yield"], (0, pad_slots)),
        "input_features": F.pad(batch["input_features"], (0, 0, 0, pad_frames)),
        "feature_lens": batch["feature_lens"],
        "frame_slots": F.pad(batch["frame_slots"], (0, pad_frames), value=-1),
        "frame_mask": F.pad(batch["frame_mask"], (0, pad_frames)),
        "writing": F.pad(batch["writing"], (0, pad_frames)),
        "labels": F.pad(batch["labels"], (0, pad_slots), value=IGNORE),
        "yield_targets": F.pad(batch["yield_targets"], (0, pad_frames), value=-1.0),
    }
    output = model(**padded)
    assert torch.allclose(output.loss, single.loss, atol=1e-5)
    assert torch.allclose(output.yield_logits[0, :frames], single.yield_logits[0], atol=1e-5)


def test_zero_gates_start_from_the_plain_language_model():
    torch.manual_seed(0)
    model = tiny_model()
    with torch.no_grad():
        model.fusion.residual_scale.zero_()
        model.fusion.open_user_scale.zero_()
    ids = torch.tensor([[5, 6, 7]])
    user = torch.randn(1, 3, 32)
    closed = torch.zeros(1, 3, dtype=torch.bool)
    x, _ = model.fuse(ids, user, closed, closed)
    assert torch.equal(x, model.get_input_embeddings()(ids))


def test_lora_leaves_only_adapters_and_duplex_modules_trainable():
    pytest.importorskip("peft")
    model = tiny_model()
    apply_lora(model, rank=2, alpha=4, dropout=0.0, targets=["c_attn"])
    set_trainable(model, connector=False)
    trainable = {name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"language_model", "fusion", "control_embedding", "control_head",
                         "yield_head"}
    assert all("lora_" in name for name, p in model.named_parameters()
               if p.requires_grad and name.startswith("language_model."))
    sequence, _, _ = session()
    output = model(**batch_of(sequence, torch.randn(sequence.frame_slots.shape[0], 16)))
    output.loss.backward()


def test_model_learns_to_open_a_reply_on_an_audio_cue():
    """The only way to place the reply is to hear which frame carries the cue."""
    torch.manual_seed(0)
    model = tiny_model()
    cue = torch.randn(16)

    def example(position: int):
        kinds = ["frame"] * 8
        tokens = [PAD] * 8
        tokens[position] = START
        sequence = build_slot_sequence(
            kinds, tokens, [True] * 8, [0.0] * 8, pad_id=PAD, turn_start_id=START, turn_end_id=END
        )
        features = 0.1 * torch.randn(8, 16)
        features[position] = cue
        batch = batch_of(sequence, features)
        batch.pop("yield_targets")
        return batch

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for step in range(150):
        loss = model(**example(step % 6 + 1)).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    head = model.language_model.get_output_embeddings()
    for position in (2, 5):
        batch = example(position)
        written = head(model(**batch).hidden[0]).argmax(-1).tolist()
        assert written == batch["labels"][0].tolist()
