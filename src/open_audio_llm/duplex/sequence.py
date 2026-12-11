"""Turn a stored slot timeline into the Thinker's teacher-forced inputs.

A session is a list of slots in model order. Each slot has a kind, a token and, for
physical frames, a frame number:

- `prompt`, `in`: text the model reads but does not write (system prompt, tool schema,
  typed text, backend results). They take no time.
- `frame`: one 80 ms audio frame. Its token is what the model writes on that frame:
  the padding token while it stays silent, or a reply token.
- `out`: text the model writes without waiting for the clock (reply header, tool call).

The token stored on a `frame` or `out` slot is the slot's *output*. Its input is the
previous token the model wrote, as in the serving loop: a frame whose input is the
padding token is "closed" and carries the user's audio instead of a text embedding, and
the frame after a yield carries the learned yield embedding.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

IGNORE = -100
FRAME, OUT, PROMPT, IN = "frame", "out", "prompt", "in"


@dataclass
class SlotSequence:
    input_ids: torch.Tensor  # (L,) token fed to each slot
    labels: torch.Tensor  # (L,) token the slot must write, IGNORE where unsupervised
    closed: torch.Tensor  # (L,) bool: the slot carries the user frame, not text
    after_yield: torch.Tensor  # (L,) bool: the slot's input is the yield embedding
    frame_slots: torch.Tensor  # (F,) slot index of each physical frame, in frame order
    yield_targets: torch.Tensor  # (F,) 0/1 on speaking frames, -1 elsewhere
    writing: torch.Tensor  # (F,) bool: the frame's input is reply text (an open frame)


def speaking_frames(turns: list[dict], num_frames: int, frame_samples: int) -> torch.Tensor:
    """Frames on which the assistant holds the floor, where yielding is a real decision.

    A turn speaks from the frame it opens on until its audio ends, or until the frame it
    yields on. This definition is ours: the released data stores a yield label on every
    frame, and the AmphionLive paper trains the yield head "on speaking frames".
    """
    speaking = torch.zeros(num_frames, dtype=torch.bool)
    for turn in turns:
        start = turn.get("reply_decision_frame")
        end_sample = turn.get("assistant_patch_end_sample") or turn.get("assistant_end_sample")
        if start is None or end_sample is None or not turn.get("assistant_text"):
            continue
        end = -(-int(end_sample) // frame_samples) - 1
        if turn.get("yield_decision_frame") is not None:
            end = int(turn["yield_decision_frame"])
        speaking[max(int(start), 0) : min(end, num_frames - 1) + 1] = True
    return speaking


def build_slot_sequence(
    kinds: list[str],
    tokens: list[int],
    supervised: list[bool],
    yield_labels: list[float],
    *,
    pad_id: int,
    turn_start_id: int | None,
    turn_end_id: int | None,
    speaking: torch.Tensor | None = None,
) -> SlotSequence:
    """Teacher-forced inputs for one session; `yield_labels` is read on frame slots only.

    `speaking` (num_frames,) limits the yield loss; without it every frame is a target.
    """
    length = len(kinds)
    input_ids = torch.empty(length, dtype=torch.long)
    labels = torch.full((length,), IGNORE, dtype=torch.long)
    closed = torch.zeros(length, dtype=torch.bool)
    after_yield = torch.zeros(length, dtype=torch.bool)
    frame_slots, targets, writing = [], [], []
    prev, consumed, is_open = pad_id, False, False
    for i, (kind, token) in enumerate(zip(kinds, tokens)):
        token = int(token)
        if kind in (PROMPT, IN):
            input_ids[i] = token
            continue
        if kind not in (FRAME, OUT):
            raise ValueError(f"unknown slot kind {kind!r}")
        input_ids[i] = prev
        if supervised[i]:
            labels[i] = token
        if prev == turn_start_id and turn_start_id is not None:
            is_open = True
        fires = False
        if kind == FRAME:
            is_closed = (not (is_open or consumed)) or (prev == pad_id and not consumed)
            closed[i] = is_closed
            after_yield[i] = consumed
            frame = len(frame_slots)
            frame_slots.append(i)
            writing.append(not is_closed)
            label = float(yield_labels[i])
            fires = label > 0.5
            in_scope = speaking is None or bool(speaking[frame])
            targets.append(float(fires) if in_scope or fires else -1.0)
        if (prev == turn_end_id and turn_end_id is not None) or consumed:
            is_open = False
        # A frame that yields drops the token it sampled; the next frame reads the
        # yield embedding and the padding history resumes after it.
        prev, consumed = (pad_id, True) if fires else (token, False)
    return SlotSequence(
        input_ids=input_ids,
        labels=labels,
        closed=closed,
        after_yield=after_yield,
        frame_slots=torch.tensor(frame_slots, dtype=torch.long),
        yield_targets=torch.tensor(targets, dtype=torch.float),
        writing=torch.tensor(writing, dtype=torch.bool),
    )
