"""Think text for Qwen3-ASR SFT: how the speaker says a character is written (context_correction_clean_zh).

A think file (``think.jsonl.gz`` of ``context_correction_clean_zh@think-v1-20261112``) lists training records of
the cleaned sources as ``{dataset, record_id, think_on, think}``. ``think_on: false`` marks records that may only
train with think off: their explanation is uncertain, or the scan flagged them and they may still explain a
spelling. A record of such a source that the file does not list is ordinary; when it trains with think on, its
think is ``NO_EXPLANATION``. Records the scan did not cover (other sources, other languages) and examples with an
empty answer think with ``NO_EXPLANATION`` too, at their own probabilities (``uncovered_prob``, ``empty_prob``).

Think off keeps the existing target, ``language X<asr_text>text``. Think on prefixes it with
``<think>\\n...\\n</think>\\n\\n``; the template does not supervise the opening ``<think>\\n``, so the model opens a
think block only when the prompt does.
"""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path

from audio_data_contract import AudioRecord

from open_audio_llm.constants import NO_EXPLANATION

THINK_OPEN = "<think>\n"
THINK_CLOSE = "\n</think>\n\n"
# The cleaning covered plain and target-speaker ASR records with a Chinese target.
THINK_TASKS = frozenset({"asr", "ts_asr"})
CHINESE = frozenset({"zh", "zh-cn", "chinese", "mandarin"})


@dataclass(frozen=True)
class ThinkConfig:
    files: tuple[str, ...]
    # Probability that a record with an explanation trains with think on.
    explained_prob: float
    # Probability that an ordinary record of a source with a think file trains with think on.
    ordinary_prob: float
    # Probability that an ASR / TS-ASR example with an empty answer (target absent, non-speech) trains with think on,
    # from any source and in any language: nothing is said, so nothing explains a spelling. Without it think on never
    # sees an empty answer and leans towards writing text for silence and absent targets.
    empty_prob: float = 0.0
    # Probability that an ASR / TS-ASR example with a transcript that the scan did not cover (a source without a think
    # file, or a language other than Chinese) trains with think on. Without it think on only ever saw Chinese records
    # of the scanned sources, and on English or unscanned Chinese it put the transcript inside the think or left the
    # answer empty. Only for configs whose Chinese sources without a think file do not explain spellings (the scan
    # left out read speech for that reason): their records are taught that nothing explained one.
    uncovered_prob: float = 0.0

    def __post_init__(self):
        if not self.files:
            raise ValueError("think.files must list at least one think file")
        for name in ("explained_prob", "ordinary_prob", "empty_prob", "uncovered_prob"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"think.{name} must be a probability")


class ThinkTable:
    """Think text per (dataset key, record ID), drawn per example."""

    def __init__(self, config: ThinkConfig, source_keys: set[str]):
        self.config = config
        self.rows: dict[tuple[str, str], str | None] = {}
        for path in config.files:
            with gzip.open(Path(path), "rt", encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = (row["dataset"], row["record_id"])
                    if key in self.rows:
                        raise ValueError(f"{path}: {key} listed twice")
                    if row["think_on"] and not row["think"]:
                        raise ValueError(f"{path}: {key} is think-on without think text")
                    self.rows[key] = row["think"] if row["think_on"] else None
        self.datasets = {dataset for dataset, _ in self.rows}
        unused = self.datasets - source_keys
        if unused:
            # A think file for a version that is not trained on points at the wrong version.
            raise ValueError(f"think files name datasets that no train source reads: {sorted(unused)}")

    def choose(self, source_key: str, record: AudioRecord, seed: str) -> str | None:
        """Think text for this example, or None for think off."""
        if record.task not in THINK_TASKS:
            return None
        draw = random.Random(f"{seed}:think").random()
        if not record.target.strip():
            return NO_EXPLANATION if draw < self.config.empty_prob else None
        key = (source_key, record.id)
        chinese = record.language.lower() in CHINESE
        if key in self.rows:
            think = self.rows[key]
            return think if chinese and think is not None and draw < self.config.explained_prob else None
        if source_key in self.datasets and chinese:
            return NO_EXPLANATION if draw < self.config.ordinary_prob else None
        return NO_EXPLANATION if draw < self.config.uncovered_prob else None


def think_answer(think: str, answer: str) -> str:
    return f"{THINK_OPEN}{think}{THINK_CLOSE}{answer}"
