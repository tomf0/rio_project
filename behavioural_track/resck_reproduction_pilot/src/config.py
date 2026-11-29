"""One YAML config per run, with key=value overrides from the command line.

    python -m src.run_generate config/kaggle_gemma3_4b_matched.yaml n_per_subtask=2 backend=hf

Values are parsed as YAML, so `cells=[en-en]` and `n_per_subtask=2` work. A misspelt key
fails loudly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .generate import GenConfig

PILOT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RunConfig:
    name: str
    model: str
    backend: str  # generation backend: "hf" | "vllm"; scoring always uses hf
    dtype: str
    cells: list[str]  # e.g. ["en-en", "sw-sw"]
    interventions: list[str]  # keys of interventions.INTERVENTIONS
    max_new_tokens: int = 2048
    n_per_subtask: int | None = None  # None = all items in data/items.jsonl (50 per subtask)
    subtasks: list[str] | None = None  # None = all eight
    tensor_parallel: int = 1
    batch_size: int = 4  # hf generation only
    max_model_len: int = 4096

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: list[str] = ()) -> "RunConfig":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        for item in overrides:
            key, _, value = item.partition("=")
            if key not in cls.__dataclass_fields__:
                raise KeyError(f"unknown config key {key!r}")
            raw[key] = yaml.safe_load(value)
        return cls(**raw)

    @property
    def generations_path(self) -> Path:
        return PILOT_DIR / "results" / self.name / "generations.jsonl"

    @property
    def scores_path(self) -> Path:
        return PILOT_DIR / "results" / self.name / "scores.jsonl"

    def gen_config(self) -> GenConfig:
        return GenConfig(model=self.model, backend=self.backend, dtype=self.dtype,
                         max_new_tokens=self.max_new_tokens, max_model_len=self.max_model_len,
                         batch_size=self.batch_size, tensor_parallel=self.tensor_parallel)

    def select_items(self, items):
        """Items in the run: chosen subtasks, first n_per_subtask of each (file order is sorted by
        MMLU index, which is unrelated to difficulty, so 'first n' is still a random subset)."""
        keep, count = [], {}
        for it in items:
            if self.subtasks and it.subtask not in self.subtasks:
                continue
            count[it.subtask] = count.get(it.subtask, 0) + 1
            if self.n_per_subtask is None or count[it.subtask] <= self.n_per_subtask:
                keep.append(it)
        return keep
