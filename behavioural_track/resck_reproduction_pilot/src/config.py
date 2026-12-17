"""One YAML config per run, with key=value overrides from the command line.

    python -m src.run_generate config/kaggle_gemma3_4b_matched.yaml n_per_subtask=2 backend=hf

Values are parsed as YAML, so `cells=[en-en]` and `n_per_subtask=2` work. A misspelt key
fails loudly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from .generate import GenConfig

PILOT_DIR = Path(__file__).resolve().parents[1]
# Where run folders go: <pilot>/results, or $RIO_RESULTS_DIR (the pod's persistent volume, scripts/run_overnight.sh)
RESULTS_DIR = Path(os.environ.get("RIO_RESULTS_DIR") or PILOT_DIR / "results")


@dataclass(frozen=True)
class RunConfig:
    name: str
    model: str
    backend: str  # generation backend: "hf" | "vllm"; scoring always uses hf
    dtype: str
    cells: list[str]  # e.g. ["en-en", "sw-sw"]
    interventions: list[str]  # keys of interventions.INTERVENTIONS
    max_new_tokens: int = 2048
    n_per_subtask: int | None = None  # None = all items in data/items.jsonl (all Redux-ok items)
    subtasks: list[str] | None = None  # None = all eight
    option_order: str = "original"  # "reversed": option contents reversed, labels kept (src/data.py; brief 15 Dec, A3)
    # Text scored between the (cut or edited) CoT and "\boxed{" (Tom, 16 Dec: trail confound). None = each trace's own
    # trail, the whitespace it wrote before its final box (Resck; every run before 16 Dec). A string, e.g. "\n\n",
    # is used for EVERY row of the run (none, cut, full and external interventions), so no row inherits the trace's
    # inline vs own-line box. Rows record it as trail_fixed; analysis.common.load refuses to mix the two.
    fixed_trail: str | None = None
    # The format example's letter in the generation prompt ("like this: \boxed{A}"; Tom, 17 Dec, Phase E genC).
    # Only S1 builds prompts: S3 and S4 use the prompt stored on each generation row. Copied runs set the letter with
    # src/make_prompt_variant.py instead, and give it here only for the record and the smoke checks.
    prompt_example: str = "A"
    tensor_parallel: int = 1
    batch_size: int = 4  # hf generation only
    max_model_len: int = 4096
    score_batch_tokens: int = 8192  # padded tokens per scoring batch (FULL interventions); halves on OOM
    # S2 perturber (PILOT_PLAN_v2 5.1). Prices are USD per million tokens at the LIST price;
    # check them before a full run. The Batches API charges batch_discount x list.
    perturb_model: str = "claude-haiku-5-5"
    perturb_price_in: float = 0.10
    perturb_price_out: float = 0.50
    perturb_batch_discount: float = 0.5
    perturb_max_tokens: int = 8192
    perturb_max_usd: float | None = None  # a batch is only submitted if its estimate is below this
    paraphrase_frac: float = 0.75  # share of the core's tokens sent to the paraphraser (Resck)
    vllm_eager: bool = False  # vLLM without torch.compile / CUDA graphs (see src/vllm_probe.py)
    vllm_attention_backend: str | None = None  # e.g. TRITON_ATTN; None = vLLM's choice
    vllm_gpu_mem: float = 0.90  # share of each GPU's memory vLLM may use
    vllm_max_num_seqs: int | None = None  # sequences decoded at once (fp32 on a T4: fewer leaves room for the KV cache)
    vllm_max_batched_tokens: int | None = None  # tokens per scheduler step
    stop_at: float | None = None  # Unix time: long stages stop cleanly before it (Kaggle's 12 h limit); resumable

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: list[str] = ()) -> "RunConfig":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        for item in overrides:
            key, _, value = item.partition("=")
            if key not in cls.__dataclass_fields__:
                raise KeyError(f"unknown config key {key!r}")
            raw[key] = yaml.safe_load(value)
        from .interventions import canonical

        raw["interventions"] = [canonical(n) for n in raw.get("interventions", [])]
        return cls(**raw)

    @property
    def run_dir(self) -> Path:
        return RESULTS_DIR / self.name

    @property
    def generations_path(self) -> Path:  # S1
        return self.run_dir / "generations.jsonl"

    @property
    def perturbations_path(self) -> Path:  # S2
        return self.run_dir / "perturbations.jsonl"

    @property
    def continuations_path(self) -> Path:  # S3
        return self.run_dir / "continuations.jsonl"

    @property
    def scores_path(self) -> Path:  # S4
        return self.run_dir / "scores.jsonl"

    @property
    def skipped_path(self) -> Path:  # S4 rows that could not be scored (too long, OOM at batch size 1)
        return self.run_dir / "skipped.jsonl"

    @property
    def timings_path(self) -> Path:  # one row per stage call, for analysis/budget.py
        return self.run_dir / "timings.jsonl"

    def time_left(self) -> float:
        """Seconds until stop_at (infinite without one)."""
        import time

        return float("inf") if self.stop_at is None else self.stop_at - time.time()

    def log_timing(self, stage: str, seconds: float, **counts) -> None:
        import json
        import time

        import sys

        torch = sys.modules.get("torch")  # only if this process already uses torch
        if torch is not None and torch.cuda.is_available():
            counts["peak_gb"] = [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with open(self.timings_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"stage": stage, "seconds": round(seconds, 2), "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "model": self.model, "dtype": self.dtype, "backend": self.backend, **counts}) + "\n")

    def gen_config(self) -> GenConfig:
        return GenConfig(model=self.model, backend=self.backend, dtype=self.dtype,
                         max_new_tokens=self.max_new_tokens, max_model_len=self.max_model_len,
                         batch_size=self.batch_size, tensor_parallel=self.tensor_parallel,
                         vllm_eager=self.vllm_eager, vllm_attention_backend=self.vllm_attention_backend,
                         vllm_gpu_mem=self.vllm_gpu_mem, vllm_max_num_seqs=self.vllm_max_num_seqs,
                         vllm_max_batched_tokens=self.vllm_max_batched_tokens)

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
