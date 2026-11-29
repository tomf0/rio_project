"""Greedy generation behind two interchangeable backends (ported from the MGSM replication).

  hf    Hugging Face transformers: MPS (the M1), CUDA or CPU. Local debugging and fallback.
        Batches are LEFT-padded so generation continues from each prompt's last real token.
  vllm  vLLM, for Kaggle. Gemma-3-4B runs in float32 with tensor_parallel=2 (2xT4): vLLM
        refuses Gemma 3 in float16 ("numerical instability") and the T4 has no bfloat16.

Prompts arrive fully rendered (chat template + prefilled trigger, see prompts.py), so both
backends tokenise with add_special_tokens=False. Generation stops at the model's end-of-turn
token or at max_new_tokens (2,048, as in the paper).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GenConfig:
    model: str
    backend: str = "hf"  # "hf" | "vllm"
    dtype: str = "float32"
    max_new_tokens: int = 2048
    max_model_len: int = 4096  # vllm only: longest prompt (~700 tokens) + 2,048
    batch_size: int = 4  # hf only
    tensor_parallel: int = 1  # vllm only


@dataclass(frozen=True)
class Generation:
    text: str  # generated text after the trigger, special tokens removed
    n_tokens: int
    finish_reason: str  # "eos" (end token) | "length" (hit max_new_tokens)


class HFBackend:
    def __init__(self, cfg: GenConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg, self.torch = cfg, torch
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        self.tokenizer.padding_side = "left"
        dtype = getattr(torch, cfg.dtype)
        if torch.cuda.is_available():
            # device_map="auto" spreads layers over all GPUs: Gemma-3-4B in fp32 (~17 GB) needs both T4s.
            self.model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype, device_map="auto").eval()
            self.device = self.model.device  # where the first layer lives; inputs go there
        else:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype).to(self.device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        print(f"[hf] {cfg.model} on {self.device} in {cfg.dtype}; eos ids {sorted(self.eos_ids)}", flush=True)

    def generate(self, prompts: list[str]) -> list[Generation]:
        torch, tok, cfg = self.torch, self.tokenizer, self.cfg
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        n_prompt = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=False,
                                      top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        results = []
        for row in out[:, n_prompt:].tolist():
            end = next((i for i, t in enumerate(row) if t in self.eos_ids), None)
            ids = row[:end] if end is not None else row
            results.append(Generation(text=tok.decode(ids, skip_special_tokens=True), n_tokens=len(ids),
                                      finish_reason="eos" if end is not None else "length"))
        if self.device == "mps":
            torch.mps.empty_cache()
        return results


class VLLMBackend:
    def __init__(self, cfg: GenConfig):
        from vllm import LLM

        self.cfg = cfg
        self.llm = LLM(model=cfg.model, dtype=cfg.dtype, max_model_len=cfg.max_model_len,
                       gpu_memory_utilization=0.90, tensor_parallel_size=cfg.tensor_parallel,
                       limit_mm_per_prompt={"image": 0})  # text only: skip the vision tower's memory
        self.tokenizer = self.llm.get_tokenizer()
        print(f"[vllm] {cfg.model} in {cfg.dtype}, tp={cfg.tensor_parallel}", flush=True)

    def generate(self, prompts: list[str]) -> list[Generation]:
        from vllm import SamplingParams, TokensPrompt

        sampling = SamplingParams(temperature=0, max_tokens=self.cfg.max_new_tokens)
        # Pass token ids, not strings, so vLLM cannot add a second <bos>.
        inputs = [TokensPrompt(prompt_token_ids=self.tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        outs = self.llm.generate(inputs, sampling, use_tqdm=True)
        return [Generation(text=o.outputs[0].text, n_tokens=len(o.outputs[0].token_ids),
                           finish_reason="length" if o.outputs[0].finish_reason == "length" else "eos")
                for o in outs]


def make_backend(cfg: GenConfig):
    return {"hf": HFBackend, "vllm": VLLMBackend}[cfg.backend](cfg)
