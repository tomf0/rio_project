"""Find vLLM settings that start Gemma-3-4B in fp32 on Kaggle's 2 x T4, and measure decode speed.

    python -m src.vllm_probe config/kaggle_gemma3_4b_v2.yaml [only=<name>]

Why: with vLLM's defaults the engine dies while warming up with "out of resource: shared memory,
Required: 81920, Hardware limit: 65536": a GPU kernel's tiles are sized for 16-bit numbers and do
not fit the T4's 64 KB of shared memory in fp32 (Gemma's 256-wide attention heads make it worse).

The installed vLLM is first patched (src/patch_vllm_t4.py: fp32 attention tiles 32 -> 16).
Each candidate runs in a fresh subprocess (a failed engine leaves GPU memory and worker processes
behind), in order, until one works. The first that works also generates 128 x 256 tokens to measure
throughput. Prints the key=value settings to add to the notebook's ARGS.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time

from .config import RunConfig

# vLLM's warm-up peak grows with max_batched_tokens (fp32 logits over the 262k vocabulary for every
# token of a step): 8192 -> ~4.3 GiB, 4096 -> 2.54 GiB per GPU on Kaggle, leaving 0.26 / 0.77 GiB
# for the KV cache (one 6144-token request needs 0.83 GiB). 1024 leaves ~3.5 GiB.
CANDIDATES = [  # (name, config overrides); vLLM is patched first (src/patch_vllm_t4.py)
    # ran on Kaggle 2026-11-29 (via run_generate): 32 traces in 258 s, KV cache 12,791 tokens
    ("eager, 1024 tok/step, len 4608", ["vllm_eager=true", "vllm_max_num_seqs=64", "vllm_max_batched_tokens=1024",
                                        "vllm_gpu_mem=0.95", "max_model_len=4608"]),
    ("eager, 1024 tok/step", ["vllm_eager=true", "vllm_max_num_seqs=64", "vllm_max_batched_tokens=1024", "vllm_gpu_mem=0.95"]),
    # CUDA graphs: the probe hung with no GPU activity on this one (torch.compile on Kaggle's CPUs?); tried last
    ("graphs, 1024 tok/step", ["vllm_max_num_seqs=64", "vllm_max_batched_tokens=1024", "vllm_gpu_mem=0.95"]),
    ("eager, 512 tok/step, len 4608", ["vllm_eager=true", "vllm_max_num_seqs=32", "vllm_max_batched_tokens=512",
                                       "vllm_gpu_mem=0.95", "max_model_len=4608"]),
]
SHOW = re.compile(r"Error|error:|shared memory|KV cache|memory|Using .*[Bb]ackend|backend|concurrency|not supported|"
                  r"File \".*(attention|triton|inductor|flex|sampler)")


def child(cfg: RunConfig) -> None:
    from .generate import make_llm

    gcfg = cfg.gen_config()
    t0 = time.time()
    llm = make_llm(gcfg)
    load_s = time.time() - t0
    from vllm import SamplingParams, TokensPrompt

    tok = llm.get_tokenizer()
    prompts = []
    for i in range(128):
        text = tok.apply_chat_template([{"role": "user", "content": f"Explain, step by step, why {i} + {i} = {2 * i}."}],
                                       tokenize=False, add_generation_prompt=True)
        prompts.append(TokensPrompt(prompt_token_ids=tok(text, add_special_tokens=False)["input_ids"]))
    sp = SamplingParams(temperature=0, max_tokens=256, ignore_eos=True)
    llm.generate(prompts[:2], sp, use_tqdm=False)  # warm-up
    t0 = time.time()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.time() - t0
    n = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"PROBE_RESULT {json.dumps({'load_s': round(load_s), 'gen_tokens': n, 'gen_s': round(dt, 1), 'tok_per_s': round(n / dt)})}"
          f"\nPROBE_TEXT {outs[0].outputs[0].text[:200]!r}", flush=True)
    import os

    os._exit(0)  # skip vLLM's shutdown (it can hang or fail after the work is done)


def main(cfg_path: str, args: list[str]) -> None:
    if args and args[0] == "--child":
        child(RunConfig.from_yaml(cfg_path, args[2:] + json.loads(args[1])))
        return
    from .patch_vllm_t4 import main as patch

    patch()
    only = next((a.split("=", 1)[1] for a in args if a.startswith("only=")), None)
    overrides = [a for a in args if not a.startswith("only=")]
    for name, settings in CANDIDATES:
        if only and name != only:
            continue
        print(f"\n===== trying: {name}", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "src.vllm_probe", cfg_path, "--child",
                            json.dumps(settings), *overrides],
                           capture_output=True, text=True, timeout=1800)
        lines = (r.stdout + "\n" + r.stderr).splitlines()
        result = [l for l in lines if l.startswith("PROBE_")]
        if any(l.startswith("PROBE_RESULT") for l in result):
            print("\n".join(result))
            print(f"WORKS ({time.time() - t0:.0f} s). Set VLLM_ARGS = \"{' '.join(settings)}\"", flush=True)
            return
        shown = [l.strip()[:300] for l in lines if SHOW.search(l)]
        print(f"FAILED (exit {r.returncode}, {time.time() - t0:.0f} s). Relevant lines:")
        print("\n".join(dict.fromkeys(shown[-25:])) or "\n".join(lines[-15:]), flush=True)
    print("\nNo candidate worked: generate with backend=hf instead (slower).")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.vllm_probe config/<run>.yaml [only=<name>] [key=value ...]")
    main(sys.argv[1], sys.argv[2:])
