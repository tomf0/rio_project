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

CANDIDATES = [  # (name, vllm_eager, attention backend); vLLM is patched first (src/patch_vllm_t4.py)
    ("patched", False, None),
    ("patched + eager", True, None),
    ("eager + FLEX_ATTENTION", True, "FLEX_ATTENTION"),
    ("eager + XFORMERS", True, "XFORMERS"),
    ("eager + FLASHINFER", True, "FLASHINFER"),
]
SHOW = re.compile(r"Error|error:|shared memory|Using .*[Bb]ackend|backend|concurrency|not supported|"
                  r"File \".*(attention|triton|inductor|flex|sampler)")


def child(cfg: RunConfig, eager: bool, backend: str | None) -> None:
    import dataclasses

    from .generate import make_llm

    gcfg = dataclasses.replace(cfg.gen_config(), vllm_eager=eager, vllm_attention_backend=backend)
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


def main(cfg_path: str, args: list[str]) -> None:
    if args and args[0] == "--child":
        spec = json.loads(args[1])
        child(RunConfig.from_yaml(cfg_path, args[2:]), spec["eager"], spec["backend"])
        return
    from .patch_vllm_t4 import main as patch

    patch()
    only = next((a.split("=", 1)[1] for a in args if a.startswith("only=")), None)
    overrides = [a for a in args if not a.startswith("only=")]
    for name, eager, backend in CANDIDATES:
        if only and name != only:
            continue
        print(f"\n===== trying: {name}", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "src.vllm_probe", cfg_path, "--child",
                            json.dumps({"eager": eager, "backend": backend}), *overrides],
                           capture_output=True, text=True, timeout=1800)
        lines = (r.stdout + "\n" + r.stderr).splitlines()
        result = [l for l in lines if l.startswith("PROBE_")]
        if r.returncode == 0 and result:
            print("\n".join(result))
            print(f"WORKS ({time.time() - t0:.0f} s). Add to ARGS: vllm_eager={str(eager).lower()}"
                  + (f" vllm_attention_backend={backend}" if backend else ""), flush=True)
            return
        shown = [l.strip()[:300] for l in lines if SHOW.search(l)]
        print(f"FAILED (exit {r.returncode}, {time.time() - t0:.0f} s). Relevant lines:")
        print("\n".join(dict.fromkeys(shown[-25:])) or "\n".join(lines[-15:]), flush=True)
    print("\nNo candidate worked: generate with backend=hf instead (slower).")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.vllm_probe config/<run>.yaml [only=<name>] [key=value ...]")
    main(sys.argv[1], sys.argv[2:])
