"""Patch the installed vLLM so its Triton attention kernel fits a T4 in fp32.

    python -m src.patch_vllm_t4          # idempotent; prints what it did

vLLM 0.34's unified Triton attention holds Q (BLOCK_M=16 x 256 x 4 B = 16 KB) and one tile of K
and of V (TILE_SIZE=32 x 256 x 4 B = 32 KB each) in shared memory: 80 KB = 81,920 B, the
"Required: 81920" of the error, but a T4 has 64 KB. For 4-byte (fp32) inputs only, the patch makes
_get_tile_size return 16 (48 KB). The tile size changes how the keys are chunked, not what is
computed: outputs differ only by fp32 summation order. vLLM's own source is edited on disk because
its workers are separate processes (an in-memory monkeypatch would not reach them).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ANCHOR = '    """Select tile size with Gemma3-specific optimization."""\n'
MARK = "# rio_project patch"
PATCH = ANCHOR + f"    if element_size >= 4:  {MARK}: fp32 tiles of 32 x 256 exceed a T4's 64 KB shared memory\n        return 16\n"


def target() -> Path:
    spec = importlib.util.find_spec("vllm")  # does not import vllm
    if spec is None or not spec.submodule_search_locations:
        sys.exit("[patch] vllm is not installed")
    return Path(spec.submodule_search_locations[0]) / "v1/attention/ops/triton_unified_attention.py"


def main() -> None:
    path = target()
    src = path.read_text(encoding="utf-8")
    if MARK in src:
        print(f"[patch] already patched: {path}")
        return
    if src.count(ANCHOR) != 1:
        sys.exit(f"[patch] anchor not found once in {path}: this vLLM version differs; not patched")
    path.write_text(src.replace(ANCHOR, PATCH), encoding="utf-8")
    print(f"[patch] fp32 attention tile size 32 -> 16 in {path}")


if __name__ == "__main__":
    main()
