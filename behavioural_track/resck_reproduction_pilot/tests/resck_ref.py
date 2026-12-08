"""Read-only access to Resck et al.'s unreleased code, for tests that check we match it.

Nothing here imports their modules. PROMPTS is read with ast.literal_eval (data only), and the
few small pure functions we compare against are compiled from their source text one by one,
into a namespace holding only what they use (re, PROMPTS). Tests that need this are skipped when
the folder is absent (e.g. on Kaggle).
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache
from pathlib import Path

import pytest

RESCK_DIR = Path.home() / "Documents/working_dir/3007_The_Reliance_Hypothesis_C_Software"

needs_resck = pytest.mark.skipif(not RESCK_DIR.exists(), reason="Resck et al.'s code not on this machine")


@lru_cache(maxsize=None)
def prompts() -> dict:
    tree = ast.parse((RESCK_DIR / "src/prompts.py").read_text(encoding="utf-8"))
    return ast.literal_eval(tree.body[0].value)


def function(module: str, name: str):
    """One top-level function from their src/<module>.py, compiled on its own."""
    tree = ast.parse((RESCK_DIR / f"src/{module}.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"re": re, "PROMPTS": prompts()}
    exec(compile(ast.Module(body=[node], type_ignores=[]), f"resck:{module}.{name}", "exec"), ns)
    return ns[name]


def notebook_functions(*names: str) -> dict:
    """Top-level functions (and simple assignments they need, e.g. PUNCT) from the code cells of
    their notebooks/reliance_hypothesis.ipynb, compiled on their own. Imports they rely on are
    provided here: re, sys, difflib, unicodedata, Levenshtein, jieba and fugashi (if installed)."""
    import difflib
    import json
    import sys
    import unicodedata

    import Levenshtein

    try:
        import jieba
    except ImportError:
        jieba = None
    try:  # their notebook segments Japanese with fugashi (MeCab, unidic-lite), as their metrics.py
        from fugashi import Tagger

        tag = Tagger("-Owakati")
    except ImportError:
        tag = None
    nb = json.loads((RESCK_DIR / "notebooks/reliance_hypothesis.ipynb").read_text(encoding="utf-8"))
    ns = {"re": re, "sys": sys, "difflib": difflib, "unicodedata": unicodedata, "Levenshtein": Levenshtein,
          "jieba": jieba, "_tag": tag}
    wanted = set(names)
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:  # cells with notebook magics
            continue
        for node in tree.body:
            is_fn = isinstance(node, ast.FunctionDef) and node.name in wanted
            is_const = isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PUNCT" for t in node.targets)
            if is_fn or is_const:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "resck:notebook", "exec"), ns)
    missing = wanted - set(ns)
    if missing:
        raise KeyError(f"not found in their notebook: {missing}")
    return ns
