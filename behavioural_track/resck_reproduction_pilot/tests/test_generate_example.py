"""Phase E (genC, 17 Dec): run_generate's prompt_example, and S3/S4 never rebuilding the prompt."""

import json
from pathlib import Path

import pytest

PILOT = Path(__file__).resolve().parents[1]
MAIN = PILOT / "results" / "gemma3_4b_main" / "generations.jsonl"   # in git


class FakeBackend:
    def __init__(self, tok):
        self.tokenizer = tok

    def generate(self, prompts):
        from src.generate import Generation

        text = "\n\nStep 1. So the answer is C.\n\n\\boxed{C}"
        ids = tuple(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        return [Generation(text=text, n_tokens=len(ids), finish_reason="eos", token_ids=ids) for _ in prompts]


def _generate(tok, tmp_path, monkeypatch, letter):
    import src.config
    import src.run_generate as rg
    from src.config import RunConfig

    monkeypatch.setattr(src.config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(rg, "make_backend", lambda gen_cfg: FakeBackend(tok))
    cfg = RunConfig(name=f"gen{letter}", model="google/gemma-3-4b-it", backend="vllm", dtype="float32",
                    cells=["en-en", "ja-ja", "yo-yo"], interventions=["filler_tok"], n_per_subtask=1, prompt_example=letter)
    rg.main(cfg)
    return [json.loads(l) for l in open(cfg.generations_path, encoding="utf-8")]


@pytest.fixture(scope="module")
def main_prompts():
    if not MAIN.exists():
        pytest.skip("gemma3_4b_main generations not here")
    return {(r["cell"], r["item_id"]): r["prompt"] for r in map(json.loads, open(MAIN, encoding="utf-8"))}


def test_prompt_example_a_matches_main(tok, tmp_path, monkeypatch, main_prompts):
    rows = _generate(tok, tmp_path, monkeypatch, "A")
    assert len(rows) == 3 * 8  # one item per subtask, three cells
    for r in rows:
        assert r["prompt"] == main_prompts[(r["cell"], r["item_id"])]
        assert r["prompt_example"] == r["cot_prompt_example"] == "A"


def test_prompt_example_c_differs_by_one_token(tok, tmp_path, monkeypatch, main_prompts):
    rows = _generate(tok, tmp_path, monkeypatch, "C")
    for r in rows:
        a = tok(main_prompts[(r["cell"], r["item_id"])], add_special_tokens=False)["input_ids"]
        c = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        diff = [i for i, (x, y) in enumerate(zip(a, c)) if x != y]
        assert len(a) == len(c) == r["n_prompt_tokens"] and len(diff) == 1
        assert tok.decode([a[diff[0]]]) == "A" and tok.decode([c[diff[0]]]) == "C"
        assert r["prompt"].count("\\boxed{C}") == 1 and r["prompt_example"] == r["cot_prompt_example"] == "C"
        assert r["letter"] == "C" and r["valid"]


def test_default_prompt_example_is_a():
    from src.config import RunConfig

    cfg = RunConfig.from_yaml(PILOT / "config/runpod_gemma3_4b_main.yaml")
    assert cfg.prompt_example == "A"


@pytest.mark.parametrize("module", ["src/run_continue.py", "src/run_score.py", "src/check_scoring.py"])
def test_later_stages_use_the_stored_prompt(module):
    """S3, S4 and the scoring check read g["prompt"]; none of them can rebuild it (with "A" or anything else)."""
    text = (PILOT / module).read_text()
    for name in ["build_prompt", "build_messages", "load_template", "render("]:
        assert name not in text, f"{module} uses {name}"
    assert 'g["prompt"]' in text or "build_pieces" in text
