"""Scoring speed-ups give the same numbers as a fresh pass (PILOT_PLAN_v2 5.3, 8).

Runs on a TINY random-weight copy of the Gemma-3-4B architecture (Gemma3ForConditionalGeneration
from the cached 4B config, 4 layers, sliding window 16), so the 4B code path, including the
sliding-window layers and crops past the window, is exercised on CPU in seconds. The same checks
on real weights are in src/check_scoring.py (1B locally, 4B in the Kaggle smoke run).
"""

import random

import pytest

torch = pytest.importorskip("torch")

TOL = 1e-4  # fp32, random weights


@pytest.fixture(scope="module")
def tiny():
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        try:
            cfg = AutoConfig.from_pretrained("google/gemma-3-4b-it", local_files_only=True)
        except OSError:  # not cached (Kaggle): download the config only
            cfg = AutoConfig.from_pretrained("google/gemma-3-4b-it")
    except Exception as e:
        pytest.skip(f"4B config not cached: {e}")
    t = cfg.text_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 4
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 2, 1, 32
    t.sliding_window, t.layer_types = 16, ["sliding_attention"] * 3 + ["full_attention"]
    v = cfg.vision_config
    v.hidden_size, v.intermediate_size, v.num_hidden_layers, v.num_attention_heads = 32, 64, 1, 2
    v.image_size, v.patch_size = 64, 4
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    assert type(model).__name__ == "Gemma3ForConditionalGeneration"
    from src.score import Scorer

    class Tok:  # the Scorer only needs decode() and pad_token_id
        pad_token_id = 0

        def decode(self, ids):
            return str(ids)

    return Scorer(model, Tok())


def _rand(n, seed):
    r = random.Random(seed)
    return [2] + [r.randrange(3, 5000) for _ in range(n - 1)]


def _close(a, b):
    assert abs(a.logz_raw - b.logz_raw) < TOL and abs(a.p_first - b.p_first) < TOL
    assert abs(a.p_rival - b.p_rival) < TOL and a.n_context_tokens == b.n_context_tokens


def test_branch_equals_fresh_across_the_sliding_window(tiny):
    prefix, tail, ans = _rand(70, 1), [17, 18, 19], [236776]  # 70 >> window 16
    cuts = [70, 52, 33, 20, 16, 15, 9, 1]  # crops from beyond the window to inside it
    branched = tiny.branch(prefix, cuts, tail, ans)
    for L, s in zip(cuts, branched):
        _close(s, tiny.fresh(prefix[:L] + tail, ans))


def test_branch_with_multitoken_answer(tiny):
    prefix, tail, ans = _rand(40, 2), [17], [101, 102, 103]
    for L, s in zip([40, 13], tiny.branch(prefix, [40, 13], tail, ans)):
        _close(s, tiny.fresh(prefix[:L] + tail, ans))


def test_branch_rejects_bad_cuts(tiny):
    with pytest.raises(ValueError):
        tiny.branch([2, 5], [0], [7], [9])


def test_batch_equals_fresh(tiny):
    contexts = [_rand(n, n) for n in (5, 23, 41, 64)]  # very different lengths: lots of padding
    answers = [[236776], [236779], [236776], [236780]]
    for c, a, s in zip(contexts, answers, tiny.batch(contexts, answers)):
        _close(s, tiny.fresh(c, a))


def test_batch_needs_equal_answer_lengths(tiny):
    with pytest.raises(ValueError):
        tiny.batch([[2, 3], [2, 4]], [[5], [5, 6]])


def test_interleave_round_robins_cells():
    from src.run_score import interleave

    gens = [{"cell": c, "item_id": i} for c in ["en-en", "zh-zh", "bn-bn"] for i in range(3)]
    assert [g["cell"] for g in interleave(gens)][:4] == ["en-en", "zh-zh", "bn-bn", "en-en"]
    assert sorted(map(str, interleave(gens))) == sorted(map(str, gens))
