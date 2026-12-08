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
GEMMA_LETTERS = {"A": 236776, "B": 236799, "C": 236780, "D": 236796}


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

    class Tok:  # the Scorer only needs decode(), pad_token_id and the letters' ids (Gemma's)
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [GEMMA_LETTERS[text]]}

        def decode(self, ids):
            return str(ids)

    return Scorer(model, Tok())


def _rand(n, seed):
    r = random.Random(seed)
    return [2] + [r.randrange(3, 5000) for _ in range(n - 1)]


def _close(a, b):
    assert abs(a.logz_raw - b.logz_raw) < TOL and abs(a.p_first - b.p_first) < TOL
    assert abs(a.p_rival - b.p_rival) < TOL and a.n_context_tokens == b.n_context_tokens
    assert max(abs(x - y) for x, y in zip(a.letter_probs, b.letter_probs)) < TOL
    assert abs(a.letter_mass - b.letter_mass) < TOL and a.answer_letter == b.answer_letter
    # top-20 probabilities (not ids: near-ties may swap order between the code paths)
    assert max(abs(x[2] - y[2]) for x, y in zip(a.top20, b.top20)) < TOL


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


# -- letter probabilities at the first answer position (CONTROLS.md, 8 Dec) ----------------------
def test_letter_fields(tiny):
    prefix = _rand(30, 3)
    for ans, letter in [([GEMMA_LETTERS["C"]], "C"), ([236779], None), ([GEMMA_LETTERS["A"], 102], "A")]:
        s = tiny.fresh(prefix, ans)
        assert len(s.letter_probs) == 4 and s.answer_letter == letter
        assert s.letter_mass == pytest.approx(sum(s.letter_probs), abs=1e-12)
        if letter:  # P(a) among the four is the same number as p_first
            assert s.letter_probs["ABCD".index(letter)] == s.p_first
        probs = [p for _, _, p in s.top20]
        assert len(s.top20) == 20 and probs == sorted(probs, reverse=True)
        assert probs[0] >= max(s.p_first, s.p_rival) - 1e-12  # the top token is the most probable
        # any letter at least as probable as the 20th token must be in the top 20
        ids = {i for i, _, _ in s.top20}
        assert all(lid in ids for lid, p in zip(GEMMA_LETTERS.values(), s.letter_probs) if p > probs[-1])


def test_letter_fields_match_a_direct_softmax(tiny):
    """letter_probs are read from the same full-vocabulary fp32 softmax as p_first."""
    prefix, ans = _rand(25, 4), [GEMMA_LETTERS["B"]]
    s = tiny.fresh(prefix, ans)
    with torch.inference_mode():
        logits = tiny.model(input_ids=torch.tensor([prefix]), use_cache=False).logits[0, -1].float()
    p = torch.softmax(logits, -1)
    assert max(abs(float(p[i]) - x) for i, x in zip(GEMMA_LETTERS.values(), s.letter_probs)) < TOL


def test_letter_token_ids_rejects_multitoken_letters():
    from src.score import letter_token_ids

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [5, 6] if text == "C" else [1]}

    with pytest.raises(ValueError, match="'C' is 2 tokens"):
        letter_token_ids(Tok())


@pytest.mark.parametrize("model_id", ["google/gemma-3-4b-it", "Qwen/Qwen3-4B-Instruct-2507"])
def test_letters_are_single_tokens(model_id):
    """Both models of the main runs: each letter is one token on its own AND inside "\\boxed{L}"
    (the answer is tokenised separately, so the letter must not merge with "{" in the model's own
    generations either)."""
    from transformers import AutoTokenizer

    from src.score import letter_token_ids

    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except OSError:
        pytest.skip(f"{model_id} tokenizer not cached")
    ids = letter_token_ids(tok)
    assert len(set(ids)) == 4
    for L, i in zip("ABCD", ids):
        joint = tok("\\boxed{" + L + "}", add_special_tokens=False)["input_ids"]
        assert i in joint and tok.decode(joint[joint.index(i) - 1]) == "{"
