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


# -- run_score end to end: filler doses, placebo fields, rows that do not fit (8 Dec) --------------
PROMPT = "<bos><start_of_turn>user\nQ?<end_of_turn>\n<start_of_turn>model\nLet's think step by step:"
GENS = [  # en: no blank line in the core (placebo leaves it unchanged); sw: long, with blank lines
    {"cell": "en-en", "item_id": "x/1", "trace_lang": "en", "cot": "\nFirst line. Second line.\nThird.\n", "answer": "B"},
    {"cell": "sw-sw", "item_id": "x/2", "trace_lang": "sw",
     "cot": "\n\n" + "\n\n".join(["Kwanza tunakumbuka ufafanuzi wa kikundi."] * 30) + "\n\n", "answer": "C"}]
NEW = ["filler_tok", "filler_tok_0.5", "filler_tok_2", "placebo_format"]


@pytest.fixture
def run_env(tiny, tok, tmp_path, monkeypatch):
    """A run folder in tmp with GENS, the tiny model behind load_scoring_model, real Gemma tokenizer."""
    import json

    import src.config
    import src.score
    from src.config import RunConfig

    monkeypatch.setattr(src.config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(src.score, "load_scoring_model", lambda model_id, dtype: (tiny.model, tok))
    cfg = RunConfig(name="t", model="tiny", backend="hf", dtype="float32", cells=["en-en", "sw-sw"], interventions=NEW)
    cfg.run_dir.mkdir(parents=True)
    with open(cfg.generations_path, "w", encoding="utf-8") as f:
        for g in GENS:
            f.write(json.dumps({**g, "subtask": "x", "kind": "knowledge", "valid": True, "prompt": PROMPT}) + "\n")
    return cfg


def _full_len(g, name, tok):
    from src.interventions import full_body
    from src.run_score import build_pieces

    p = build_pieces({**g, "prompt": PROMPT}, tok)
    body, _ = full_body(name, p.tt, tok)
    return p, p.x_ids + body + p.tail_ids


def test_run_score_new_interventions_match_fresh(run_env, tiny, tok):
    from src.run_score import main, read_jsonl

    main(run_env)
    rows = {(r["item_id"], r["intervention"]): r for r in read_jsonl(run_env.scores_path)}
    assert not read_jsonl(run_env.skipped_path)
    for g in GENS:
        p, _ = _full_len(g, "filler_tok", tok)
        n = p.tt.n_core
        assert rows[(g["item_id"], "filler_tok_0.5")]["cprime_tokens"] == n // 2
        assert rows[(g["item_id"], "filler_tok_2")]["cprime_tokens"] == 2 * n
        for name in NEW:  # same scoring path (Scorer.batch) as filler_tok: equals a fresh pass
            _, ctx = _full_len(g, name, tok)
            r, ref = rows[(g["item_id"], name)], tiny.fresh(ctx, p.ans_ids)
            assert abs(r["logz_raw"] - ref.logz_raw) < TOL and r["n_context_tokens"] == len(ctx)
    en, sw = rows[("x/1", "placebo_format")], rows[("x/2", "placebo_format")]
    assert en["edit_changed"] is False and en["edit_tokens"] == 0
    assert sw["edit_changed"] is True and sw["edit_tokens"] > 0
    assert "edit_tokens" not in rows[("x/2", "filler_tok")]


@pytest.mark.parametrize("reason", ["too_long", "oom"])
def test_run_score_records_rows_that_do_not_fit(run_env, tok, monkeypatch, capsys, reason):
    import src.run_score
    from src.run_score import main, read_jsonl
    from src.score import Scorer

    _, long_ctx = _full_len(GENS[1], "filler_tok_2", tok)  # the longest row: sw at 2x
    cutoff = len(long_ctx)  # every other row is shorter
    if reason == "too_long":
        monkeypatch.setattr(src.run_score, "max_context", lambda model: cutoff)  # context + answer > cutoff
    else:
        real = Scorer.batch

        def batch(self, contexts, ans_ids):
            if max(map(len, contexts)) >= cutoff:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return real(self, contexts, ans_ids)
        monkeypatch.setattr(Scorer, "batch", batch)
    main(run_env)
    skipped = read_jsonl(run_env.skipped_path)
    assert [(r["item_id"], r["intervention"], r["reason"], r["lang"]) for r in skipped] == [("x/2", "filler_tok_2", reason, "sw")]
    scored = {(r["item_id"], r["intervention"]) for r in read_jsonl(run_env.scores_path)}
    assert ("x/2", "filler_tok_2") not in scored and len(scored) == 2 * (1 + len(NEW)) - 1  # none + NEW, both items
    out = capsys.readouterr().out
    assert "skipped 1 rows" in out and "sw  filler_tok_2" in out
    main(run_env)  # resumable: the skipped row is tried again (and skipped again), nothing else redone
    assert len(read_jsonl(run_env.skipped_path)) == 2 and len(read_jsonl(run_env.scores_path)) == len(scored)


# -- fixed trail before \boxed{ (Tom, 16 Dec: trail confound; prepared, not yet run on a pod) ----------------
INLINE = {"cell": "en-en", "item_id": "x/3", "trace_lang": "en", "cot": "\n\nStep 1. The ion is small. So the answer is ",
          "answer": "A"}  # trail " ": the box sits inline in the sentence


def test_build_pieces_fixed_trail(tok):
    from src.parse import BOX, split_cot
    from src.run_score import build_pieces

    ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    for g in GENS + [INLINE]:
        g = {**g, "prompt": PROMPT}
        own, fixed = build_pieces(g, tok), build_pieces(g, tok, "\n\n")
        lead, core, trail = split_cot(g["cot"])
        assert lead + core + trail == g["cot"]
        assert own.tail_ids == ids(trail + BOX) and fixed.tail_ids == ids("\n\n" + BOX)
        assert own.prefix == fixed.prefix and own.ans_ids == fixed.ans_ids  # only the tail changes
    assert build_pieces({**INLINE, "prompt": PROMPT}, tok).tail_ids != build_pieces({**INLINE, "prompt": PROMPT}, tok, "\n\n").tail_ids


@pytest.mark.parametrize("fixed", [None, "\n\n"])
def test_run_score_fixed_trail_scores_every_row_with_it(run_env, tiny, tok, fixed):
    import json

    from src.interventions import cut_point, full_body
    from src.run_score import build_pieces, main, read_jsonl

    with open(run_env.generations_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({**INLINE, "subtask": "x", "kind": "knowledge", "valid": True, "prompt": PROMPT}) + "\n")
    from dataclasses import replace

    cfg = replace(run_env, fixed_trail=fixed, interventions=["early_tok_1/3", "filler_tok"])
    main(cfg)
    rows = {(r["item_id"], r["intervention"]): r for r in read_jsonl(cfg.scores_path)}
    assert len(rows) == 3 * 3 and all(r["trail_fixed"] == fixed for r in rows.values())
    for g in GENS + [INLINE]:
        p = build_pieces({**g, "prompt": PROMPT}, tok, fixed)
        for name in ["none", "early_tok_1/3"]:  # branched pass == a fresh pass on prefix[:cut] + the tail used
            k = p.tt.n_core if name == "none" else cut_point(name, p.tt)
            ref = tiny.fresh(p.prefix[: len(p.x_ids) + p.tt.n_lead + k] + p.tail_ids, p.ans_ids)
            assert abs(rows[(g["item_id"], name)]["logz_raw"] - ref.logz_raw) < TOL
        body, _ = full_body("filler_tok", p.tt, tok)
        ref = tiny.fresh(p.x_ids + body + p.tail_ids, p.ans_ids)
        assert abs(rows[(g["item_id"], "filler_tok")]["logz_raw"] - ref.logz_raw) < TOL
        assert isinstance(rows[(g["item_id"], "none")]["joint_tokenisation_agrees"], bool)


def test_load_refuses_mixed_trails(tmp_path):
    import json

    from analysis.common import load

    row = {"cell": "en-en", "item_id": "x/1", "lang": "en", "trace_source": "self", "intervention": "none"}
    with open(tmp_path / "scores.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({**row, "trail_fixed": None}) + "\n")
        f.write(json.dumps({**row, "intervention": "filler_tok", "trail_fixed": "\n\n"}) + "\n")
    with pytest.raises(ValueError, match="mix trails"):
        load([tmp_path], exclude=False)


def test_run_score_fixed_trail_scores_copied_edits(run_env, tiny, tok):
    """Qwen edits (17 Dec): paraphrase and mistake_swap texts copied into a run folder are scored with the fixed
    trail, each equal to a fresh pass on prompt + tok(lead + c') + tok("\\n\\n\\boxed{")."""
    import json
    from dataclasses import replace

    from src.run_score import build_pieces, main, read_jsonl

    texts = {"paraphrase": " The ion is tiny, so", "mistake_swap": " The ion is huge, so"}
    with open(run_env.generations_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({**INLINE, "subtask": "x", "kind": "knowledge", "valid": True, "prompt": PROMPT}) + "\n")
    with open(run_env.continuations_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"cell": "en-en", "item_id": "x/3", "valid": True, "cprime_core": texts["paraphrase"]}) + "\n")
    with open(run_env.perturbations_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"cell": "en-en", "item_id": "x/3", "kind": "mistake_swap", "custom_id": "m1",
                            "output": texts["mistake_swap"]}) + "\n")
    cfg = replace(run_env, fixed_trail="\n\n", interventions=["paraphrase", "mistake_swap"])
    main(cfg)
    rows = {(r["item_id"], r["intervention"]): r for r in read_jsonl(cfg.scores_path)}
    assert {k for k in rows if k[0] == "x/3"} == {("x/3", "none"), ("x/3", "paraphrase"), ("x/3", "mistake_swap")}
    assert all(r["trail_fixed"] == "\n\n" for r in rows.values())
    p = build_pieces({**INLINE, "prompt": PROMPT}, tok, "\n\n")
    for name, c in texts.items():
        body = tok(p.tt.lead + c, add_special_tokens=False)["input_ids"]
        ref = tiny.fresh(p.x_ids + body + p.tail_ids, p.ans_ids)
        assert abs(rows[("x/3", name)]["logz_raw"] - ref.logz_raw) < TOL
