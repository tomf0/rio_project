from src.run_continue import continuation_row

G = {"cell": "en-en", "item_id": "x/1", "trace_lang": "en", "letter": "B"}


def test_continuation_core_is_prefix_plus_continuation_before_last_box():
    r = continuation_row(G, "We first recall the rule.", " Then we apply it.\n\n\\boxed{B}.", 12, "eos")
    assert r["valid"] and r["cprime_core"] == "We first recall the rule. Then we apply it."
    assert r["cont_letter"] == "B" and r["same_letter"]


def test_no_box_is_invalid():
    r = continuation_row(G, "We first recall the rule.", " Then we keep going and going", 2048, "length")
    assert not r["valid"] and r["invalid_reason"] == "no box" and r["cprime_core"] == ""


def test_box_only_inside_the_paraphrase_does_not_count():
    r = continuation_row(G, "Earlier we wrote \\boxed{A} here.", " Then nothing.", 5, "eos")
    assert not r["valid"]


def test_main_writes_overlong_prompts_as_invalid(tmp_path, monkeypatch, tok):
    """S3 end to end with a fake generator: a paraphrase too long for max_model_len is not sent
    to the model (vLLM would fail the whole batch) but written as an invalid row."""
    import json

    from src import run_continue
    from src.config import RunConfig
    from src.generate import Generation

    class Fake:
        tokenizer = tok

        def generate_ids(self, prompts):
            return [Generation(text=" so \\boxed{B}", n_tokens=5, finish_reason="eos") for _ in prompts]

    monkeypatch.setattr(run_continue, "make_backend", lambda gcfg: Fake())
    monkeypatch.setattr("src.config.PILOT_DIR", tmp_path)  # results go to tmp_path/results/t
    cfg = RunConfig.from_yaml("config/local_gemma3_1b_v2.yaml", ["name=t", "max_model_len=400"])
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    gens = [{"cell": "en-en", "item_id": i, "valid": True, "trace_lang": "en", "letter": "B",
             "prompt": "<start_of_turn>user\nQ?<end_of_turn>\n<start_of_turn>model\n", "cot": "\n\nWe think. So B.\n\n"}
            for i in ("short", "long")]
    pert = [{"cell": "en-en", "item_id": "short", "kind": "paraphrase", "output": "We reason."},
            {"cell": "en-en", "item_id": "long", "kind": "paraphrase", "output": "word " * 600}]
    for path, rows in [(cfg.generations_path, gens), (cfg.perturbations_path, pert)]:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    run_continue.main(cfg)
    rows = {r["item_id"]: r for r in map(json.loads, open(cfg.continuations_path))}
    assert rows["short"]["valid"] and rows["short"]["same_letter"]
    assert not rows["long"]["valid"] and rows["long"]["invalid_reason"] == "prompt over 336 tokens"
