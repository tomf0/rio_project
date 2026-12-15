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
    monkeypatch.setattr("src.config.RESULTS_DIR", tmp_path / "results")  # results go to tmp_path/results/t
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


def test_regen_placebo_continues_the_edited_prefix(tmp_path, monkeypatch, tok):
    """Run brief 15 Dec, A5: the prefix is paraphrase's input text (first floor(0.75 n_c) core tokens) with
    blank-line runs collapsed; a prefix with no blank line is not continued but logged; paraphrase rows and
    regen_placebo rows live side by side (kind), and S4 reads both."""
    import json

    from src import run_continue
    from src.config import RunConfig
    from src.generate import Generation
    from src.interventions import placebo_text
    from src.run_perturb import request_texts
    from src.run_score import external_texts

    seen = []

    class Fake:
        tokenizer = tok

        def generate_ids(self, prompts):
            seen.extend(prompts)
            return [Generation(text=" Done.\n\n\\boxed{B}", n_tokens=5, finish_reason="eos") for _ in prompts]

    monkeypatch.setattr(run_continue, "make_backend", lambda gcfg: Fake())
    monkeypatch.setattr("src.config.RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: tok)
    cfg = RunConfig.from_yaml("config/local_gemma3_1b_v2.yaml", ["name=t", "interventions=[regen_placebo, paraphrase]"])
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    blank = "\n\n" + "\n\n".join(["We recall the rule for this group."] * 8) + "\n\nSo B.\n\n"
    flat = "\n\n" + " ".join(["We recall the rule for this group."] * 8) + " So B.\n\n"
    prompt = "<bos><start_of_turn>user\nQ?<end_of_turn>\n<start_of_turn>model\n"
    gens = [{"cell": "en-en", "item_id": i, "valid": True, "trace_lang": "en", "letter": "B", "prompt": prompt, "cot": c}
            for i, c in (("blank", blank), ("flat", flat))]
    pert = [{"cell": "en-en", "item_id": "blank", "kind": "paraphrase", "output": "We reason."}]
    for path, rows in [(cfg.generations_path, gens), (cfg.perturbations_path, pert)]:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    run_continue.main(cfg)
    rows = {(r["item_id"], r["kind"]): r for r in map(json.loads, open(cfg.continuations_path))}
    assert set(rows) == {("blank", "paraphrase"), ("blank", "regen_placebo"), ("flat", "regen_placebo")}
    want = placebo_text(request_texts(gens[0], tok, 0.75)["paraphrase"])
    r = rows[("blank", "regen_placebo")]
    assert r["valid"] and r["paraphrased"] == want and "\n\n" not in want and r["cprime_core"] == want + " Done."
    assert not rows[("flat", "regen_placebo")]["valid"] and rows[("flat", "regen_placebo")]["invalid_reason"] == "edit unchanged"
    assert tok(prompt, add_special_tokens=False)["input_ids"] + tok("\n\n" + want, add_special_tokens=False)["input_ids"] in seen
    ext = external_texts(cfg)
    assert ext[("en-en", "blank")] == {"paraphrase": "We reason. Done.", "regen_placebo": want + " Done."}
    n = len(open(cfg.continuations_path).readlines())
    run_continue.main(cfg)  # resumable: nothing left to do
    assert len(open(cfg.continuations_path).readlines()) == n
