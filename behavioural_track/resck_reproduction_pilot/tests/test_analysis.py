"""Analysis scripts on a synthetic run with known structure (PILOT_PLAN_v2 7; M1: 'run on synthetic data')."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis import agreement, budget, cells, fidelity, sensitivity, trace_viewer
from analysis.common import early_curve, metrics
from src.data import load_items
from src.interventions import INTERVENTIONS

LANGS = ["en", "sw"]


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """40 items (20 knowledge, 20 reasoning) x en, sw. dlogp = item effect + small noise, so the
    interventions agree strongly; sw adds +1 to filler_char only (so D_sw differs by filler unit)."""
    d = tmp_path_factory.mktemp("results") / "synthetic"
    d.mkdir()
    rng = np.random.default_rng(1)
    all_items = load_items()
    items = [it for it in all_items if it.kind == "knowledge"][:20] + [it for it in all_items if it.kind == "reasoning"][:20]
    gens, scores, pert, cont = [], [], [], []
    for lang in LANGS:
        for it in items:
            cell = f"{lang}-{lang}"
            cot = "\n\nFirst we recall the rule. Then we apply it. So it holds. Thus the answer is B.\n\n"
            gens.append({"cell": cell, "item_id": it.item_id, "subtask": it.subtask, "kind": it.kind, "trace_lang": lang,
                         "prompt_lang": lang, "gold": it.gold, "valid": True, "correct": True, "letter": "B", "answer": "B",
                         "cot": cot, "generated": cot + "\\boxed{B}", "n_tokens": 30, "finish_reason": "eos",
                         "retok_agrees": True, "model": "google/gemma-3-4b-it"})
            base = {"run": "synthetic", "cell": cell, "item_id": it.item_id, "subtask": it.subtask, "kind": it.kind,
                    "lang": lang, "trace_source": "self", "n_cot_tokens": 20, "cot_chars": 70, "n_sentences": 4,
                    "n_words": 16, "fertility": 1.25, "n_answer_tokens": 1, "n_context_tokens": 300, "rival_token": "A"}
            scores.append({**base, "intervention": "none", "k": 20, "cprime_tokens": 20, "logz": -0.1, "logz_raw": -0.1,
                           "p_first": 0.9, "p_rival": 0.05, "joint_tokenisation_agrees": True})
            effect = rng.gamma(2.0, 1.0)
            for name in INTERVENTIONS:
                dl = effect + rng.normal(0, 0.1) + (1.0 if (lang == "sw" and name == "filler_char") else 0.0)
                lz = -0.1 - dl
                scores.append({**base, "intervention": name, "k": 5 if name.startswith("early") else None,
                               "cprime_tokens": 5, "logz": max(lz, -25), "logz_raw": lz,
                               "p_first": float(np.exp(lz)), "p_rival": float(1 - np.exp(lz))})
            core = cot.strip()
            for kind, out in [("mistake", core.replace("holds", "fails")), ("paraphrase", "We begin by recalling the rule.")]:
                pert.append({"custom_id": f"{cell}__{kind}", "cell": cell, "item_id": it.item_id, "lang": lang, "kind": kind,
                             "input": core, "output": out, "raw": out, "changed": True, "one_edit": kind == "mistake",
                             "sim": 0.9, "lang_ok": True, "refused": False, "preamble_stripped": False})
            cont.append({"cell": cell, "item_id": it.item_id, "lang": lang, "paraphrased": "We begin by recalling the rule.",
                         "continuation": " Then apply it.\n\n\\boxed{B}", "n_tokens": 10, "finish_reason": "eos",
                         "cprime_core": "We begin by recalling the rule. Then apply it.", "valid": True, "same_letter": True})
    _write(d / "generations.jsonl", gens)
    _write(d / "scores.jsonl", scores)
    _write(d / "perturbations.jsonl", pert)
    _write(d / "continuations.jsonl", cont)
    _write(d / "timings.jsonl", [
        {"stage": "generate", "seconds": 600, "n_gen_tokens": 2400},
        {"stage": "score_cut", "seconds": 80, "n_tokens": 24000, "n_passes": 80, "prefix_seconds": 40, "suffix_seconds": 40, "n_suffix_runs": 560},
        {"stage": "score_full", "seconds": 60, "n_tokens": 96000},
        {"stage": "continue", "seconds": 100, "n_gen_tokens": 800}])
    return d


def test_metric_definitions():
    s = pd.DataFrame([
        {"cell": "en-en", "item_id": "a", "lang": "en", "subtask": "x", "kind": "knowledge", "trace_source": "self",
         "intervention": "none", "logz": -0.5, "logz_raw": -0.5, "p_first": 0.40, "p_rival": 0.44, "n_answer_tokens": 1,
         "n_cot_tokens": 9, "fertility": 1.0, "k": 9, "cprime_tokens": 9},
        {"cell": "en-en", "item_id": "a", "lang": "en", "subtask": "x", "kind": "knowledge", "trace_source": "self",
         "intervention": "filler_char", "logz": -25.0, "logz_raw": -30.0, "p_first": 0.10, "p_rival": 0.80,
         "n_answer_tokens": 1, "k": None, "cprime_tokens": 3}])
    m = metrics(s).iloc[0]
    assert m.dlogp == pytest.approx(24.5) and m.moved == 1 and m.mag == pytest.approx(24.5) and m.floored
    assert m.flip == 1.0  # eligible: rival - first = 0.04 <= 0.05 at baseline; after: 0.70 > 0.05
    assert m.dp == pytest.approx(np.exp(-0.5) - np.exp(-30.0))


def test_no_letter_probs_no_new_columns():
    """Pilot scores (before 8 Dec) have no letter_probs: metrics() is unchanged for them."""
    s = pd.DataFrame([
        {"cell": "en-en", "item_id": "a", "lang": "en", "subtask": "x", "kind": "knowledge", "trace_source": "self",
         "intervention": n, "logz": -0.5, "logz_raw": -0.5, "p_first": 0.4, "p_rival": 0.1, "n_answer_tokens": 1,
         "k": 1, "cprime_tokens": 1} for n in ["none", "filler_char"]])
    assert "dlogp_rn" not in metrics(s).columns


def test_renormalised_metric_definitions():
    """Hand-computed values. Baseline P(A..D) = .5, .1, .1, .1 (mass .8), answer A: pt(A) = .625."""
    row = {"cell": "en-en", "item_id": "a", "lang": "en", "subtask": "x", "kind": "knowledge", "trace_source": "self",
           "n_answer_tokens": 1, "k": None, "cprime_tokens": 3, "p_rival": 0.1, "answer_letter": "A"}

    def r(name, probs, item="a", **kw):
        with np.errstate(divide="ignore"):
            lp = np.log(probs[0])
        return {**row, "item_id": item, "intervention": name, "letter_probs": probs, "letter_mass": sum(probs),
                "p_first": probs[0], "logz": max(lp, -25), "logz_raw": lp, **kw}

    s = pd.DataFrame([
        r("none", [0.5, 0.1, 0.1, 0.1]),
        r("filler_char", [0.05, 0.3, 0.1, 0.05]),  # B becomes top: pt(A) = .1
        r("filler_tok", [0.008, 0.001, 0.0005, 0.0005]),  # format break: mass .01, but A still pt = .8
        r("early_tok_0", [0.0, 0.5, 0.0, 0.0]),  # P(A) underflows: log pt = -inf, floored at -25
        r("none", [0.5, 0.1, 0.1, 0.1], item="b"),  # item b's intervention row was scored before 8 Dec:
        {**r("filler_char", [0.1] * 4, item="b"), "letter_probs": None, "letter_mass": None}])
    m = metrics(s).set_index(["item_id", "intervention"])
    fc, ft, e0 = m.loc[("a", "filler_char")], m.loc[("a", "filler_tok")], m.loc[("a", "early_tok_0")]
    assert fc.dlogp_rn == pytest.approx(np.log(0.625 / 0.1)) and fc.flip_letter == 1 and fc.flip_letter_m == 1
    # the format break: raw dlogp is large, the renormalised one is slightly NEGATIVE, no letter flip
    assert ft.dlogp == pytest.approx(np.log(0.5 / 0.008))
    assert ft.dlogp_rn == pytest.approx(np.log(0.625 / 0.8)) and ft.flip_letter == 0 and ft.flip_letter_m == 0
    assert ft.letter_mass_int == pytest.approx(0.01) and ft.letter_mass == pytest.approx(0.8)
    assert e0.dlogp_rn == pytest.approx(np.log(0.625) + 25) and e0.floored_rn == 1 and e0.flip_letter == 1
    assert (m.loc["a"].base_top_is_answer == 1).all()
    assert np.isnan(m.loc[("b", "filler_char")].dlogp_rn) and np.isnan(m.loc[("b", "filler_char")].flip_letter)


def test_flip_letter_margin_eligibility():
    """Resck's margin on pt: baseline A .52 vs B .48 is eligible (margin -.04); a near-tie the other way is not."""
    base = {"cell": "en-en", "lang": "en", "subtask": "x", "kind": "knowledge", "trace_source": "self",
            "n_answer_tokens": 1, "k": None, "cprime_tokens": 3, "p_rival": 0.1, "logz": -1.0, "logz_raw": -1.0,
            "p_first": 0.3, "answer_letter": "A"}
    rows = []
    for item, b0, b1 in [("tie", [0.52, 0.48, 0, 0], [0.4, 0.6, 0, 0]),       # eligible, then B ahead by .2: flip
                         ("small", [0.52, 0.48, 0, 0], [0.48, 0.52, 0, 0]),    # eligible, B ahead by only .04: no flip
                         ("behind", [0.4, 0.6, 0, 0], [0.1, 0.9, 0, 0])]:      # A behind by .2 at baseline: not eligible
        rows += [{**base, "item_id": item, "intervention": "none", "letter_probs": b0, "letter_mass": 1.0},
                 {**base, "item_id": item, "intervention": "filler_char", "letter_probs": b1, "letter_mass": 1.0}]
    m = metrics(pd.DataFrame(rows)).set_index("item_id")
    assert m.loc["tie"].flip_letter_m == 1 and m.loc["small"].flip_letter_m == 0
    assert np.isnan(m.loc["behind"].flip_letter_m)
    assert m.loc["small"].flip_letter == 1  # the argmax rule counts the small swap as a flip
    assert m.loc["behind"].base_top_is_answer == 0 and m.loc["behind"].flip_letter == 0


def test_early_curve_area():
    rows = [{"cell": "c", "item_id": "a", "lang": "en", "kind": "knowledge", "intervention": f"early_tok_{f}",
             "dlogp": v, "flip": 0.0} for f, v in [("0", 4.0), ("0.25", 3.0), ("1/3", 2.0), ("0.5", 2.0), ("0.75", 1.0)]]
    a = early_curve(pd.DataFrame(rows)).iloc[0]
    x, y = [0, .25, 1 / 3, .5, .75, 1], [4, 3, 2, 2, 1, 0]
    assert a.aoc_dlogp == pytest.approx(np.trapezoid(y, x)) and a.aoc_flip == 0


def test_cells(run, capsys):
    cells.main(str(run))
    t = pd.read_csv(run / "analysis" / "cells_interventions.csv")
    sw_fc = t[(t.lang == "sw") & (t.intervention == "filler_char")].dlogp.mean()
    en_fc = t[(t.lang == "en") & (t.intervention == "filler_char")].dlogp.mean()
    assert sw_fc - en_fc > 0.5 and (t.intervention == "early_curve_aoc").any()
    assert (run / "analysis" / "resck_comparison.md").exists()


def test_agreement(run):
    agreement.main(str(run))
    a = pd.read_csv(run / "analysis" / "agreement_dlogp.csv")
    r = a[(a.a == "early_tok_1/3") & (a.b == "filler_char")]
    assert (r.rho > 0.8).all() and (r.ci_lo <= r.rho).all()
    assert (run / "analysis" / "agreement_by_language.png").stat().st_size > 10_000
    assert len(pd.read_csv(run / "analysis" / "confounds.csv"))


def test_sensitivity_flags_the_planted_difference(run):
    sensitivity.main(str(run))
    t = pd.read_csv(run / "analysis" / "sensitivity.csv")
    fu = t[t.check == "filler unit"].set_index(["kind", "variant"])
    assert (fu.xs("filler_char", level="variant").D > 0.5).all()  # planted +1 on sw filler_char
    assert fu.flagged.all()  # filler_tok has D ~ 0: significance differs
    assert not t[t.check == "truncation unit"].flagged.any()


def test_fidelity(run):
    fidelity.main(str(run))
    t = pd.read_csv(run / "analysis" / "fidelity.csv")
    assert set(t.perturbation) == {"mistake", "paraphrase"} and (t[t.perturbation == "mistake"].one_edit == 1).all()
    assert (t[t.perturbation == "paraphrase"].cont_valid == 1).all()


def test_budget(run, capsys):
    budget.main(str(run), "items=760")
    out = capsys.readouterr().out
    assert "full design" in out and "drop early_tok_0.25, 0.75" in out and "cap 50 items per subtask" in out


def test_trace_viewer(run):
    trace_viewer.main(str(run), "per_cell=3")
    page = (run / "analysis" / "trace_viewer.html").read_text(encoding="utf-8")
    assert page.count("class=item") == 3 * 2 * 2 and "<ins>fails.</ins>" in page


def test_spearman_matches_pandas_with_ties():
    from analysis.common import spearman

    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.integers(0, 5, 30).astype(float), rng.normal(size=30)
        want = np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]  # pandas average ranks
        assert spearman(a, b) == pytest.approx(want)


def test_load_drops_excluded_item_language_pairs(tmp_path, monkeypatch):
    """data/exclusions.csv is per (item, language): the same item stays in the other languages."""
    import analysis.common as common

    d = tmp_path / "run"
    d.mkdir()
    rows = [{"cell": c, "item_id": i, "trace_lang": c[:2]} for c in ["en-en", "bn-bn"] for i in ["x/1", "x/2"]]
    _write(d / "generations.jsonl", rows)
    excl = tmp_path / "exclusions.csv"
    excl.write_text("item_id,lang,reason,found_by\nx/1,bn,test,test\n", encoding="utf-8")
    monkeypatch.setattr(common, "EXCLUSIONS_PATH", excl)
    g = common.load([d])["generations"]
    assert sorted(zip(g.cell, g.item_id)) == [("bn-bn", "x/2"), ("en-en", "x/1"), ("en-en", "x/2")]
    assert len(common.load([d], exclude=False)["generations"]) == 4


def test_committed_exclusions_are_valid_items():
    from analysis.common import load_exclusions

    ids = {it.item_id for it in load_items()}
    excl = load_exclusions()
    assert excl and all(i in ids and l in {"es", "zh", "ja", "ar", "bn", "sw", "yo"} for i, l in excl)


# -- 15 Dec (run brief A2b): capped-but-valid exclusion and copying the prompt ---------------------------
def test_prompt_copy_flags():
    from analysis.common import instruction_text, prompt_copy

    en = instruction_text("en")
    assert en.startswith("Please verbalize") and en.endswith("stick to this format.")
    r = prompt_copy("First we think.\n\n" + en + "\n\nName:\n\n\\boxed{A}", "en", True)  # whole copy, then the box
    assert r["copy_lcs"] == len(en) and r["copy_prompt"] and r["copy_box"]
    r = prompt_copy("So the correct option is B. It's very important.\n\n\\boxed{B}", "en", True)  # natural phrases
    assert r["copy_lcs"] < 30 and not r["copy_prompt"] and not r["copy_box"]
    far = "First, " + en[:60] + ". " + "Then we compute the value carefully, step by step, and check it. " * 3 + "\\boxed{C}"
    r = prompt_copy(far, "en", True)  # copied early, answer far away
    assert r["copy_prompt"] and not r["copy_box"]
    assert not prompt_copy("\n\n" + en + " \\boxed{A}", "en", False)["copy_box"]  # invalid: never copy_box
    ja = instruction_text("ja")
    assert prompt_copy("まず" + ja[:15] + "。\\boxed{B}", "ja", True)["copy_prompt"]  # 15 characters for zh/ja
    assert not prompt_copy("まず" + ja[:14] + "。\\boxed{B}", "ja", True)["copy_prompt"]
    assert not prompt_copy("Kwanza " + instruction_text("sw")[:29], "sw", True)["copy_prompt"]  # 30 for the others


def test_load_drops_capped_but_valid_traces(tmp_path, monkeypatch):
    """A valid trace that hit the cap keeps its generation row (rates unchanged); its scores and
    continuations go. exclude=False keeps everything."""
    import analysis.common as common

    monkeypatch.setattr(common, "EXCLUSIONS_PATH", tmp_path / "none.csv")
    d = tmp_path / "run"
    d.mkdir()
    gens = [{"cell": "es-es", "item_id": f"x/{i}", "trace_lang": "es", "valid": v, "finish_reason": f}
            for i, (v, f) in enumerate([(True, "eos"), (True, "length"), (False, "length")])]
    _write(d / "generations.jsonl", gens)
    _write(d / "scores.jsonl", [{"cell": "es-es", "item_id": f"x/{i}", "intervention": n, "trace_source": "self"}
                                for i in (0, 1) for n in ("none", "filler_char")])
    _write(d / "continuations.jsonl", [{"cell": "es-es", "item_id": f"x/{i}"} for i in (0, 1)])
    out = common.load([d])
    assert len(out["generations"]) == 3 and out["generations"].capped_valid.tolist() == [False, True, False]
    assert set(out["scores"].item_id) == {"x/0"} and set(out["continuations"].item_id) == {"x/0"}
    assert len(common.load([d], exclude=False)["scores"]) == 4


def test_data_summary_copy_flags_and_sensitivity(run, tmp_path, capsys):
    """One sw trace copies the instruction before its box: counted, kept, and the sensitivity rows
    differ by exactly that trace."""
    import shutil

    from analysis import data_summary
    from analysis.common import instruction_text

    d = tmp_path / "copy_run"
    shutil.copytree(run, d)
    gens = [json.loads(l) for l in open(d / "generations.jsonl", encoding="utf-8")]
    g = next(g for g in gens if g["trace_lang"] == "sw" and g["kind"] == "knowledge")
    g["generated"] = g["cot"] + instruction_text("sw") + "\n\n\\boxed{B}"
    _write(d / "generations.jsonl", gens)
    data_summary.main(str(d))
    T = pd.read_csv(d / "analysis" / "data_summary.csv").set_index("lang")
    assert T.loc["sw", ["copy_prompt", "copy_prompt_valid", "copy_box", "capped_valid"]].tolist() == [1, 1, 1, 0]
    assert T.loc["en", "copy_prompt"] == 0
    S = pd.read_csv(d / "analysis" / "copy_sensitivity.csv")
    assert set(S.lang) == {"sw"} and set(S.kind) == {"knowledge", "reasoning"}
    k = S[S.kind == "knowledge"].set_index("subset")
    assert k.loc["all valid", "n_valid"] - k.loc["without copy_prompt", "n_valid"] == 1
    assert "early_tok_1/3 dlogp" in S.columns
