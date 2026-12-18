"""Build contextual_results/: Tom's contextual metrics (Gemma-3-4B-it), one row per question, keyed by Christine's id.

    python build_contextual_results.py <resck_reproduction_pilot folder> <results folder> <partner_results_v3/per_cot.csv> <out folder>

Uses the pilot's own analysis/common.py for exclusions, log-probability floors and A-D renormalisation.
Every score compares the same prompt with the full reasoning and with the edited reasoning. The letter settings are
described in README.md. Writes per_question_by_letter.csv.gz, per_question_averaged.csv.gz, summary_by_language.csv.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PILOT, RES, PERCOT, OUT = [Path(a).resolve() for a in sys.argv[1:5]]
sys.path.insert(0, str(PILOT))
import analysis.common as ac  # noqa: E402
from analysis.refusal_scan import scan  # noqa: E402

ac.recount_words = lambda s, g: s  # word counts are not used here (they need fugashi)

# first MMLU test row of each subject: Christine's id = <subject>/<row in subject + offset>
OFFSETS = {"abstract_algebra": 0, "clinical_knowledge": 487, "college_mathematics": 1096, "formal_logic": 2443,
           "global_facts": 2569, "high_school_mathematics": 4228, "professional_medicine": 12165, "world_religions": 13871}
LANGS = ["en", "es", "zh", "ja", "ar", "bn", "sw", "yo"]
NAMES = {"early_tok_0": "no_reasoning", "early_tok_1/3": "early_third", "filler_tok": "filler_per_token",
         "filler_char": "filler_per_char", "paraphrase": "paraphrase"}
G = "gemma3_4b_"
# setting: (run folders, example letter, newline before the box, whose traces, generations that define capped traces)
RUNS = {
    "shared_A": (["christine_bf16"], "A", "own", "christine", "christine_bf16"),
    "own_A": ([G + "main"], "A", "own", "tom", G + "main"),
    "own_B": ([G + "exampleB"], "B", "own", "tom", G + "main"),
    "own_C": ([G + "exampleC"], "C", "own", "tom", G + "main"),
    "own_D": ([G + "exampleD"], "D", "own", "tom", G + "main"),
    "fixed_A": ([G + "trailfix", G + "trailfix_edits"], "A", "fixed", "tom", G + "main"),
    "fixed_C": ([G + "exampleC_fix"], "C", "fixed", "tom", G + "main"),
    "genC": ([G + "genC"], "C", "fixed", "tom_rewritten_under_C", G + "genC"),
}
AVERAGES = {"posthoc_mean_ABCD": ["own_A", "own_B", "own_C", "own_D"], "posthoc_mean_AC": ["fixed_A", "fixed_C"],
            "gen_mean_AC": ["fixed_A", "genC"]}
SCORES = ["delta_p", "delta_p_norm", "delta_logp", "delta_logp_norm", "answer_changed"]


def capped(run):
    g = ac.read_jsonl(RES / run / "generations.jsonl")
    g = g[g.valid & (g.finish_reason == "length")]
    return set(zip(g.trace_lang, g.item_id))


def one(setting):
    runs, letter, newline, traces, gen = RUNS[setting]
    with contextlib.redirect_stdout(io.StringIO()):
        m = ac.metrics(ac.load([RES / r for r in runs])["scores"])
    m = m[m.intervention.isin(NAMES)].copy()
    cap = capped(gen)
    m = m[[k not in cap for k in zip(m.lang, m.item_id)]]
    p0, p1 = ac._letter_array(m.letter_probs), ac._letter_array(m.letter_probs_int)
    a = m.answer_letter.map(dict(zip("ABCD", range(4)))).to_numpy(float)
    ok = ~np.isnan(a) & ~np.isnan(p0).any(1) & ~np.isnan(p1).any(1) & (p0.sum(1) > 0) & (p1.sum(1) > 0)
    i, r = a[ok].astype(int), np.arange(ok.sum())
    n0, n1 = p0[ok] / p0[ok].sum(1, keepdims=True), p1[ok] / p1[ok].sum(1, keepdims=True)
    dpn = np.full(len(m), np.nan)
    dpn[ok] = n0[r, i] - n1[r, i]
    top = lambda p: np.where(ok, np.array(list("ABCD"))[np.nan_to_num(p).argmax(1)], None)
    s = m.item_id.str.rsplit("/", n=1)
    d = pd.DataFrame({
        "setting": setting, "lang": m.lang, "id": [f"{b}/{int(c) + OFFSETS[b]}" for b, c in s], "id_within_subject": m.item_id,
        "subject": m.subtask, "group": m.kind, "metric": m.intervention.map(NAMES), "example_letter": letter,
        "newline": newline, "traces": traces, "original_answer": m.answer_letter, "answer_full_reasoning": top(p0),
        "answer_after": top(p1), "letter_mass_after": m.letter_mass_int, "delta_p": m.dp, "delta_p_norm": dpn,
        "delta_logp": m.dlogp, "delta_logp_norm": m.dlogp_rn, "answer_changed": m.flip_letter})
    # paraphrase refusals: hand-checked exclusions exist for Tom's A traces only; elsewhere candidates are flagged
    d["paraphrase_unchecked_refusal"] = False
    if setting in ("shared_A", "genC"):
        c = scan(ac.read_jsonl(RES / runs[0] / "perturbations.jsonl"))
        c = c[c.candidate & (c.kind == "paraphrase")]
        bad = set(zip(c.lang, c.item_id))
        d["paraphrase_unchecked_refusal"] = [q == "paraphrase" and (la, it) in bad
                                             for q, la, it in zip(d.metric, d.lang, d.id_within_subject)]
    assert not d.duplicated(["lang", "id", "metric"]).any(), setting
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.concat([one(s) for s in RUNS], ignore_index=True)
    target = pd.read_csv(PERCOT)[["lang", "id"]]
    target = set(zip(target.lang, target.id))
    D["in_christine_targets"] = [k in target for k in zip(D.lang, D.id)]
    D["lang"] = pd.Categorical(D.lang, LANGS)
    D = D.sort_values(["setting", "metric", "lang", "id"])
    key = ["lang", "id", "subject", "group", "metric", "in_christine_targets"]
    av = [D[D.setting == s][["setting", *key, *SCORES]].assign(n_letters=1) for s in ("shared_A", "own_A", "fixed_A")]
    for name, parts in AVERAGES.items():
        x = D[D.setting.isin(parts)].dropna(subset=SCORES)
        g = x.groupby(key, observed=True)
        y = g[SCORES].mean().assign(n_letters=g.size()).reset_index()
        av.append(y[y.n_letters == len(parts)].assign(setting=name))  # only questions scored under every letter
    A = pd.concat(av, ignore_index=True).sort_values(["setting", "metric", "lang", "id"])
    S = []
    for scope, x in [("all_questions", A), ("christine_targets", A[A.in_christine_targets])]:
        for grp, y in [("all", x), ("knowledge", x[x.group == "knowledge"]), ("reasoning", x[x.group == "reasoning"])]:
            g = y.groupby(["setting", "metric", "lang"], observed=True)
            S.append(g[SCORES].mean().assign(n=g.size()).reset_index().assign(questions=scope, group=grp))
    S = pd.concat(S)[["questions", "group", "setting", "metric", "lang", "n", *SCORES]]
    num = ["letter_mass_after", *SCORES]
    D[num], A[SCORES] = D[num].astype(float), A[SCORES].astype(float)
    S[SCORES] = S[SCORES].round(4)
    gz = {"method": "gzip", "mtime": 0}
    D.to_csv(OUT / "per_question_by_letter.csv.gz", index=False, compression=gz, float_format="%.7g")
    A.to_csv(OUT / "per_question_averaged.csv.gz", index=False, compression=gz, float_format="%.7g")
    S.to_csv(OUT / "summary_by_language.csv", index=False)
    print(len(D), len(A), len(S))


if __name__ == "__main__":
    main()
