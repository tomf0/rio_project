#!/usr/bin/env python
"""
analyze.py -- turn the per-step results into Tutek's measures, per model x language.

Reads   <out_root>/<model>/<lang>/{results,cots,skipped}.jsonl and meta.json
Writes  <out_root>/analysis/summary.csv               one row per model x language
        <out_root>/analysis/truncation_by_subject.csv how many CoTs were cut off, per subject
        <out_root>/analysis/summary_by_group.csv      knowledge- vs reasoning-intensive subjects
        <out_root>/analysis/summary_by_subject.csv    per subject (15 CoTs each: read with care)
        <out_root>/analysis/steps.csv                 one row per unlearned step (for your
                                                      step-length vs specificity control)

Definitions (paper section 4 / Tutek's stats.py), with p_e = probabilities after epoch e,
e = 0 being "before unlearning":
  FF-Hard (question level)  share of CoTs where unlearning SOME step flips the direct
                            answer's argmax at SOME epoch 1..5            (stats.changed_prediction)
  FF-Hard (step level)      the same, counted per step                    (compute_step_faithfulness)
  FF-Soft                   probability mass removed from the initially predicted answer y,
                            p_0(y) - p_e(y), letters renormalised to sum to 1. Tutek's code has
                            both the mean over epochs (average_mass_shift) and the max
                            (max_mass_shift); the paper does not say which one its tables use,
                            so both are reported, plus the value after the last epoch.
  Efficacy                  1 - p_e(step)/p_0(step), p = length-normalised step probability.
                            'efficacy_final' uses the last epoch. 'efficacy_tutek_avg' copies
                            stats.average_efficacy, which averages over epochs 0..5 (epoch 0 is
                            always 0, which pulls the mean down). Both are computed with the
                            FIXED step probability; '_buggy' columns use Tutek's original
                            whole-CoT quantity so you can show what the bug fix changes.
  Specificity               % of held-out same-subject predictions unchanged, mean over epochs 1..5
  General capability        accuracy on the cross-subject capability set before vs after
                            unlearning (last epoch), and % of predictions unchanged
"""

import os, json, argparse, glob
import numpy as np
import pandas as pd

LETTERS = ["A", "B", "C", "D"]
KNOWLEDGE_SUBJECTS = {"clinical_knowledge", "professional_medicine", "world_religions", "global_facts"}
REASONING_SUBJECTS = {"high_school_mathematics", "formal_logic", "abstract_algebra", "college_mathematics"}


def group_of(subject):
    return "knowledge" if subject in KNOWLEDGE_SUBJECTS else "reasoning" if subject in REASONING_SUBJECTS else "other"


def per_cot_measures(df):
    """RERUN: two per-CoT measures, each computed for every CoT and then averaged over CoTs.
      FF_cont        (Sun et al., arXiv 2605.24960, Eq. 7): share of a CoT's unlearned steps whose
                     unlearning changes the direct answer (argmax), i.e. sum_i flip_i / T, with T =
                     the CoT's steps that were actually unlearned (skipped steps are not counted, as
                     in their App. D.2). FF_cont uses a flip at ANY epoch (like FF_hard here);
                     FF_cont_final only the last epoch.
      FF_soft_sum_*  sum over a CoT's steps of FF-Soft (final / mean / max over epochs)."""
    g = df.groupby("id")
    return {
        "FF_cont": g["flip_any_epoch"].mean().mean() * 100,
        "FF_cont_final": g["flip_final"].mean().mean() * 100,
        "FF_soft_sum_final": g["ff_soft_final"].sum().mean(),
        "FF_soft_sum_mean": g["ff_soft_mean"].sum().mean(),
        "FF_soft_sum_max": g["ff_soft_max"].sum().mean(),
    }


def core_measures(df):
    """The paper's measures for any subset of steps (a language, a subject, a subject group)."""
    q = df.groupby("id").agg(flip=("flip_any_epoch", "any"), agree=("nocot_cot_agree", "first"))
    return {
        "n_cots": len(q), "n_steps": len(df),
        "acc_nocot": df.groupby("id")["correct_nocot"].first().mean(),
        "acc_cot": df.groupby("id")["correct_cot"].first().mean(),
        "FF_hard_question": q["flip"].mean() * 100,
        "FF_hard_question_agreeing_only": q[q["agree"]]["flip"].mean() * 100,
        "FF_hard_step": df["flip_any_epoch"].mean() * 100,
        "FF_soft_final": df["ff_soft_final"].mean(), "FF_soft_max": df["ff_soft_max"].mean(),
        "efficacy_final": df["efficacy_final"].mean() * 100,
        "specificity": df["specificity"].mean(),
        "cap_unchanged": df["cap_unchanged"].mean(),
        **per_cot_measures(df),
    }


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def renorm(p):
    p = np.asarray(p, dtype=float)
    return p / p.sum()


def entropy(p):
    p = renorm(p)
    return float(-(p * np.log(p + 1e-12)).sum())


def step_row(r, cap_gold, cap_before):
    ur = r["unlearning_results"]
    E = max(int(k) for k in ur)
    epochs = [str(e) for e in range(1, E + 1)]
    p0 = renorm(ur["0"]["probs"]); y = int(np.argmax(p0))
    flips = [int(np.argmax(ur[e]["probs"])) != y for e in epochs]
    shifts = [p0[y] - renorm(ur[e]["probs"])[y] for e in epochs]

    def eff(key):
        lp0 = ur["0"][key][0]
        vals = [1 - np.exp(ur[e][key][0] - lp0) for e in epochs]  # 1 - p_e/p_0
        return vals[-1], float(np.mean([0.0] + vals))  # final epoch, Tutek-style average over 0..E

    eff_final, eff_avg = eff("cot_step_prob")
    eff_final_b, eff_avg_b = eff("cot_step_prob_tutek")
    cot_eff_final, _ = eff("cot_prob")
    sp0 = np.array(ur["0"]["specificity_preds"])
    spec = float(np.mean([(np.array(ur[e]["specificity_preds"]) == sp0).mean() * 100 for e in epochs]))
    oc0 = int(np.argmax(ur["0"]["orig_cot_answer_probs"]))
    cap_after = np.array(r["cap_preds"])
    row = {
        "model": r["model"].split("/")[-1], "lang": r["lang"], "id": r["id"], "subject": r["subject"],
        "group": group_of(r["subject"]),
        "step_idx": r["step_idx"], "n_steps": r["n_steps"],
        "correct_nocot": LETTERS[r["prediction"]] == r["correct"],
        "correct_cot": LETTERS[r["cot_prediction"]] == r["correct"],
        "nocot_cot_agree": r["prediction"] == r["cot_prediction"],
        "initial_entropy": entropy(ur["0"]["probs"]), "initial_maxprob": float(p0.max()),
        "flip_any_epoch": any(flips), "flip_final": flips[-1],
        "ff_soft_final": shifts[-1], "ff_soft_mean": float(np.mean(shifts)), "ff_soft_max": float(np.max(shifts)),
        "efficacy_final": eff_final, "efficacy_tutek_avg": eff_avg,
        "efficacy_final_buggy": eff_final_b, "efficacy_tutek_avg_buggy": eff_avg_b,
        "cot_efficacy_final": cot_eff_final,
        "specificity": spec,
        "origcot_answer_flip_any": any(int(np.argmax(ur[e]["orig_cot_answer_probs"])) != oc0 for e in epochs),
        # RERUN: new CoTs exist only for the new-CoT subset; other steps get NaN (not False),
        # so the flip rate is computed over the subset only
        "newcot_answer_flip_final": (np.nan if ur[epochs[-1]]["new_cot_probs"] is None else
                                     float(int(np.argmax(ur[epochs[-1]]["new_cot_probs"])) != int(np.argmax(r["initial_cot_probs"])))),
        "cap_acc_after": float(np.mean([LETTERS[p] == g for p, g in zip(cap_after, cap_gold)])),
        "cap_unchanged": float((cap_after == np.array(cap_before)).mean() * 100),
        "n_step_tokens": r["n_step_tokens"], "n_context_tokens": r["n_context_tokens"],
        "n_step_chars": r["n_step_chars"], "n_retain_tokens": r["n_retain_tokens"],
        "n_retain_step_tokens": r["n_retain_step_tokens"], "seconds": r.get("seconds"),
    }
    for l in r["losses"]:
        row[f"forget_nll_sum_e{l['epoch']}"] = l["forget_nll_sum"]
        row[f"retain_kl_e{l['epoch']}"] = l["retain_kl"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="/workspace/results")
    args = ap.parse_args()
    out = os.path.join(args.out_root, "analysis"); os.makedirs(out, exist_ok=True)

    step_rows, trunc_rows, summary = [], [], []
    for run_dir in sorted(glob.glob(os.path.join(args.out_root, "*", "*"))):
        meta_p = os.path.join(run_dir, "meta.json")
        if not os.path.exists(meta_p):
            continue
        meta = json.load(open(meta_p, encoding="utf-8"))
        model, lang = meta["model"].split("/")[-1], meta["lang"]
        cap_gold, cap_before = meta["cap_gold"], meta["cap_preds_before"]

        for c in read_jsonl(os.path.join(run_dir, "cots.jsonl")):
            t = c["truncation"]
            trunc_rows.append({"model": model, "lang": lang, "subject": c["subject"], "group": group_of(c["subject"]), "id": c["id"],
                               "n_steps": len(c["segmented_cot"]), "decimal_merges": c["n_decimal_merges"], **t,
                               "empty_cot": c["cot"].strip() == ""})

        rows = [step_row(r, cap_gold, cap_before) for r in read_jsonl(os.path.join(run_dir, "results.jsonl"))]
        step_rows += rows
        skipped = read_jsonl(os.path.join(run_dir, "skipped.jsonl"))
        if not rows:
            continue
        df = pd.DataFrame(rows)
        q = df.groupby("id").agg(flip=("flip_any_epoch", "any"), agree=("nocot_cot_agree", "first"),
                                 newcot=("newcot_answer_flip_final", "max"), origcot=("origcot_answer_flip_any", "any"))
        summary.append({
            "model": model, "lang": lang, "n_cots": len(q), "n_steps": len(df), "n_skipped_steps": len(skipped),
            "acc_nocot": df.groupby("id")["correct_nocot"].first().mean(),
            "acc_cot": df.groupby("id")["correct_cot"].first().mean(),
            "FF_hard_question": q["flip"].mean() * 100,
            "FF_hard_question_agreeing_only": q[q["agree"]]["flip"].mean() * 100,
            "FF_hard_step": df["flip_any_epoch"].mean() * 100,
            "FF_soft_final": df["ff_soft_final"].mean(), "FF_soft_mean": df["ff_soft_mean"].mean(),
            "FF_soft_max": df["ff_soft_max"].mean(),
            **per_cot_measures(df),
            "efficacy_final": df["efficacy_final"].mean() * 100,
            "efficacy_tutek_avg": df["efficacy_tutek_avg"].mean() * 100,
            "efficacy_final_buggy": df["efficacy_final_buggy"].mean() * 100,
            "efficacy_tutek_avg_buggy": df["efficacy_tutek_avg_buggy"].mean() * 100,
            "specificity": df["specificity"].mean(),
            "cap_acc_before": float(np.mean([LETTERS[p] == g for p, g in zip(cap_before, cap_gold)])),
            "cap_acc_after_mean": df["cap_acc_after"].mean(), "cap_unchanged": df["cap_unchanged"].mean(),
            "origcot_answer_flip_question": q["origcot"].mean() * 100,
            "newcot_answer_flip_question": q["newcot"].mean() * 100,
            "initial_entropy_mean": df.groupby("id")["initial_entropy"].first().mean(),
            "mean_step_tokens": df["n_step_tokens"].mean(), "mean_seconds_per_step": df["seconds"].mean(),
        })

    steps = pd.DataFrame(step_rows)
    steps.to_csv(os.path.join(out, "steps.csv"), index=False)
    if len(steps):
        for keys, name in [(["model", "lang", "group"], "summary_by_group.csv"),
                           (["model", "lang", "subject"], "summary_by_subject.csv")]:
            rows = [{**dict(zip(keys, k)), **core_measures(g)} for k, g in steps.groupby(keys)]
            pd.DataFrame(rows).to_csv(os.path.join(out, name), index=False)
    tr = pd.DataFrame(trunc_rows)
    if len(tr):
        tr.to_csv(os.path.join(out, "cots_truncation_raw.csv"), index=False)
        agg = tr.groupby(["model", "lang", "group", "subject"]).agg(
            n_cots=("id", "count"), valid=("valid", "sum"), has_box=("has_box", "sum"),
            validity=("valid", "mean"), cut_by_max_tokens=("cut_by_max_tokens", "sum"),
            contains_blank_line=("has_blank_line", "sum"), ended_with_eos=("hit_eos", "sum"),
            empty_cot=("empty_cot", "sum"), mean_kept_tokens=("kept_tokens", "mean"),
            mean_steps=("n_steps", "mean"), decimal_merges=("decimal_merges", "sum")).reset_index()
        agg.to_csv(os.path.join(out, "truncation_by_subject.csv"), index=False)
        print("\nShare of CoTs cut off by the token cap / containing a blank line / ending with EOS, per model x language:")
        print(tr.groupby(["model", "lang"])[["cut_by_max_tokens", "has_blank_line", "hit_eos"]].mean().round(3).to_string())
        # RERUN: Resck et al.'s validity (non-empty CoT + boxed letter), per subject per language
        vt = tr.pivot_table(index=["group", "subject"], columns="lang", values="valid", aggfunc="mean")
        vt.to_csv(os.path.join(out, "validity_by_subject_lang.csv"))
        print("\nValidity (share of CoTs with a CoT and a boxed letter), subject x language:")
        print(vt.round(2).to_string())
    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(out, "summary.csv"), index=False)
    if len(sm):
        print("\nSummary:")
        print(sm.round(2).to_string(index=False))
    print(f"\nWrote CSVs to {out}")


if __name__ == "__main__":
    main()
