#!/usr/bin/env python
"""
analyze_direct_controls.py (CHANGES row 78) -- direct-answer FF-cont-corrected.

FF_cont_corrected (analyze.py) corrects the REGENERATED-CoT flip of each unlearned step with g(q, s): the flip rate
of q's regenerated CoT when an UNRELATED step of similar size was unlearned. This script builds the same quantity for
the DIRECT (no-CoT) answer, under every direct-answer arm (A, Cp):

  f_i            = the target's direct answer flips at ANY epoch 1..E vs epoch 0 (= flip_any_epoch, as FF_cont)
  g_direct(q, s) = share of q's direct-answer controls that flip at any epoch, where a control is "a step of ANOTHER
                   target question, from a DIFFERENT subject in the SAME subject group, was unlearned" (the pool
                   choose_controls samples the regenerated controls from; run_unlearning_v3.py control_pool)
  FF_cont_direct_corrected = (1/T) sum_i (f_i - g_direct(q, s_i))      per CoT, then averaged
  FF_cont_direct_minus_gq  = FF_cont - g_direct(q)                       (no size bins)

g_direct(q, s) is built exactly as analyze.py builds g(q, s): size bins = terciles of the controls' --size_var within
the language; the question's own controls in the step's bin if there are >= --min_ctrl, else all the question's
controls, else the language's controls in that bin.

Two control sets (Christine 12-15: precise version primary, matched-precision version as a robustness check):
  pool  every control-pool question after every unlearned step (~170 controls per question)
  run9  only the (question, step) pairs that were ALSO the regenerated controls (n_controls per step, ~9 per question),
        i.e. the very same control observations as FF_cont_corrected, so both corrected measures have the same
        baseline precision. Use run9 when comparing correlations or significance between the two measures.

Direct-control readouts come from results.jsonl (runs made with --direct_controls pool) or, for the finished v3 run,
from results_directctl.jsonl (run_unlearning_v3.py --direct_only --steps_from_results, run_direct_controls.sh). The
TARGET flips always come from results.jsonl (the official FF_cont); with a re-run, its own target flips are compared
with them as a reproducibility check (reproduction.csv): the controls come from the re-run's unlearned weights.
CHANGES row 80: an arm the main run did not read (Bp = Cp's layout with the ENGLISH prefill) takes its target flips
from the re-run. prefill_contrast.csv compares Bp with Cp (native prefill) using the RE-RUN's flips for both arms, so
both are read from the very same unlearned weights (an exact paired contrast of the prefill language).

Writes <out_root>/analysis/direct_controls/: steps_direct.csv, controls_direct.csv, per_cot_direct.csv,
summary_direct.csv (with 95% CoT-bootstrap CIs and the regen FF_cont_corrected beside it), reproduction.csv.
"""

import os, json, argparse, glob, math
import numpy as np
import pandas as pd

LETTERS = ["A", "B", "C", "D"]
KNOWLEDGE = {"clinical_knowledge", "professional_medicine", "world_religions", "global_facts"}


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def flip_any(ur, key_fn, epochs):
    """True if argmax at any epoch 1..E differs from epoch 0 (FF_cont's flip_any_epoch rule)."""
    y = int(np.argmax(key_fn(ur["0"])))
    return any(int(np.argmax(key_fn(ur[e]))) != y for e in epochs)


def epochs_of(ur):
    return [str(e) for e in range(1, max(int(k) for k in ur) + 1)]


def add_direct_correction(steps, ctrl, arm, cset, size_var, min_ctrl):
    """analyze.py add_correction, for the direct answer: g, g_source, corrected (= flip - g) and g_q per step."""
    fcol, out = f"flip_{arm}", f"{arm}_{cset}"
    for c in [f"g_{out}", f"g_q_{out}", f"corrected_{out}"]:
        steps[c] = np.nan
    steps[f"g_source_{out}"] = None
    cl_all = ctrl[(ctrl.arm == arm) & ((ctrl.in_run) if cset == "run9" else True)]
    for lang, sl in steps.groupby("lang"):
        cl = cl_all[cl_all.lang == lang].copy()
        if not len(cl):
            continue
        edges = np.unique(np.quantile(cl[size_var], [0, 1 / 3, 2 / 3, 1]))
        binf = lambda x: np.clip(np.searchsorted(edges, x, side="right") - 1, 0, max(len(edges) - 2, 0))
        cl["bin"] = binf(cl[size_var].values)
        by_qb = cl.groupby(["controlled_id", "bin"])["flip"].agg(["mean", "size"])
        by_q = cl.groupby("controlled_id")["flip"].agg(["mean", "size"])
        by_b = cl.groupby("bin")["flip"].agg(["mean", "size"])
        for i, row in sl.iterrows():
            q, b = row["id"], int(binf(np.array([row[size_var]]))[0])
            if q in by_q.index:
                steps.at[i, f"g_q_{out}"] = by_q.loc[q, "mean"]
            if (q, b) in by_qb.index and by_qb.loc[(q, b), "size"] >= min_ctrl:
                g, src = by_qb.loc[(q, b), "mean"], "question_bin"
            elif q in by_q.index and by_q.loc[q, "size"] >= min_ctrl:
                g, src = by_q.loc[q, "mean"], "question"
            elif b in by_b.index:
                g, src = by_b.loc[b, "mean"], "language_bin"
            else:
                continue
            steps.at[i, f"g_{out}"], steps.at[i, f"g_source_{out}"] = g, src
            steps.at[i, f"corrected_{out}"] = float(row[fcol]) - g
    return steps


def boot_ci(x, n=5000, seed=0, clusters=None):
    """Mean (x100) and 95% bootstrap CI. clusters (row 81): resample whole clusters (e.g. question ids pooled over
    languages), then average the rows they hold."""
    if clusters is not None:
        df = pd.DataFrame({"x": np.asarray(x, dtype=float), "c": np.asarray(clusters)}).dropna()
        if not len(df):
            return np.nan, np.nan, np.nan
        agg = df.groupby("c")["x"].agg(["sum", "size"])
        sm, sz = agg["sum"].values, agg["size"].values
        idx = np.random.default_rng(seed).integers(0, len(sm), (n, len(sm)))
        m = sm[idx].sum(1) / sz[idx].sum(1)
        return 100 * df.x.mean(), *(100 * np.percentile(m, [2.5, 97.5]))
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return 100 * x.mean(), *(100 * np.percentile(m, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="/workspace/results_v3_fixed")
    ap.add_argument("--size_var", default="n_step_tokens")
    ap.add_argument("--min_ctrl", type=int, default=2, help="as analyze.py --min_ctrl")
    args = ap.parse_args()
    out = os.path.join(args.out_root, "analysis", "direct_controls"); os.makedirs(out, exist_ok=True)

    step_rows, ctrl_rows, rep_rows = [], [], []
    for run_dir in sorted(glob.glob(os.path.join(args.out_root, "*", "*"))):
        meta_p = os.path.join(run_dir, "meta.json")
        if not os.path.exists(meta_p):
            continue
        meta = json.load(open(meta_p, encoding="utf-8"))
        model, lang = meta["model"].split("/")[-1], meta["lang"]
        rerun = {(r["id"], r["step_idx"]): r for r in read_jsonl(os.path.join(run_dir, "results_directctl.jsonl"))}
        n_main = n_with = 0
        for r in read_jsonl(os.path.join(run_dir, "results.jsonl")):
            n_main += 1
            ur = r["unlearning_results"]; ep = epochs_of(ur)
            main_arms = list(ur["0"].get("probs_arms", {"A": None}))
            src, src_kind = None, None
            if "direct_ctl_probs_arms" in ur["0"]:
                src, src_kind = r, "main"
            elif (r["id"], r["step_idx"]) in rerun:
                src, src_kind = rerun[(r["id"], r["step_idx"])], "rerun"
            grp = "knowledge" if r["subject"] in KNOWLEDGE else "reasoning"
            row = {"model": model, "lang": lang, "id": r["id"], "subject": r["subject"], "group": grp,
                   "step_idx": r["step_idx"], "n_step_tokens": r["n_step_tokens"], "dctl_source": src_kind}
            for arm in main_arms:
                row[f"flip_{arm}"] = flip_any(ur, lambda d: d["probs_arms"][arm], ep)
                row[f"flip_source_{arm}"] = "main"
            arms = list(main_arms)
            if src is not None:
                n_with += 1
                sur = src["unlearning_results"]; sep = epochs_of(sur)
                arms = list(sur["0"].get("direct_ctl_probs_arms", {}))
                for arm in sur["0"]["probs_arms"]:
                    # row 80: the re-run's own target flips (rflip_*); an arm the main run lacks (Bp) uses them as flip_*
                    row[f"rflip_{arm}"] = flip_any(sur, lambda d: d["probs_arms"][arm], sep)
                    row[f"init_{arm}"] = int(np.argmax(sur["0"]["probs_arms"][arm]))  # row 81: epoch-0 answer
                    if arm not in main_arms:
                        row[f"flip_{arm}"], row[f"flip_source_{arm}"] = row[f"rflip_{arm}"], "rerun"
                ids, in_run = src.get("direct_ctl_ids", []), set(r.get("control_ids", []))
                for arm in arms:
                    for j, cid in enumerate(ids):
                        ctrl_rows.append({"model": model, "lang": lang, "arm": arm, "controlled_id": cid,
                                          "source_id": r["id"], "source_step": r["step_idx"],
                                          "n_step_tokens": r["n_step_tokens"], "in_run": cid in in_run,
                                          "flip": float(flip_any(sur, lambda d: d["direct_ctl_probs_arms"][arm][j], sep))})
                if src_kind == "rerun":  # reproducibility of the re-run's training (same step, seeds, retain sample)
                    rr = {"model": model, "lang": lang, "id": r["id"], "step_idx": r["step_idx"],
                          "same_n_step_tokens": src["n_step_tokens"] == r["n_step_tokens"],
                          "same_retain": src.get("retain_from") == r.get("retain_from")}
                    for arm in [a for a in main_arms if a in sur["0"]["probs_arms"]]:
                        rr[f"same_flip_{arm}"] = row[f"flip_{arm}"] == flip_any(sur, lambda d: d["probs_arms"][arm], sep)
                        rr[f"max_abs_dprob_{arm}"] = float(max(
                            np.max(np.abs(np.array(ur[e]["probs_arms"][arm]) - np.array(sur[e]["probs_arms"][arm])))
                            for e in ["0"] + ep))
                    rep_rows.append(rr)
            step_rows.append(row)
        print(f"{model}/{lang}: {n_main} unlearned steps, {n_with} with direct-answer controls")

    steps, ctrl = pd.DataFrame(step_rows), pd.DataFrame(ctrl_rows)
    if not len(ctrl):
        print("No direct-answer controls found (run with --direct_controls pool, or run_direct_controls.sh first).")
        return
    arms = sorted(ctrl.arm.unique())
    steps = steps[steps.dctl_source.notna()].copy()
    for arm in arms:
        for cset in ["pool", "run9"]:
            steps = add_direct_correction(steps, ctrl, arm, cset, args.size_var, args.min_ctrl)

    g = steps.groupby(["model", "lang", "id"])
    pc = g.agg(subject=("subject", "first"), group=("group", "first"), n_steps=("id", "size")).reset_index()
    for arm in arms:
        a = g.agg(**{f"FF_cont_{arm}": (f"flip_{arm}", "mean")}).reset_index(drop=True)
        for cset in ["pool", "run9"]:
            o = f"{arm}_{cset}"
            a[f"FF_cont_direct_corrected_{o}"] = g[f"corrected_{o}"].mean().values
            a[f"g_direct_q_{o}"] = g[f"g_q_{o}"].first().values
            a[f"FF_cont_direct_minus_gq_{o}"] = a[f"FF_cont_{arm}"] - a[f"g_direct_q_{o}"]
        pc = pd.concat([pc, a], axis=1)
    # the regenerated-CoT measures from analyze.py, for the side-by-side comparison
    pc_regen_p = os.path.join(args.out_root, "analysis", "per_cot.csv")
    if os.path.exists(pc_regen_p):
        pr = pd.read_csv(pc_regen_p)[["model", "lang", "id", "FF_cont_regen", "g_q", "FF_cont_corrected", "FF_cont_minus_gq"]]
        pc = pc.merge(pr, on=["model", "lang", "id"], how="left")

    nctl = ctrl.groupby(["lang", "arm", "controlled_id"]).size().groupby(["lang", "arm"]).median()
    nctl9 = ctrl[ctrl.in_run].groupby(["lang", "arm", "controlled_id"]).size().groupby(["lang", "arm"]).median()
    summ = []
    for keys, p in list(pc.groupby(["model", "lang"])) + list(pc.groupby(["model", "lang", "group"])):
        lab = dict(zip(["model", "lang", "group"], keys if len(keys) == 3 else (*keys, "all")))
        rowS = {**lab, "n_cots": len(p)}
        for arm in arms:
            rowS[f"n_ctl_per_q_pool_{arm}"] = nctl.get((lab["lang"], arm), np.nan)
            rowS[f"n_ctl_per_q_run9_{arm}"] = nctl9.get((lab["lang"], arm), np.nan)
            for col in [f"FF_cont_{arm}"] + [f"{m}_{arm}_{c}" for c in ["pool", "run9"]
                                             for m in ["g_direct_q", "FF_cont_direct_corrected", "FF_cont_direct_minus_gq"]]:
                rowS[col], rowS[col + "_lo"], rowS[col + "_hi"] = boot_ci(p[col])
            if "FF_cont_corrected" in p:  # paired: direct-corrected minus regen-corrected, same CoTs
                d = p[f"FF_cont_direct_corrected_{arm}_pool"] - p["FF_cont_corrected"]
                rowS[f"direct_minus_regen_corrected_{arm}"], rowS[f"direct_minus_regen_corrected_{arm}_lo"], \
                    rowS[f"direct_minus_regen_corrected_{arm}_hi"] = boot_ci(d)
                for c in ["pool", "run9"]:  # per-CoT agreement; run9 = same baseline precision as the regen measure
                    q = p[[f"FF_cont_direct_corrected_{arm}_{c}", "FF_cont_corrected"]].dropna()
                    rowS[f"spearman_direct_regen_corrected_{arm}_{c}"] = (
                        q.rank().corr().iloc[0, 1] if len(q) > 2 else np.nan)
        if "FF_cont_corrected" in p:
            for col in ["FF_cont_regen", "g_q", "FF_cont_corrected"]:
                rowS[col], rowS[col + "_lo"], rowS[col + "_hi"] = boot_ci(p[col])
        summ.append(rowS)
    summ = pd.DataFrame(summ)

    # CHANGES rows 80-81: prefill contrasts, same layout and the very same unlearned weights (re-run flips for both arms).
    #   Bp - Cp  English (Tutek) minus native prefill            (the question)
    #   Bt - Cp  English back-translation minus native prefill   (language, wording held as close as translation allows)
    #   Bp - Bt  two English wordings                            (calibration: how much a wording change alone moves it)
    pref = []
    pcp_all = []
    for x, y in [("Bp", "Cp"), ("Bt", "Cp"), ("Bp", "Bt")]:
        if not ({x, y} <= set(arms) and f"rflip_{x}" in steps and f"rflip_{y}" in steps):
            continue
        st = steps.dropna(subset=[f"rflip_{x}", f"rflip_{y}"]).copy()
        st["d_flip"] = st[f"rflip_{x}"].astype(float) - st[f"rflip_{y}"].astype(float)
        st["d_g"] = st[f"g_{x}_pool"] - st[f"g_{y}_pool"]
        st["d_corr"] = st["d_flip"] - st["d_g"]
        for subset in ["all_steps", "same_initial_answer"]:
            # same_initial_answer: steps whose target had the same epoch-0 answer under both prefills (removes flips
            # that only differ because the prefills start from different answers/confidence)
            ss = st if subset == "all_steps" else st[st[f"init_{x}"] == st[f"init_{y}"]]
            pcp = ss.groupby(["model", "lang", "id"]).agg(
                group=("group", "first"), FF_x=(f"rflip_{x}", "mean"), FF_y=(f"rflip_{y}", "mean"),
                g_x=(f"g_{x}_pool", "mean"), g_y=(f"g_{y}_pool", "mean"), d_flip=("d_flip", "mean"),
                d_g=("d_g", "mean"), d_corr=("d_corr", "mean")).reset_index()
            pcp["contrast"], pcp["subset"] = f"{x} - {y}", subset
            pcp_all.append(pcp)
            cells = [((m, l, "all"), p) for (m, l), p in pcp.groupby(["model", "lang"])]
            cells += [((m, l, g_), p) for (m, l, g_), p in pcp.groupby(["model", "lang", "group"])]
            # pooled over languages: CIs resample QUESTIONS (the same questions recur across languages)
            for m, pm in pcp.groupby("model"):
                langs_all = sorted(pm.lang.unique())
                for lab_l, pl in [("pooled", pm), ("pooled_no_yo", pm[pm.lang != "yo"])]:
                    cells.append(((m, lab_l, "all"), pl))
                    cells += [((m, lab_l, g_), pg) for g_, pg in pl.groupby("group")]
            for (m, l, g_), p in cells:
                sl = ss[(ss.model == m) & ((ss.lang == l) if not l.startswith("pooled") else
                                          (ss.lang != "yo") if l == "pooled_no_yo" else True)]
                if g_ != "all":
                    sl = sl[sl.group == g_]
                b10 = int(((sl[f"rflip_{x}"] == 1) & (sl[f"rflip_{y}"] == 0)).sum())
                b01 = int(((sl[f"rflip_{x}"] == 0) & (sl[f"rflip_{y}"] == 1)).sum())
                rowP = {"model": m, "contrast": f"{x} - {y}", "subset": subset, "lang": l, "group": g_,
                        "n_cots": len(p), "n_steps": len(sl), "steps_only_x_flips": b10, "steps_only_y_flips": b01,
                        # exact McNemar on discordant steps (ignores clustering; the bootstrap CIs don't)
                        "mcnemar_p": float(min(1, 2 * sum(math.comb(b10 + b01, k) for k in range(min(b10, b01) + 1))
                                               / 2 ** (b10 + b01))) if b10 + b01 else np.nan}
                cl = p["id"] if l.startswith("pooled") else None
                for col in ["FF_x", "FF_y", "g_x", "g_y", "d_flip", "d_g", "d_corr"]:
                    rowP[col], rowP[col + "_lo"], rowP[col + "_hi"] = boot_ci(p[col], clusters=cl)
                pref.append(rowP)
    if pref:
        pd.DataFrame(pref).to_csv(os.path.join(out, "prefill_contrast.csv"), index=False)
        pd.concat(pcp_all).to_csv(os.path.join(out, "prefill_contrast_per_cot.csv"), index=False)

    steps.to_csv(os.path.join(out, "steps_direct.csv"), index=False)
    ctrl.to_csv(os.path.join(out, "controls_direct.csv"), index=False)
    pc.to_csv(os.path.join(out, "per_cot_direct.csv"), index=False)
    summ.to_csv(os.path.join(out, "summary_direct.csv"), index=False)
    if rep_rows:
        rep = pd.DataFrame(rep_rows)
        rep.to_csv(os.path.join(out, "reproduction.csv"), index=False)
        cols = [c for c in rep if c.startswith("same_")]
        print("\nRe-run reproducibility (share of steps where the re-run matches the main run):")
        print((rep.groupby("lang")[cols].mean() * 100).round(1).to_string())
        print("max |prob diff| of the target's direct answer, median over steps:")
        print(rep.groupby("lang")[[c for c in rep if c.startswith("max_abs")]].median().to_string())

    show = ["lang", "n_cots"]
    for arm in arms:
        show += [f"n_ctl_per_q_pool_{arm}", f"FF_cont_{arm}", f"g_direct_q_{arm}_pool", f"FF_cont_direct_corrected_{arm}_pool",
                 f"FF_cont_direct_corrected_{arm}_run9"]
    show += [c for c in ["FF_cont_regen", "g_q", "FF_cont_corrected"] if c in summ]
    print("\nDirect-answer FF-cont-corrected (%, per-CoT means; pool = primary, run9 = same controls as the regen measure):")
    print(summ[summ.group == "all"][[c for c in show if c in summ]].round(2).to_string(index=False))
    print("\nBy subject group:")
    print(summ[summ.group != "all"][["lang", "group", "n_cots"] + [c for c in show[2:] if c in summ]].round(2).to_string(index=False))
    if pref:
        pf = pd.DataFrame(pref)
        print("\nPrefill contrasts (rows 80-81), x - y, same layout and weights, % (95% bootstrap CI; pooled rows resample"
              " questions).\nBp = English (Tutek), Cp = native (MT), Bt = English back-translation of the native prefill."
              "\nd_flip = FF_cont difference, d_g = control-baseline difference, d_corr = FF_cont_direct_corrected difference:")
        for (c, sub), pp in pf[pf.group == "all"].groupby(["contrast", "subset"], sort=False):
            print(f"\n  {c} ({sub})")
            print(pp[["lang", "n_cots", "FF_x", "FF_y", "d_flip", "d_flip_lo", "d_flip_hi", "d_g", "d_corr", "d_corr_lo",
                      "d_corr_hi", "steps_only_x_flips", "steps_only_y_flips", "mcnemar_p"]].round(3).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
