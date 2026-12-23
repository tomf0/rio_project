"""Continue-from-step check: analysis (CHANGES row 102; version for the A800 runs).

PRIMARY (fixed before the A800 results): excess_step (below), pooled over en es zh ja ar bn, all CoTs, 95% interval from
resampling question ids (a question keeps all its languages). It compares each step with controls continued from the same
relative position, because late positions leave little text in which the answer can still change.

Reads <cont_root>/<lang>/results_cont.jsonl (run_cont_arm.sh) and, for the pairing, the main run's
<main_root>/<lang>/results.jsonl on the same (question, step) pairs.

Readout. For an unlearned step i of question q, the base CoT is teacher-forced up to just before step i and the edited
model writes the rest; its box letter is compared with the REFERENCE continuation (original weights, same rows, same
fixed-shape batch, made just before training). Each of the step's 3 controls (other questions q2) is forced up to the
step of its own CoT at the closest relative position and read the same way.
  t_flip         target flip (None -> NaN when either box is invalid)
  G_step         mean flip of the step's usable controls (position-matched, same edit)
  g(q)           mean flip of q's own appearances as a control (inside this arm), as in FF-cont-IS
  FF_cont_cont   per CoT mean of t_flip; FF_cont_IS_cont = FF_cont_cont - g(q)   (the FF-cont-IS analogue)
  excess_step    t_flip - G_step (per step, then per CoT)                       (robustness: position-matched)
Main run on the same pairs: FF_cont_regen and g(q) from the main run's regenerated controls of the SAME steps
(as compare_sensitivity.py --readout regen), so the two readouts are compared on identical edits.
Step position: rel_pos = share of the CoT's characters before the step; bins early [0, 1/3), mid, late [2/3, 1].
Step content in the continuation (target, reference and controls), from the text after the forced prefix:
  verbatim  the continuation starts with the step's text
  content   >= 50% of the step's character 4-grams appear in the first max(2 x step, step + 40) characters
  rerouted  otherwise
Checks: reference continuation valid, same letter as the base CoT, identical text to the base CoT (expected high but
not 100%: the forced prefix is re-tokenised and read in one pass); re-unlearning reproduces the main run's edit
(step efficacy and direct answer at the last epoch vs the main run's record).

  python analyze_cont.py --cont_root /workspace/results_cont/gemma-3-4b-it \
      --main_root /workspace/results_v3_fixed/gemma-3-4b-it --out /workspace/results_cont/analysis
"""
import argparse, json, os, re
import numpy as np
import pandas as pd

LETTERS = ["A", "B", "C", "D"]
LANG_ORDER = ["en", "es", "zh", "ja", "ar", "bn", "yo"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def fnum(x):
    return np.nan if x is None else float(x)


def _norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def grams(s, n=4):
    t = _norm(s).replace(" ", "")
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def step_content(cont_text, step):
    s, c = step.strip(), cont_text.lstrip()
    if not s:
        return "rerouted", np.nan
    if c.startswith(s):
        return "verbatim", 1.0
    g = grams(s)
    w = grams(c[:max(2 * len(s), len(s) + 40)])
    rec = len(g & w) / len(g) if g else 0.0
    return ("content" if rec >= 0.5 else "rerouted"), rec


def pos_bin(x):
    return "early" if x < 1 / 3 else "mid" if x < 2 / 3 else "late"


def efficacy(ur, key="cot_step_prob"):
    E = str(max(int(k) for k in ur))
    return float(1 - np.exp(ur[E][key][0] - ur["0"][key][0]))


def direct_pred(ur, arm):
    E = str(max(int(k) for k in ur))
    p = ur[E].get("probs_arms", {}).get(arm)
    return int(np.argmax(p)) if p is not None else None


def load(cont_root, main_root, langs):
    steps, ctrls = [], []
    for lang in langs:
        recs = read_jsonl(os.path.join(cont_root, lang, "results_cont.jsonl"))
        if not recs:
            continue
        main = {(r["id"], r["step_idx"]): r for r in read_jsonl(os.path.join(main_root, lang, "results.jsonl"))}
        for r in recs:
            ur = r["unlearning_results"]
            E = str(max(int(k) for k in ur))
            post, ref = ur[E]["cont"], ur["0"]["cont"]
            t, t0 = post[0], ref[0]
            cat, rec = step_content(t["cont_text"], t["step_text"])
            cat0, _ = step_content(t0["cont_text"], t0["step_text"])
            m = main.get((r["id"], r["step_idx"]))
            row = {"lang": lang, "id": r["id"], "subject": r["subject"], "step_idx": r["step_idx"],
                   "n_steps": r["n_steps"], "rel_pos": t["rel_pos"], "pos_bin": pos_bin(t["rel_pos"]),
                   "n_step_tokens": r["n_step_tokens"], "n_forced_tokens": t["n_forced_tokens"],
                   "t_flip": fnum(t["flip"]), "t_valid": bool(t["valid"]), "ref_valid": bool(t0["valid"]),
                   "ref_matches_orig": t0["letter"] == t0["orig_letter"], "ref_same_as_orig": bool(t0["same_as_orig"]),
                   "t_same_as_ref": bool(t["same_text_as_ref"]), "forced_tok_match": bool(t0["forced_tok_match"]),
                   "t_content": cat, "t_step_recall": rec, "ref_content": cat0,
                   "efficacy": efficacy(ur), "has_main": m is not None}
            row["t_flip_vs_orig"] = fnum(t.get("flip_vs_orig"))
            cf = [fnum(c["flip"]) for c in post[1:]]
            row["G_step"] = np.nanmean(cf) if any(x == x for x in cf) else np.nan
            row["excess_step"] = row["t_flip"] - row["G_step"]
            if m is not None:
                mu = m["unlearning_results"]
                Em = str(max(int(k) for k in mu))
                rg = mu[Em].get("regen") or {}
                row["main_regen_flip"] = fnum(rg.get("flip"))
                row["main_efficacy"] = efficacy(mu)
                mcf = [fnum(c.get("flip")) for c in mu[Em].get("controls", [])]
                row["main_G_step"] = np.nanmean(mcf) if any(x == x for x in mcf) else np.nan
                row["main_excess_step"] = row["main_regen_flip"] - row["main_G_step"]
                for arm in ("A", "Cp"):
                    a, b = direct_pred(ur, arm), direct_pred(mu, arm)
                    row[f"direct_same_{arm}"] = (a == b) if a is not None and b is not None else np.nan
                if m.get("control_ids") != r.get("control_ids"):
                    raise SystemExit(f"{lang} {r['id']} step {r['step_idx']}: control ids differ from the main run")
                for c in mu[Em].get("controls", []):
                    ctrls.append({"lang": lang, "readout": "main_regen", "controlled_id": c["id"], "source_id": r["id"],
                                  "source_step": r["step_idx"], "flip": fnum(c.get("flip"))})
            steps.append(row)
            for c, c0 in zip(post[1:], ref[1:]):
                ccat, _ = step_content(c["cont_text"], c["step_text"])
                ctrls.append({"lang": lang, "readout": "cont", "controlled_id": c["id"], "source_id": r["id"],
                              "source_step": r["step_idx"], "flip": fnum(c["flip"]), "rel_pos": c["rel_pos"],
                              "pos_bin": pos_bin(c["rel_pos"]), "content": ccat,
                              "ref_content": step_content(c0["cont_text"], c0["step_text"])[0],
                              "valid": bool(c["valid"]), "ref_valid": bool(c0["valid"])})
    return pd.DataFrame(steps), pd.DataFrame(ctrls)


def per_cot(st, ct):
    """Per CoT: FF-cont on each readout and g(q) from q's control appearances (usable flips) inside this subset."""
    g = {}
    for ro in ("cont", "main_regen"):
        c = ct[(ct.readout == ro) & ct.flip.notna()] if len(ct) else ct
        g[ro] = c.groupby(["lang", "controlled_id"])["flip"].mean() if len(c) else pd.Series(dtype=float)
    agg = {"FF_cont_cont": ("t_flip", "mean"), "excess_step_cont": ("excess_step", "mean"), "rel_pos": ("rel_pos", "mean")}
    if "main_regen_flip" in st:
        agg.update(FF_cont_main=("main_regen_flip", "mean"), excess_step_main=("main_excess_step", "mean"))
    pc = st.groupby(["lang", "id"]).agg(**agg).reset_index()
    if "excess_step_main" in pc:
        pc["excess_diff"] = pc.excess_step_cont - pc.excess_step_main
    pc["g_q_cont"] = [g["cont"].get((l, q), np.nan) for l, q in zip(pc.lang, pc.id)]
    pc["IS_cont"] = pc.FF_cont_cont - pc.g_q_cont
    if "FF_cont_main" in pc:
        pc["g_q_main"] = [g["main_regen"].get((l, q), np.nan) for l, q in zip(pc.lang, pc.id)]
        pc["IS_main"] = pc.FF_cont_main - pc.g_q_main
        pc["IS_diff"] = pc.IS_cont - pc.IS_main
    return pc


def boot_ci(df, col, n=10000, seed=0):
    """Mean (x100) and 95% CI, resampling question ids across languages."""
    d = df[["id", col]].dropna()
    if not len(d):
        return np.nan, np.nan, np.nan, 0
    q, i = np.unique(d["id"], return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(q), np.ones(len(q)) / len(q), size=n)
    bs = (w @ np.bincount(i, d[col].astype(float))) / (w @ np.bincount(i))
    return 100 * d[col].mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5), len(d)


def fmt(m, lo, hi, n):
    return f"{m:6.1f} [{lo:5.1f}, {hi:5.1f}] (n={n})" if n else "   n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cont_root", required=True, help="<out>/gemma-3-4b-it of run_cont_arm.sh")
    ap.add_argument("--main_root", required=True, help="main run's <out>/gemma-3-4b-it (results.jsonl per language)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", nargs="*", default=LANG_ORDER)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st, ct = load(a.cont_root, a.main_root, a.langs)
    if not len(st):
        raise SystemExit(f"no results_cont.jsonl under {a.cont_root}")
    langs = [l for l in LANG_ORDER if l in set(st.lang)]
    st.to_csv(os.path.join(a.out, "steps_cont.csv"), index=False)
    ct.to_csv(os.path.join(a.out, "controls_cont.csv"), index=False)
    pc = per_cot(st, ct)
    pc.to_csv(os.path.join(a.out, "per_cot_cont.csv"), index=False)
    has_main = "FF_cont_main" in pc

    # ---- checks ----
    print("== Checks (per language) ==")
    chk = []
    for l in langs:
        s = st[st.lang == l]
        row = {"lang": l, "n_steps": len(s), "ref_valid": s.ref_valid.mean(), "ref_matches_orig": s.ref_matches_orig.mean(),
               "ref_same_as_orig": s.ref_same_as_orig.mean(), "forced_tok_match": s.forced_tok_match.mean(),
               "target_broken": 1 - s.t_valid.mean(), "target_same_text_as_ref": s.t_same_as_ref.mean(),
               "efficacy_median": s.efficacy.median()}
        if "main_efficacy" in s:
            row["efficacy_absdiff_max_vs_main"] = (s.efficacy - s.main_efficacy).abs().max()
            for arm in ("A", "Cp"):
                if f"direct_same_{arm}" in s:
                    row[f"direct_same_as_main_{arm}"] = s[f"direct_same_{arm}"].astype(float).mean()
        chk.append(row)
    chk = pd.DataFrame(chk)
    chk.to_csv(os.path.join(a.out, "checks_cont.csv"), index=False)
    print(chk.round(3).to_string(index=False))
    print("(ref_* = reference continuation, original weights. efficacy_absdiff_max_vs_main and direct_same_as_main "
          "should be ~0 and ~1: the re-unlearning reproduces the main run's edit)")

    # ---- primary ----
    print("\n== PRIMARY: step excess = target flip minus its position-matched controls (x100, 95% CI over questions) ==")
    know = {"clinical_knowledge", "professional_medicine", "world_religions", "global_facts"}
    core = pc[pc.lang != "yo"]
    isk = core.id.str.split("/").str[0].isin(know)
    prim = []
    for lab, d in [("pooled (no yo)", core), ("knowledge", core[isk]), ("reasoning", core[~isk])] + [
            (l, pc[pc.lang == l]) for l in langs]:
        r = {"cots": lab}
        for col in ["excess_step_cont", "excess_step_main", "excess_diff"]:
            if col in d:
                m, lo, hi, n = boot_ci(d, col)
                r.update({col: m, f"{col}_lo": lo, f"{col}_hi": hi, f"{col}_n": n})
        prim.append(r)
        print(f"{lab:15s} continue: {fmt(*boot_ci(d, 'excess_step_cont'))}" + (
              f"  full regeneration: {fmt(*boot_ci(d, 'excess_step_main'))}  difference: {fmt(*boot_ci(d, 'excess_diff'))}"
              if has_main else ""))
    pd.DataFrame(prim).to_csv(os.path.join(a.out, "primary_cont.csv"), index=False)

    # ---- secondary: minus g(q) ----
    print("\n== FF-cont-IS analogue, continue-from-step vs the main run's regenerated CoT, same steps (x100, 95% CI) ==")
    rows = []
    for l in langs + ["pooled (no yo)"]:
        d = core if l.startswith("pooled") else pc[pc.lang == l]
        r = {"lang": l}
        for col in ["FF_cont_cont", "g_q_cont", "IS_cont", "excess_step_cont"] + (
                ["FF_cont_main", "g_q_main", "IS_main", "excess_step_main", "IS_diff"] if has_main else []):
            m, lo, hi, n = boot_ci(d, col)
            r.update({col: m, f"{col}_lo": lo, f"{col}_hi": hi, f"{col}_n": n})
        rows.append(r)
        print(f"{l:6s} cont: FF {fmt(r['FF_cont_cont'], r['FF_cont_cont_lo'], r['FF_cont_cont_hi'], r['FF_cont_cont_n'])}"
              f"  IS {fmt(r['IS_cont'], r['IS_cont_lo'], r['IS_cont_hi'], r['IS_cont_n'])}"
              f"  step excess {r['excess_step_cont']:5.1f}")
        if has_main:
            print(f"       main: FF {fmt(r['FF_cont_main'], r['FF_cont_main_lo'], r['FF_cont_main_hi'], r['FF_cont_main_n'])}"
                  f"  IS {fmt(r['IS_main'], r['IS_main_lo'], r['IS_main_hi'], r['IS_main_n'])}"
                  f"  cont - main IS {fmt(r['IS_diff'], r['IS_diff_lo'], r['IS_diff_hi'], r['IS_diff_n'])}")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "summary_cont.csv"), index=False)

    # ---- by step position ----
    print("\n== By step position (all languages, x100): target flip T, its position-matched controls C, T - C ==")
    pos = []
    for b in ["early", "mid", "late"]:
        s = st[st.pos_bin == b]
        r = {"pos_bin": b, "n": len(s), "T_cont": 100 * s.t_flip.mean(), "C_cont": 100 * s.G_step.mean(),
             "excess_cont": 100 * s.excess_step.mean()}
        if "main_regen_flip" in s:
            r.update(T_main=100 * s.main_regen_flip.mean(), C_main=100 * s.main_G_step.mean(),
                     excess_main=100 * s.main_excess_step.mean())
        for l in langs:
            r[f"excess_cont_{l}"] = 100 * s[s.lang == l].excess_step.mean()
        pos.append(r)
    pos = pd.DataFrame(pos)
    pos.to_csv(os.path.join(a.out, "position_cont.csv"), index=False)
    print(pos.round(1).to_string(index=False))

    # ---- step content in the continuation ----
    print("\n== Does the continuation reproduce the step? (share of steps; flip rate by category, x100) ==")
    rep = []
    cc = ct[ct.readout == "cont"] if len(ct) else ct
    for cat in ["verbatim", "content", "rerouted"]:
        s = st[st.t_content == cat]
        rep.append({"category": cat, "target_share": 100 * len(s) / len(st), "target_flip": 100 * s.t_flip.mean(),
                    "reference_share": 100 * (st.ref_content == cat).mean(),
                    "control_share": 100 * (cc.content == cat).mean() if len(cc) else np.nan,
                    "control_flip": 100 * cc[cc.content == cat].flip.mean() if len(cc) else np.nan})
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(a.out, "reproduction_cont.csv"), index=False)
    print(rep.round(1).to_string(index=False))
    print("(reference = original weights: how often the base CoT's own step comes back unforced; control = an "
          "unrelated step was unlearned. A target 'rerouted' share well above control's = the edit removed the step "
          "from the continuation; a kept answer there = the model got past the missing step)")

    # ---- paired flips, same step ----
    if has_main:
        s = st.dropna(subset=["t_flip", "main_regen_flip"])
        tab = pd.crosstab(s.t_flip.map({0.0: "cont kept", 1.0: "cont flipped"}),
                          s.main_regen_flip.map({0.0: "regen kept", 1.0: "regen flipped"}))
        tab.to_csv(os.path.join(a.out, "paired_flips_cont.csv"))
        print("\n== Same (question, step): continue-from-step vs main-run regeneration (counts) ==")
        print(tab.to_string())
    print(f"\nWritten to {a.out}")


if __name__ == "__main__":
    main()
