#!/usr/bin/env python
"""
Restatement test: does unlearning a step matter because of what the step SAYS, or because ANY text in the question's own
context was unlearned? Compares, on the CoTs that have restatement steps:

  T  flip rate when the question's own reasoning steps are unlearned (main run, results.jsonl)
  R  flip rate when steps that only restate an option or the question are unlearned (results_restate.jsonl)
  G  flip rate of the same question when steps of unrelated questions are unlearned (main run's controls, g(q))

  T-G  FF-cont-IS;  R-G  the part any same-context edit produces;  T-R  the part specific to reasoning content

    python analyze_restate.py --out_root <results folder>     (needs analysis/ of the main run; CPU only)

Primary (fixed before the A800 results): pooled over en es zh ja ar bn, T-R with a 95% bootstrap interval that resamples
question ids (a question keeps all its languages). Direct answer (arm Cp, flip in any epoch): agreeing CoTs only.
CoT answer (regenerated box letter): all CoTs. Everything else printed is secondary.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

LANGS = ["en", "es", "zh", "ja", "ar", "bn", "yo"]
B = 10000


def restate_rows(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        ur = r["unlearning_results"]; last = str(max(map(int, ur)))
        ep = [e for e in ur if e != "0"]
        am = lambda e, a: int(np.argmax(ur[e]["probs_arms"][a]))
        g = ur[last].get("regen") or {}
        ok = bool(g.get("valid")) and g.get("flip") is not None
        ctl = [float(c["flip"]) for c in ur[last].get("controls") or [] if c.get("valid") and c.get("flip") is not None]
        row = {"lang": r["lang"], "id": r["id"], "step_idx": r["step_idx"], "regen": float(g["flip"]) if ok else np.nan,
               "broken": not g.get("valid", False), "own_ctl_regen": np.mean(ctl) if ctl else np.nan,
               "direct": float(any(am(e, "Cp") != am("0", "Cp") for e in ep)),
               "eff": 1 - float(np.exp(np.mean(ur[last]["cot_step_prob"]) - np.mean(ur["0"]["cot_step_prob"])))}
        if "direct_ctl_probs_arms" in ur["0"]:   # not read in the A40 arm
            c0 = np.argmax(np.array(ur["0"]["direct_ctl_probs_arms"]["Cp"]), 1)
            row["own_ctl_direct"] = float(np.mean(np.any([np.argmax(np.array(ur[e]["direct_ctl_probs_arms"]["Cp"]), 1) != c0
                                                          for e in ep], axis=0)))
        rows.append(row)
    return rows


def boot(df, fns, seed=0):
    """fns: name -> column(s) numerator; every value is a mean over CoTs, intervals resample question ids."""
    q, i = np.unique(df.id, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(q), np.ones(len(q)) / len(q), size=B)
    n = w @ np.bincount(i)
    return {k: (100 * v.mean(), 100 * (w @ np.bincount(i, v)) / n) for k, v in fns.items()}


def fmt(e, b):
    return f"{e:+.1f} [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True); ap.add_argument("--model", default="gemma-3-4b-it")
    a = ap.parse_args()
    A = os.path.join(a.out_root, "analysis"); k = ["lang", "id"]
    files = sorted(glob.glob(os.path.join(a.out_root, a.model, "*", "results_restate.jsonl")))
    if not files:
        raise SystemExit("no results_restate.jsonl: run run_restate.sh first")
    rs = pd.DataFrame([x for f in files for x in restate_rows(f)])
    st = pd.read_csv(os.path.join(A, "steps.csv")); pc = pd.read_csv(os.path.join(A, "per_cot.csv"))
    dc = pd.read_csv(os.path.join(A, "direct_controls", "per_cot_direct.csv"))
    st["regen"] = st.regen_flip.where(st.regen_valid.astype(str) == "True").astype(float)
    st["direct"] = st.flip_any_epoch_Cp.astype(float); st["eff"] = st.efficacy_final
    G = {"regen": pc.set_index(k).g_q, "direct": dc.set_index(k).g_direct_q_Cp_pool}
    info = pc.set_index(k)[["group", "agree_Cp"]]
    print(f"{len(rs)} restatement steps in {rs.groupby(k).ngroups} CoTs; broken regenerations: "
          + ", ".join(f"{l} {100 * x.broken.mean():.0f}%" for l, x in rs.groupby("lang")))
    out = []
    for ro, name, agree in [("direct", "Direct answer, agreeing CoTs", True), ("regen", "CoT answer, all CoTs", False),
                            ("direct", "Direct answer, all CoTs (secondary)", False)]:
        r, t = rs.dropna(subset=[ro]), st.dropna(subset=[ro])
        df = pd.concat([t.groupby(k)[ro].mean().rename("T"), r.groupby(k)[ro].mean().rename("R"), G[ro].rename("G"),
                        t.groupby(k).eff.mean().rename("eT"), r.groupby(k).eff.mean().rename("eR")], axis=1, join="inner")
        own = f"own_ctl_{ro}"
        if own in r:
            df = df.join(r.groupby(k)[own].mean().rename("O"))
        df = df.join(info).dropna(subset=["T", "R", "G"]).reset_index()
        if agree:
            df = df[df.agree_Cp.astype(str) == "True"]
        core = df[df.lang != "yo"]
        print(f"\n## {name}\n| CoTs | n | efficacy T / R | T | R | G | T-G | R-G | T-R |\n|---|---|---|---|---|---|---|---|---|")
        cuts = [("pooled (no yo)", core), ("knowledge", core[core.group == "knowledge"]),
                ("reasoning", core[core.group == "reasoning"])] + [(l, df[df.lang == l]) for l in LANGS]
        for lab, s in cuts:
            if len(s) < 5:
                continue
            T, R, g = s["T"].values, s.R.values, s.G.values
            b = boot(s, {"T-G": T - g, "R-G": R - g, "T-R": T - R})
            print(f"| {lab} | {len(s)} | {100 * s.eT.mean():.0f} / {100 * s.eR.mean():.0f} | {100 * T.mean():.1f} | "
                  f"{100 * R.mean():.1f} | {100 * g.mean():.1f} | " + " | ".join(fmt(*b[c]) for c in b) + " |")
            out += [dict(readout=name, cots=lab, n=len(s), eff_T=100 * s.eT.mean(), eff_R=100 * s.eR.mean(), T=100 * T.mean(),
                         R=100 * R.mean(), G=100 * g.mean(), contrast=c, est=b[c][0], low=np.percentile(b[c][1], 2.5),
                         high=np.percentile(b[c][1], 97.5)) for c in b]
            if lab.startswith("pooled"):
                sh = 1 - b["R-G"][1] / b["T-G"][1]
                print(f"  content share (T-R)/(T-G), pooled: {b['T-R'][0] / b['T-G'][0]:.2f} "
                      f"[{np.percentile(sh, 2.5):.2f}, {np.percentile(sh, 97.5):.2f}]")
        if "O" in df:
            o = core.dropna(subset=["O"]); b = boot(o, {"x": (o.R - o.O).values})
            print(f"  R against the controls of the same restatement edits (n {len(o)}): {fmt(*b['x'])}")
        # dose: restatements are copied from the prompt, so they are harder to unlearn. Step-level model with a fixed
        # effect per CoT: flip ~ is_main_step + efficacy
        s = pd.concat([t[k + [ro, "eff"]].assign(arm=1.0), r[k + [ro, "eff"]].assign(arm=0.0)])
        s = s.merge(core[k], on=k)
        d = s[[ro, "arm", "eff"]] - s.groupby(k)[[ro, "arm", "eff"]].transform("mean")
        q, i = np.unique(s.id, return_inverse=True)
        m = np.stack([np.bincount(i, d[x] * d[y]) for x, y in
                      [("arm", "arm"), ("arm", "eff"), ("eff", "eff"), ("arm", ro), ("eff", ro)]], 1)
        w = np.random.default_rng(0).multinomial(len(q), np.ones(len(q)) / len(q), size=B)
        sol = lambda x: 100 * (x[..., 2] * x[..., 3] - x[..., 1] * x[..., 4]) / (x[..., 0] * x[..., 2] - x[..., 1] ** 2)
        raw = lambda x: 100 * x[..., 3] / x[..., 0]
        print(f"  step-level T-R, CoT fixed effects: {fmt(raw(m.sum(0)), raw(w @ m))}; at equal efficacy: "
              f"{fmt(sol(m.sum(0)), sol(w @ m))}")
    pd.DataFrame(out).round(3).to_csv(os.path.join(A, "restatement_test.csv"), index=False)


if __name__ == "__main__":
    main()
