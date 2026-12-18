"""Agreement per question between the contextual metrics and the parametric ones, on the shared traces.

    python agreement_table.py <contextual_results folder> <partner_results_v3/per_cot.csv>

Spearman rho per language, plus the mean over the 6 languages without Yoruba. 95% CIs resample questions (4,000 draws),
keeping each question's languages together. Contextual scores are rounded to 4 decimals first: 73% of the paraphrase
scores are below 1e-4 in size, and unrounded ranks would order numerical noise.
Writes agreement_shared_traces.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(sys.argv[1])
L = ["en", "es", "zh", "ja", "ar", "bn", "yo"]
METRICS = ["early_third", "filler_per_token", "filler_per_char", "paraphrase"]
SCORES = ["delta_logp_norm", "answer_changed"]
PARA = {"FF_cont_direct_Cp": "before (direct answer)", "FF_cont_cot": "before (CoT answer)",
        "FF_cont_IS_cot": "after (CoT answer)", "FF_cont_IS_direct_Cp": "after (direct answer)",
        "g_cot": "control flip rate (CoT answer)", "g_direct_Cp": "control flip rate (direct answer)"}


def rho(x, y):
    k = ~(np.isnan(x) | np.isnan(y))
    x, y = rankdata(x[k]), rankdata(y[k])
    return np.corrcoef(x, y)[0, 1] if len(x) > 5 and x.std() > 0 and y.std() > 0 else np.nan


D = pd.read_csv(OUT / "per_question_by_letter.csv.gz")
D = D[D.setting == "shared_A"]
H = pd.read_csv(sys.argv[2])
ids = sorted(H.id.unique())
draws = np.random.default_rng(20261218).integers(0, len(ids), (4000, len(ids)))
col = lambda df, l, c: df[df.lang == l].set_index("id")[c].reindex(ids).to_numpy(float)
rows = []
for score in SCORES:
    for metric in METRICS:
        X = {l: np.round(col(D[D.metric == metric], l, score), 4) for l in L}
        for f, when in PARA.items():
            Y = {l: col(H, l, f) for l in L}
            e = {l: rho(X[l], Y[l]) for l in L}
            b = {l: np.array([rho(X[l][i], Y[l][i]) for i in draws]) for l in L}
            e["mean_no_yo"], b["mean_no_yo"] = np.mean([e[l] for l in L[:6]]), np.mean([b[l] for l in L[:6]], 0)
            for l in e:
                n = "" if l == "mean_no_yo" else int((~np.isnan(X[l]) & ~np.isnan(Y[l])).sum())
                lo, hi = np.nanpercentile(b[l], [2.5, 97.5])
                rows.append([score, metric, f, when, l, n, round(e[l], 3), round(lo, 3), round(hi, 3)])
T = pd.DataFrame(rows, columns=["contextual_score", "contextual_metric", "parametric_metric", "role", "lang", "n", "rho", "ci_low", "ci_high"])
T.to_csv(OUT / "agreement_shared_traces.csv", index=False)
