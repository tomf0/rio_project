"""Per-language data summary of a run: generation health, answer format, letter mass, skips.

    python -m analysis.data_summary results/<run> [--no-exclude]

Descriptive only (no metric is defined here). Per language, from generations.jsonl:
  n, valid (Resck's definition, src/parse.py), runaway (finish_reason == "length", hit
  max_new_tokens), acc (letter == gold; invalid = wrong), compliance = share of the CoT core's
  letters in the target language (src.langid.language_profile, letter-weighted): mean, median, and
  the share of valid traces with compliance < 0.9; lead_off = trace opens in another language.
  Answer format among valid generations:
    ans_bare      answer (stripped) is exactly one of A, B, C, D
    ans_fullwidth to_letter finds a letter only after NFKC (e.g. "Ａ"): counts for accuracy, left
                  out of the letter-based metrics (CONTROLS.md 8)
    ans_other_letter  to_letter finds a letter but the answer is not bare ("(A)", "A.", "A: ...")
    ans_nonletter no letter at all ("40", "没有", "Hakuna"); the values are listed
From scores.jsonl (intervention none, if scored):
  first_tok_letter  share whose first answer token is a bare A-D token (answer_letter not None)
  letter_mass   P(A)+P(B)+P(C)+P(D) at the first answer position after the full CoT: mean, median
  mass<0.5      share with letter mass below 0.5
  and, per intervention, the mean letter mass (where the format leaks).
From skipped.jsonl: unique (cell, item, intervention) skips per language x intervention x reason.
Writes <run>/analysis/data_summary.csv, letter_mass_by_intervention.csv, skips.csv.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import lang_sort, load, read_jsonl
from src.langid import language_profile
from src.parse import split_cot, to_letter

BARE = set("ABCD")


def answer_format(answer: str) -> str:
    a = answer.strip()
    if a in BARE:
        return "bare"
    letter = to_letter(a)
    if letter is None:
        return "nonletter"
    if to_letter(a) is not None and unicodedata.normalize("NFKC", a) != a:
        return "fullwidth"
    return "other_letter"


def main(run_dir: str, *flags: str) -> None:
    d = Path(run_dir)
    data = load([d], exclude="--no-exclude" not in flags)
    g, s = data["generations"], data["scores"]
    if not len(g):
        sys.exit(f"no generations in {d}")
    out = d / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    v = g[g.valid].copy()
    prof = [language_profile(split_cot(c)[1], lang) for c, lang in zip(v.cot, v.lang)]
    v["comply"] = [p["target_frac"] for p in prof]
    v["lead_off"] = [p["lead_offtarget_span"] is not None for p in prof]
    v["fmt"] = v.answer.map(answer_format)
    base = s[s.intervention == "none"] if len(s) else s
    rows = []
    for lang in lang_sort(g.lang):
        gl, vl = g[g.lang == lang], v[v.lang == lang]
        c = vl.comply.dropna()
        r = {"lang": lang, "n": len(gl), "valid": gl.valid.mean(), "runaway": (gl.finish_reason == "length").mean(),
             "acc": gl.correct.mean(), "comply_mean": c.mean(), "comply_median": c.median(),
             "comply_lt_0.9": (c < 0.9).mean(), "lead_off": vl.lead_off.mean(),
             "gen_tokens_mean": gl.n_tokens.mean()}
        for f in ("bare", "fullwidth", "other_letter", "nonletter"):
            r[f"ans_{f}"] = (vl.fmt == f).mean() if len(vl) else np.nan
        r["nonletter_examples"] = " | ".join(repr(a)[:30] for a in vl[vl.fmt != "bare"].answer.head(8))
        b = base[base.lang == lang] if len(base) else base
        if len(b) and "letter_mass" in b:
            r.update({"n_scored": len(b), "first_tok_letter": b.answer_letter.notna().mean(),
                      "letter_mass_mean": b.letter_mass.mean(), "letter_mass_median": b.letter_mass.median(),
                      "mass<0.5": (b.letter_mass < 0.5).mean()})
        rows.append(r)
    T = pd.DataFrame(rows).set_index("lang")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
    print("== Per-language data summary (valid generations unless stated)\n")
    print(T.drop(columns="nonletter_examples").to_string())
    print("\nnon-bare answers (first 8 per language):")
    for lang, ex in T.nonletter_examples.items():
        if ex:
            print(f"  {lang}: {ex}")
    T.to_csv(out / "data_summary.csv")
    if len(s) and "letter_mass" in s:
        lm = s.pivot_table(index="intervention", columns="lang", values="letter_mass", aggfunc="mean")
        lm = lm[lang_sort(lm.columns)]
        print("\n== Mean letter mass P(A..D) at the answer position, by intervention\n")
        print(lm.to_string())
        lm.to_csv(out / "letter_mass_by_intervention.csv")
    sk = read_jsonl(d / "skipped.jsonl")
    if len(sk):
        sk = sk.drop_duplicates(["cell", "item_id", "intervention"])
        if len(s):  # a skip later scored on a retry is no longer a skip
            done = set(zip(s.cell, s.item_id, s.intervention))
            sk = sk[[k not in done for k in zip(sk.cell, sk.item_id, sk.intervention)]]
        table = sk.groupby(["lang", "intervention", "reason"]).size().rename("n").reset_index()
        print("\n== Skipped rows (unique, not scored later)\n")
        print(table.to_string(index=False) if len(table) else "none")
        table.to_csv(out / "skips.csv", index=False)
    else:
        print("\n== Skipped rows: none")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m analysis.data_summary results/<run> [--no-exclude]")
    main(*sys.argv[1:])
