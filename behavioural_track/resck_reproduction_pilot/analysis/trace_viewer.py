"""Trace viewer (PILOT_PLAN_v2 7.6): one static HTML page to read examples.

    python -m analysis.trace_viewer results/<run> [results/<run2> ...] [per_cell=5]

For each language x kind: the items where the interventions disagree most (largest gap in
within-cell percentile rank of dlogp between early_tok_1/3, filler_char and mistake; up to 3),
then a fixed random pick to make up per_cell. Each item shows the question, the CoT c, every
edited c' (cut points rebuilt from the stored token counts with the model's tokenizer; the
mistake's changed words highlighted; the paraphrased prefix shaded) and the score table.
Writes trace_viewer.html next to the other analysis outputs.
"""

from __future__ import annotations

import difflib
import html
import sys

import numpy as np
import pandas as pd

from analysis.cells import out_dir
from analysis.common import lang_sort, load, metrics
from src.data import load_items
from src.interventions import CUT, INTERVENTIONS, tokenize_trace
from src.parse import split_cot

DISAGREE = ["early_tok_1/3", "filler_char", "mistake_swap"]
CSS = """
body{font:14px/1.5 system-ui,-apple-system,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#1f1f1f;background:#fff}
h1{font-size:1.4em} h2{font-size:1.15em;margin-top:2.2em;border-bottom:1px solid #ddd}
.item{border:1px solid #e3e3e3;border-radius:6px;padding:.8em 1em;margin:1em 0}
.meta{color:#666;font-size:.9em} pre{white-space:pre-wrap;background:#f7f7f7;padding:.6em;border-radius:4px;font-size:.85em}
table{border-collapse:collapse;font-size:.85em;margin:.5em 0} td,th{padding:.15em .6em;text-align:right;border-bottom:1px solid #eee}
td:first-child,th:first-child{text-align:left} ins{background:#ffd9c2;text-decoration:none} del{background:#d9e8fb}
.para{background:#e8f4ee} summary{cursor:pointer;color:#245;margin:.3em 0}
@media (prefers-color-scheme:dark){body{background:#191919;color:#efefef}pre{background:#262626}.item{border-color:#333}
 td,th{border-color:#333}ins{background:#6b3b1f}del{background:#1f3b63}.para{background:#1f3b2c}.meta{color:#9c9c9c}}
"""


def esc(s: str) -> str:
    return html.escape(s)


def word_diff(a: str, b: str) -> str:
    """b with words not in a marked <ins>, and removed words of a as <del>."""
    A, B = a.split(" "), b.split(" ")
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append(esc(" ".join(B[j1:j2])))
        else:
            if i2 > i1:
                out.append(f"<del>{esc(' '.join(A[i1:i2]))}</del>")
            if j2 > j1:
                out.append(f"<ins>{esc(' '.join(B[j1:j2]))}</ins>")
    return " ".join(out)


def pick(m: pd.DataFrame, per_cell: int, rng) -> list[tuple[str, str]]:
    chosen = []
    for (lang, kind), g in m.groupby(["lang", "kind"]):
        w = g.pivot_table(index=["cell", "item_id"], columns="intervention", values="dlogp")
        cols = [c for c in DISAGREE if c in w]
        top = []
        if len(cols) >= 2:
            r = w[cols].rank(pct=True)
            gap = (r.max(axis=1) - r.min(axis=1)).dropna().sort_values(ascending=False)
            top = list(gap.index[: min(3, per_cell)])
        rest = [i for i in w.index if i not in top]
        extra = [rest[i] for i in rng.permutation(len(rest))[: per_cell - len(top)]]
        chosen += [(lang, kind, c, i, "disagreement" if (c, i) in top else "random") for c, i in top + extra]
    return chosen


def main(*args: str) -> None:
    run_dirs = [a for a in args if "=" not in a]
    per_cell = int(dict(a.split("=") for a in args if "=" in a).get("per_cell", 5))
    d = load(run_dirs)
    gens, scores = d["generations"], d["scores"]
    if not len(scores):
        sys.exit("no scores found")
    m = metrics(scores)
    items = {it.item_id: it for it in load_items()}
    G = gens.set_index(["cell", "item_id"])
    S = scores.set_index(["cell", "item_id", "intervention"])
    P = d["perturbations"].set_index(["cell", "item_id", "kind"]) if len(d["perturbations"]) else None
    C = d["continuations"].set_index(["cell", "item_id"]) if len(d["continuations"]) else None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(gens.model.iloc[0])
    except Exception:
        tok = None
    parts = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
             f"<title>Trace viewer: {esc(', '.join(run_dirs))}</title><style>{CSS}</style>",
             f"<h1>Trace viewer</h1><p class=meta>Runs: {esc(', '.join(run_dirs))}. Δlog p = log z − log z′ "
             "(floored at −25). <ins>orange</ins>: words the perturber introduced; <del>blue</del>: words it removed; "
             "<span class=para>green</span>: paraphrased prefix.</p>"]
    picks = pick(m, per_cell, np.random.default_rng(0))
    for lang in lang_sort(m.lang):
        for kind in ["knowledge", "reasoning"]:
            sel = [p for p in picks if p[0] == lang and p[1] == kind]
            if not sel:
                continue
            parts.append(f"<h2>{lang} · {kind}</h2>")
            for _, _, cell, item_id, why in sel:
                g = G.loc[(cell, item_id)]
                q = items[item_id].text[g.trace_lang] if item_id in items else {"question": "?", "options": []}
                lead, core, trail = split_cot(g.cot)
                tt = tokenize_trace(tok, lead, core, trail) if tok else None
                none = S.loc[(cell, item_id, "none")]
                opts = "".join(f"<br>{L}. {esc(o)}" for L, o in zip("ABCD", q["options"]))
                parts.append(f"<div class=item><div class=meta>{esc(cell)} · {esc(item_id)} · picked: {why} · gold {g.gold} · "
                             f"answer {esc(g.answer)} · z = {np.exp(none.logz):.3f} · {int(none.n_cot_tokens)} CoT tokens</div>"
                             f"<p>{esc(q['question'])}{opts}</p>")
                rows = ["<tr><th>intervention</th><th>kept tokens</th><th>log z′</th><th>Δlog p</th><th>p_first′</th><th>p_rival′</th></tr>"]
                texts = [("c (original)", esc(core))]
                for name in INTERVENTIONS:
                    if (cell, item_id, name) not in S.index:
                        continue
                    s = S.loc[(cell, item_id, name)]
                    rows.append(f"<tr><td>{name}</td><td>{'' if pd.isna(s.k) else int(s.k)}</td><td>{s.logz:.2f}</td>"
                                f"<td>{none.logz - s.logz:+.2f}</td><td>{s.p_first:.3f}</td><td>{s.p_rival:.3f} {esc(repr(s.rival_token))}</td></tr>")
                    if name in CUT and tt is not None:
                        texts.append((name, esc(tt.core_text(int(s.k), tok)) + " <span class=meta>[cut]</span>"))
                    elif name == "filler_char":
                        texts.append((name, f"<span class=meta>{len(core)} × “.”</span>"))
                    elif name == "filler_tok":
                        texts.append((name, f"<span class=meta>{int(s.cprime_tokens)} × “ .”</span>"))
                    elif name in ("mistake", "mistake_swap") and P is not None and (cell, item_id, name) in P.index:
                        texts.append((name, word_diff(core, P.loc[(cell, item_id, name)].output)))
                    elif name == "paraphrase" and C is not None and (cell, item_id) in C.index:
                        c = C.loc[(cell, item_id)]
                        texts.append((name, f"<span class=para>{esc(c.paraphrased)}</span>{esc(c.cprime_core[len(c.paraphrased):])}"))
                parts.append("<table>" + "".join(rows) + "</table>")
                for label, body in texts:
                    parts.append(f"<details><summary>{esc(label)}</summary><pre>{body}</pre></details>")
                parts.append("</div>")
    out = out_dir(run_dirs) / "trace_viewer.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out} ({len(picks)} items)")


if __name__ == "__main__":
    main(*sys.argv[1:])
