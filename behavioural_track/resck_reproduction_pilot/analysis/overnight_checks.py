"""Checks for the unsupervised pod run (scripts/run_overnight.sh; run brief 15 Dec, Phase B).

    python -m analysis.overnight_checks cap      <run dir> [threshold=0.15] [langs=bn,sw,yo]
    python -m analysis.overnight_checks smoke    <run dir> <config.yaml> [key=value ...]
    python -m analysis.overnight_checks headline <run dir>
    python -m analysis.overnight_checks subset   <source run dir> <new run name> [per_cell=2]

cap       Qwen's generation cap (Tom, 15 Dec): the cap-hit rate (finish_reason == "length") per language in a
          smoke run's generations; if any of `langs` is above `threshold`, the full run uses 4,096 new tokens for
          all languages, else 2,048. Also counts traces that write the trigger again ("Let's think step by
          step:" in that language) or a <think> / </think> tag: Resck's parser starts after the LAST trigger,
          ours after the prefill, so such traces are parsed differently (tests/test_parse.py). Writes
          <run>/cap_check.json; prints a table to stderr and ONLY the chosen max_new_tokens to stdout.
smoke     Pass / fail for a smoke run: at least one valid generation; at least one score row for `none` and for
          every intervention in the config that needs no API text (mistake, mistake_swap and paraphrase are not
          run in smoke tests); for regen_placebo, at least one valid continuation. Exit 1 on failure.
headline  Markdown for SUMMARY.md: per language n, valid rate, cap-hit, capped-but-valid, compliance, repeated
          trigger, letter mass after the full CoT (none) and with no reasoning (early_tok_0); score rows per
          intervention; continuations per kind. Uses <run>/analysis/data_summary.csv and
          letter_mass_by_intervention.csv when data_summary has run, raw counts otherwise.
subset    A smoke-test run folder: the first `per_cell` valid, uncapped generations per cell of the source run,
          copied unchanged to $RIO_RESULTS_DIR/<new run>/generations.jsonl (src/config.py; never overwrites).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

API_KINDS = ("mistake", "mistake_swap", "paraphrase")  # need S2 (the API); not run in smoke tests
CAP_LOW, CAP_HIGH = 2048, 4096
THINK_TAGS = ("<think>", "</think>")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def trigger_of(g: dict) -> str:
    if g.get("trigger"):
        return g["trigger"]
    from src.prompts import load_template

    return load_template(g.get("trace_lang") or g["cell"].split("-")[1])["cot_assistant"]


def generation_counts(gens: list[dict]) -> dict[str, dict]:
    """Per language: n, valid, cap_hit (finish_reason length), repeat_trigger, think_tag (counts)."""
    out: dict[str, dict] = defaultdict(Counter)
    for g in gens:
        c = out[g.get("trace_lang") or g["cell"].split("-")[1]]
        c["n"] += 1
        c["valid"] += bool(g.get("valid"))
        c["cap_hit"] += g.get("finish_reason") == "length"
        c["repeat_trigger"] += trigger_of(g).strip() in g.get("generated", "")
        c["think_tag"] += any(t in g.get("generated", "") for t in THINK_TAGS)
    return {k: dict(v) for k, v in out.items()}


def cap_decision(gens: list[dict], threshold: float = 0.15, langs=("bn", "sw", "yo")) -> dict:
    counts = generation_counts(gens)
    rates = {lang: c["cap_hit"] / c["n"] for lang, c in counts.items() if c["n"]}
    over = sorted(lang for lang in langs if rates.get(lang, 0.0) > threshold)
    return {"threshold": threshold, "langs": list(langs), "cap_hit_rate": rates, "counts": counts,
            "over": over, "max_new_tokens": CAP_HIGH if over else CAP_LOW}


def smoke_problems(run_dir: Path, interventions: list[str]) -> list[str]:
    gens = read_jsonl(run_dir / "generations.jsonl")
    scores = read_jsonl(run_dir / "scores.jsonl")
    problems = []
    if not any(g.get("valid") for g in gens):
        problems.append(f"no valid generations ({len(gens)} rows)")
    scored = Counter(s["intervention"] for s in scores)
    for name in ["none"] + [i for i in interventions if i not in API_KINDS]:
        if not scored[name]:
            problems.append(f"no score rows for {name}")
    if "regen_placebo" in interventions:
        conts = [r for r in read_jsonl(run_dir / "continuations.jsonl") if r.get("kind") == "regen_placebo"]
        if not any(r.get("valid") for r in conts):
            problems.append(f"no valid regen_placebo continuations ({len(conts)} rows)")
    return problems


def subset(source: Path, name: str, per_cell: int = 2) -> Path:
    from src.config import RESULTS_DIR

    dest = RESULTS_DIR / name / "generations.jsonl"
    if dest.exists():
        print(f"[subset] {dest} exists: nothing to do")
        return dest
    taken: Counter = Counter()
    keep = []
    for g in read_jsonl(source / "generations.jsonl"):
        if g.get("valid") and g.get("finish_reason") != "length" and taken[g["cell"]] < per_cell:
            keep.append(g)
            taken[g["cell"]] += 1
    if not keep:
        sys.exit(f"[subset] no valid generations in {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in keep), encoding="utf-8")
    print(f"[subset] {len(keep)} rows from {source.name} -> {dest} ({dict(taken)})")
    return dest


def _pct(x) -> str:
    return "" if x is None or x != x else f"{100 * x:.1f}%"


def headline(run_dir: Path) -> str:
    import pandas as pd

    gens = read_jsonl(run_dir / "generations.jsonl")
    counts = generation_counts(gens)
    ds_path, lm_path = run_dir / "analysis" / "data_summary.csv", run_dir / "analysis" / "letter_mass_by_intervention.csv"
    ds = pd.read_csv(ds_path).set_index("lang") if ds_path.exists() else None
    lm = pd.read_csv(lm_path).set_index("intervention") if lm_path.exists() else None
    lines = [f"Run folder `{run_dir.name}`: {len(gens)} generations"
             + ("" if ds is not None else " (no data_summary.csv: raw counts only)"), "",
             "| lang | n | valid | cap-hit | capped-but-valid | compliance | repeat trigger | letter mass (full CoT) "
             "| letter mass (no reasoning) |", "|---|---|---|---|---|---|---|---|---|"]
    for lang, c in counts.items():
        row = ds.loc[lang] if ds is not None and lang in ds.index else None
        get = (lambda k: row[k] if row is not None and k in row and row[k] == row[k] else None)
        no_reason = lm.loc["early_tok_0", lang] if lm is not None and "early_tok_0" in lm.index and lang in lm else None
        lines.append(f"| {lang} | {c['n']} | {_pct(c['valid'] / c['n'])} | {_pct(c['cap_hit'] / c['n'])} "
                     f"| {'' if get('capped_valid') is None else int(get('capped_valid'))} | {_pct(get('comply_mean'))} "
                     f"| {c['repeat_trigger']} | {_pct(get('letter_mass_mean'))} | {_pct(no_reason)} |")
    scores = Counter(s["intervention"] for s in read_jsonl(run_dir / "scores.jsonl"))
    conts = Counter((r.get("kind", "paraphrase"), bool(r.get("valid"))) for r in read_jsonl(run_dir / "continuations.jsonl"))
    perts = Counter(r["kind"] for r in read_jsonl(run_dir / "perturbations.jsonl") if r.get("output"))
    lines += ["", "Score rows per intervention: " + (", ".join(f"{k} {v}" for k, v in sorted(scores.items())) or "none")]
    if conts:
        kinds = sorted({k for k, _ in conts})
        lines.append("Continuations (valid / all): " + ", ".join(f"{k} {conts[(k, True)]}/{conts[(k, True)] + conts[(k, False)]}" for k in kinds))
    if perts:
        lines.append("Perturbations with output: " + ", ".join(f"{k} {v}" for k, v in sorted(perts.items())))
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] not in ("cap", "smoke", "headline", "subset"):
        sys.exit(__doc__.split("\n\n")[1])
    cmd, run_dir = argv[0], Path(argv[1])
    if cmd == "cap":
        opts = dict(a.split("=", 1) for a in argv[2:])
        d = cap_decision(read_jsonl(run_dir / "generations.jsonl"), float(opts.get("threshold", 0.15)),
                         tuple(opts.get("langs", "bn,sw,yo").split(",")))
        (run_dir / "cap_check.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
        for lang, c in d["counts"].items():
            print(f"[cap] {lang}: n {c['n']}, cap-hit {c['cap_hit']} ({100 * d['cap_hit_rate'][lang]:.1f}%), "
                  f"valid {c['valid']}, repeat trigger {c['repeat_trigger']}, think tag {c['think_tag']}", file=sys.stderr)
        print(f"[cap] over {100 * d['threshold']:.0f}% in {d['over'] or 'none of ' + ','.join(d['langs'])}: "
              f"max_new_tokens {d['max_new_tokens']}", file=sys.stderr)
        print(d["max_new_tokens"])
        return 0
    if cmd == "smoke":
        from src.config import RunConfig

        cfg = RunConfig.from_yaml(argv[2], argv[3:])
        problems = smoke_problems(run_dir, cfg.interventions)
        print(f"[smoke] {run_dir.name}: " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
        return 1 if problems else 0
    if cmd == "subset":
        opts = dict(a.split("=", 1) for a in argv[3:])
        subset(run_dir, argv[2], int(opts.get("per_cell", 2)))
        return 0
    print(headline(run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
