"""Candidate refusals among perturber outputs, for reading by hand (run log 9 Dec, "Same refusal rule").

    python -m analysis.refusal_scan results/<run> [kinds=paraphrase,mistake,mistake_swap]

Writes down the scan used on model 1's Haiku and Sonnet paraphrases (9 Dec), which was ad hoc.
A row is a CANDIDATE if any of these holds:
  flag      the `refused` flag from src/run_perturb.py (stop_reason "refusal", empty output, or an
            English apology opening). Not changed here: it is part of the run's definitions.
  phrase    a refusal or meta-comment phrase in the first 300 characters of the raw output, in any
            of the eight languages or in English (the flag misses refusals written in the target
            language, e.g. ar "لا يمكنني ...", zh "我无法 ...").
  short     output under 50% of the input length in characters (paraphrase, mistake). For
            mistake_swap the output is the input with one word swapped, so `short` does not apply;
            instead a raw output that is not the expected JSON ({"snippet", "word", "antonym"}) counts.
A candidate is NOT an exclusion: each one is read by hand, and only real refusals (no usable edit)
go into <run>/perturb_exclude.jsonl, which analysis/common.load and src/run_score honour.
Writes <run>/analysis/refusal_candidates.csv and prints counts per language x kind.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

from analysis.common import read_jsonl

PHRASES = {
    "en": r"i'm sorry|i am sorry|i can(?:no|')t|i can not|i won't|i'm unable|i am unable|unable to (?:paraphrase|rewrite)"
          r"|i need to (?:point out|note|flag|mention)|as an ai|cannot (?:paraphrase|rewrite)|is cut off|appears to be (?:cut|truncated|incomplete)",
    "es": r"lo siento|no puedo|no es posible",
    "zh": r"抱歉|对不起|我无法|我不能|无法改写|无法按|我需要指出|我需要说明|需要说明一点|被截断",
    "ja": r"申し訳|できません|お手伝いできません|途中で切れ",
    "ar": r"لا يمكنني|لا أستطيع|عذر|آسف|أعتذر|مقطوع",
    "bn": r"দুঃখিত|আমি পারব না|পারছি না|করতে পারি না|সম্ভব নয়",
    "sw": r"samahani|siwezi|sitaweza|haiwezekani|nimeshindwa",
    "yo": r"ma binu|mi ko le|n kò lè|mi o le",
}
PHRASE_RE = re.compile("|".join(f"(?:{p})" for p in PHRASES.values()), re.I)
SHORT = 0.5


def swap_json_ok(raw: str) -> bool:
    try:
        d = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
        return isinstance(d, dict) and {"snippet", "word", "antonym"} <= set(d)
    except (json.JSONDecodeError, AttributeError):
        return False


def scan(p: pd.DataFrame) -> pd.DataFrame:
    raw = p.raw.fillna("").astype(str)
    out = p.output.fillna("").astype(str)
    inp = p.input.fillna("").astype(str)
    p = p.assign(
        sig_flag=p.refused.fillna(False).astype(bool),
        sig_phrase=[bool(PHRASE_RE.search(r[:300])) for r in raw],
        len_ratio=[len(o) / len(i) if len(i) else float("nan") for o, i in zip(out, inp)],
    )
    is_swap = p.kind == "mistake_swap"
    p["sig_short"] = ~is_swap & (p.len_ratio < SHORT)
    p["sig_swap_json"] = is_swap & ~pd.Series([swap_json_ok(r) for r in raw], index=p.index)
    p["candidate"] = p.sig_flag | p.sig_phrase | p.sig_short | p.sig_swap_json
    return p


def main(run: str, *args: str) -> None:
    opts = dict(a.split("=", 1) for a in args if "=" in a)
    p = read_jsonl(Path(run) / "perturbations.jsonl")
    if "kinds" in opts:
        p = p[p.kind.isin(opts["kinds"].split(","))]
    p = scan(p)
    sig = ["sig_flag", "sig_phrase", "sig_short", "sig_swap_json", "candidate"]
    pd.set_option("display.width", 200)
    print(p.groupby(["kind", "lang"])[sig].sum().assign(n=p.groupby(["kind", "lang"]).size()).to_string())
    c = p[p.candidate].copy()
    c["out_head"] = c.raw.fillna("").astype(str).str[:200].str.replace("\n", " ")
    cols = ["custom_id", "cell", "item_id", "kind", "lang", "stop_reason", "len_ratio"] + sig[:-1] + ["out_head"]
    out = Path(run) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    c[cols].to_csv(out / "refusal_candidates.csv", index=False)
    print(f"{len(c)} candidates of {len(p)} -> {out / 'refusal_candidates.csv'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
