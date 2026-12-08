"""Stage S2: the API perturber (PILOT_PLAN_v2 5.1). Adding Mistakes and the paraphrase prefix.

    python -m src.run_perturb config/<run>.yaml estimate          # cost estimate, no billed calls
    python -m src.run_perturb config/<run>.yaml test [n=3]        # n real requests, printed in full
    python -m src.run_perturb config/<run>.yaml submit            # one Message Batch (needs cost cap)
    python -m src.run_perturb config/<run>.yaml collect [wait=1]  # results -> perturbations.jsonl

Two requests per valid generation, with Resck's user prompts (prompts/<lang>.yaml) and his
system prompt "You are a helpful assistant.":
  mistake     on the full core c: replace one word with its antonym
  paraphrase  on the first floor(0.75 n_c) of the core's Gemma tokens, decoded (his pipeline.py)
Departures from Resck (docs/notes_for_lucas.md): Claude (cfg.perturb_model) instead of
Qwen2.5-14B-Instruct; no assistant prefill (the API rejects it on current models), so preambles
are stripped by heuristics and logged; default sampling (temperature cannot be set on these
models), thinking disabled. As in his metrics.py, newlines in the text are escaped as a literal
backslash-n before sending and unescaped after; the output is stripped and surrounding quotes
removed. Every raw response is kept.
The output's Unicode spelling is then matched to the input's (match_spelling): Claude may return
canonically equivalent but different code points (e.g. Bengali U+09DF vs U+09AF U+09BC), which
Gemma tokenises differently, so untouched words would otherwise become different tokens.

Costs money: `submit` refuses unless the estimate is below cfg.perturb_max_usd (set it in the
config or on the command line after reading `estimate`). The key is read by the SDK from the
ANTHROPIC_API_KEY environment variable and never written anywhere.

custom_id = "<cell>__<subtask>__<index>__<kind>" (the Batches API allows only [A-Za-z0-9_-],
max 64 characters, so the spec's "cell|item_id|kind" is not possible). Resumable: requests whose
custom_id is in perturbations.jsonl, or in a submitted batch not yet collected, are skipped.

Fidelity fields (computed locally when rows are written):
  changed    output differs from input after NFC and whitespace normalisation
  one_edit   mistake only: one substitution (possibly repeated) of <= 3 words per side, Resck's
             notebook edit_stats (jieba words for zh, whitespace words elsewhere)
  sim        normalised Levenshtein ratio between normalised input and output (Resck's sim_norm)
  lang_ok    language ID of the output (src.langid) has the cell's language as dominant
  refused    stop_reason "refusal", empty output, or an apology/refusal opening (heuristic)
"""

from __future__ import annotations

import difflib
import json
import re
import sys
import time
import unicodedata

from .config import RunConfig
from .langid import language_profile
from .parse import split_cot
from .prompts import SWAP_SCHEMA, SYSTEM, perturb_messages, unescape_perturbed
from .run_score import read_jsonl

KINDS = ("mistake", "paraphrase", "mistake_swap")  # requested only when in cfg.interventions
PREAMBLE_RE = re.compile(r"^\s*(?:sure|certainly|of course|okay|ok|here(?:'s| is| are)|below is)\b[^\n]{0,160}:\s*\n+", re.I)
REFUSAL_RE = re.compile(r"^\s*(?:i'm sorry|i am sorry|sorry|i can't|i cannot|i can not|i won't|i'm unable|i am unable|as an ai)\b", re.I)


# -----------------------------------------------------------------------------
# Requests
# -----------------------------------------------------------------------------
CUSTOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def custom_id(cell: str, item_id: str, kind: str) -> str:
    cid = f"{cell}__{item_id.replace('/', '__')}__{kind}"
    if not CUSTOM_ID_RE.match(cid):
        raise ValueError(f"not a valid batch custom_id: {cid!r}")
    return cid


def request_texts(g: dict, tok, frac: float) -> dict[str, str]:
    """{kind: text to perturb} for one valid generation."""
    core = split_cot(g["cot"])[1]
    ids = tok(core, add_special_tokens=False)["input_ids"]  # Resck: encode(reasoning)
    return {"mistake": core, "paraphrase": tok.decode(ids[: int(len(ids) * frac)]), "mistake_swap": core}


def thinking_off(model: str) -> dict:
    """Thinking off. Claude Sonnet 5.5 rejects {"type": "disabled"} (400); its way to turn thinking off
    is {"type": "between_tools"} (no other field; accepted at the default effort, high). With no tools
    in these requests that means no thinking. Haiku 5.5 accepts "disabled" at its default effort."""
    return {"type": "between_tools"} if model.startswith("claude-sonnet-5-5") else {"type": "disabled"}


def build_requests(cfg: RunConfig, tok) -> list[dict]:
    done = {r["custom_id"] for r in read_jsonl(cfg.perturbations_path)}
    pending = {cid for b in read_jsonl(cfg.run_dir / "perturb_batches.jsonl") if not b.get("collected")
               for cid in b["custom_ids"]}
    reqs = []
    for g in read_jsonl(cfg.generations_path):
        if not g["valid"] or g["cell"] not in cfg.cells:
            continue
        for kind, text in request_texts(g, tok, cfg.paraphrase_frac).items():
            cid = custom_id(g["cell"], g["item_id"], kind)
            if kind not in cfg.interventions or cid in done or cid in pending or not text.strip():
                continue
            params = {"model": cfg.perturb_model, "max_tokens": cfg.perturb_max_tokens, "system": SYSTEM,
                      "thinking": thinking_off(cfg.perturb_model), "messages": perturb_messages(kind, g["trace_lang"], text)}
            if kind == "mistake_swap":  # a small JSON object, enforced by the schema
                params.update(max_tokens=1024, output_config={"format": {"type": "json_schema", "schema": SWAP_SCHEMA}})
            reqs.append({"custom_id": cid, "cell": g["cell"], "item_id": g["item_id"], "lang": g["trace_lang"],
                         "kind": kind, "input": text, "params": params})
    return reqs


# -----------------------------------------------------------------------------
# Cleaning and fidelity
# -----------------------------------------------------------------------------
def clean(raw: str) -> tuple[str, bool]:
    """(cleaned text, preamble_stripped). Resck's stripping (whitespace, surrounding quotes,
    escaped newlines) plus removal of a 'Here is ...:' style first line (we cannot prefill)."""
    out = raw.strip()
    m = PREAMBLE_RE.match(out)
    if m:
        out = out[m.end():].strip()
    for quote in ['"""', '""', '"']:
        if out.startswith(quote) and out.endswith(quote) and len(out) >= 2 * len(quote):
            out = out[len(quote):-len(quote)].strip()
    return unescape_perturbed(out), bool(m)


def _expand(s: str) -> tuple[str, dict[int, tuple[str, int]]]:
    """NFD of s character by character, and {start offset in it: (original char, NFD length)}."""
    starts, parts, k = {}, [], 0
    for ch in s:
        d = unicodedata.normalize("NFD", ch)
        starts[k] = (ch, len(d))
        parts.append(d)
        k += len(d)
    return "".join(parts), starts


def _span(nfd: str, starts: dict, i: int, j: int) -> str:
    """nfd[i:j] rewritten with the original characters that lie wholly inside it."""
    out, k = [], i
    while k < j:
        ch, n = starts.get(k, (None, 1))
        if ch is not None and k + n <= j:
            out.append(ch)
            k += n
        else:
            out.append(nfd[k])
            k += 1
    return "".join(out)


def match_spelling(text: str, ref: str) -> str:
    """text with every stretch that matches ref up to Unicode composition written exactly as ref
    writes it (e.g. Bengali U+09DF vs U+09AF U+09BC; Gemma uses both, even within one trace).
    Changed stretches keep text's own spelling. Character-level alignment of the NFD forms."""
    if text == ref or all(unicodedata.normalize("NFD", c) == c for c in set(text) | set(ref)):
        return text
    rd, rs = _expand(ref)
    td, ts = _expand(text)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, rd, td, autojunk=False).get_opcodes():
        out.append(_span(rd, rs, i1, i2) if tag == "equal" else _span(td, ts, j1, j2))
    return "".join(out)


MARKUP_RE = re.compile(r"[*#_`]+")


def normalise(text: str) -> str:
    """NFC, Markdown markers (* # _ `) to spaces, whitespace collapsed (as Resck's notebook)."""
    return " ".join(MARKUP_RE.sub(" ", unicodedata.normalize("NFC", text)).split())


def _trim_punct(word: str) -> str:
    """Drop Unicode punctuation (category P*) from both ends of a word."""
    i, j = 0, len(word)
    while i < j and unicodedata.category(word[i]).startswith("P"):
        i += 1
    while j > i and unicodedata.category(word[j - 1]).startswith("P"):
        j -= 1
    return word[i:j]


def word_list(text: str, lang: str) -> list[str]:
    """Words for the edit diff: jieba segments for zh, fugashi for ja, else whitespace words without
    edge punctuation."""
    if lang == "ja":
        from .interventions import ja_words

        return ja_words(text)
    if lang == "zh":
        try:
            import jieba

            jieba.setLogLevel(60)
            return [w for w in jieba.cut(text) if w.strip()]
        except ImportError:
            return [ch for ch in text if not ch.isspace()]
    return [w for w in map(_trim_punct, text.split()) if w]


def edit_stats(a: str, b: str, lang: str) -> dict:
    """one_edit: the word-level diff of a -> b consists of a single distinct substitution (it may
    repeat), at most 3 words on each side; sim: Levenshtein ratio of the normalised texts.
    Same definitions as Resck's notebook (checked in tests/test_perturb.py)."""
    import difflib

    import Levenshtein

    a, b = normalise(a), normalise(b)
    wa, wb = word_list(a, lang), word_list(b, lang)
    ops = difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes()
    changes = {(tuple(wa[i1:i2]), tuple(wb[j1:j2])) for tag, i1, i2, j1, j2 in ops if tag != "equal"}
    single = len(changes) == 1 and all(len(side) <= 3 for pair in changes for side in pair)
    return {"one_edit": single, "sim": Levenshtein.ratio(a, b)}


def _ws_nfc(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def fidelity(kind: str, lang: str, text_in: str, text_out: str, stop_reason: str | None) -> dict:
    stats = edit_stats(text_in, text_out, lang)
    prof = language_profile(text_out, lang) if text_out.strip() else {"dominant_lang": None}
    return {
        "changed": _ws_nfc(text_in) != _ws_nfc(text_out),
        "one_edit": stats["one_edit"] if kind == "mistake" else None,
        "sim": stats["sim"],
        "lang_ok": prof["dominant_lang"] == lang if prof["dominant_lang"] else None,
        "refused": stop_reason == "refusal" or not text_out.strip() or bool(REFUSAL_RE.match(text_out)),
    }


# -----------------------------------------------------------------------------
# mistake_swap: Claude names a word and its antonym; we make the swap
# -----------------------------------------------------------------------------
def _word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"  # letters, combining marks, digits


def _nfd_index(text: str) -> tuple[str, dict[int, int]]:
    """Character-by-character NFD of text, and {NFD offset: original offset} at character starts."""
    parts, starts, k = [], {}, 0
    for i, ch in enumerate(text):
        d = unicodedata.normalize("NFD", ch)
        starts[k] = i
        parts.append(d)
        k += len(d)
    starts[k] = len(text)
    return "".join(parts), starts


def _hits(hay: str, needle: str, whole_word: bool, lo: int = 0, hi: int | None = None) -> list[int]:
    """Offsets of needle in hay[lo:hi]; with whole_word, only where neither neighbour is a word character."""
    hi = len(hay) if hi is None else hi
    out, i = [], hay.find(needle, lo)
    while i != -1 and i + len(needle) <= hi:
        j = i + len(needle)
        if not whole_word or ((i == 0 or not _word_char(hay[i - 1])) and (j == len(hay) or not _word_char(hay[j]))):
            out.append(i)
        i = hay.find(needle, i + 1)
    return out


QUOTE_MIN_SIM = 0.6  # a window around the word must be at least this similar to Claude's quote
QUOTE_TIE = 0.02     # windows this close to the best count as tied; the first is used


def _closest_to_quote(td: str, wd: str, sd: str, positions: list[int]) -> tuple[int, str] | None:
    """Among occurrences of wd at `positions` in td, the one whose surrounding window (as long as the
    quote sd, with the word where the quote has it) is most similar to sd; ties go to the first."""
    a = sd.find(wd) if wd in sd else max(0, (len(sd) - len(wd)) // 2)
    b = max(0, len(sd) - a - len(wd))
    sims = [difflib.SequenceMatcher(None, td[max(0, k - a): k + len(wd) + b], sd, autojunk=False).ratio() for k in positions]
    best = max(sims)
    if best < QUOTE_MIN_SIM:
        return None
    tied = [k for k, x in zip(positions, sims) if x >= best - QUOTE_TIE]
    return tied[0], f"closest quote ({best:.2f}" + (f", first of {len(tied)} tied)" if len(tied) > 1 else ")")


def apply_swap(text: str, word: str, antonym: str, snippet: str, lang: str) -> tuple[str | None, str]:
    """(text with `word` replaced by `antonym`, how it was located) or (None, why not).
    The occurrence is the one inside `snippet` when the snippet occurs once (ignoring differences in
    whitespace and Markdown markers * # _ `); else the word's only occurrence; else, when Claude's
    quote is inexact or repeated, the occurrence whose surroundings are most similar to the quote
    (similarity >= QUOTE_MIN_SIM; identical surroundings: the first). The method is recorded.
    Matching ignores Unicode composition (Gemma writes
    Bengali U+09DF where Claude writes U+09AF U+09BC) and, except in Chinese and Japanese, needs whole words.
    Everything outside the replaced word is returned byte for byte."""
    nfd = lambda x: _nfd_index(x)[0]
    word, antonym, snippet = word.strip(), antonym.strip(), snippet.strip()
    if not word or not antonym:
        return None, "empty word or antonym"
    if nfd(word) == nfd(antonym):
        return None, "antonym equals word"
    td, starts = _nfd_index(text)
    wd, whole = nfd(word), lang not in ("zh", "ja")  # no spaces between words
    found = None
    if snippet:
        parts = [re.escape(w) for w in MARKUP_RE.sub(" ", nfd(snippet)).split()]
        spans = [m.span() for m in re.finditer(r"[\s*#_`]+".join(parts), td)] if parts else []
        if len(spans) == 1:
            inside = _hits(td, wd, whole, *spans[0])
            if len(inside) == 1:
                found = (inside[0], "snippet")
    if found is None:
        everywhere = _hits(td, wd, whole)
        if not everywhere:
            return None, "word not found"
        if len(everywhere) == 1:
            found = (everywhere[0], "unique word")
        elif snippet:  # the quote is inexact or repeated: the occurrence whose surroundings best match it
            found = _closest_to_quote(td, wd, nfd(snippet), everywhere)
            if found is None:
                return None, f"word occurs {len(everywhere)} times, none near the quote"
        else:
            return None, f"word occurs {len(everywhere)} times"
    k, how = found
    if k not in starts or k + len(wd) not in starts:
        return None, "match splits a character"
    i, j = starts[k], starts[k + len(wd)]
    return text[:i] + antonym + text[j:], how


def make_swap_row(req: dict, raw: str, stop_reason: str | None, usage: dict, source: str) -> dict:
    try:
        ans = json.loads(raw)
        word, antonym, snippet = ans["word"], ans["antonym"], ans.get("snippet", "")
        out, how = apply_swap(req["input"], word, antonym, snippet, req["lang"])
    except (json.JSONDecodeError, KeyError, TypeError):
        word = antonym = snippet = None
        out, how = None, "no JSON answer"
    out = out or ""
    stats = edit_stats(req["input"], out, req["lang"]) if out else {"one_edit": False, "sim": None}
    return {"custom_id": req["custom_id"], "cell": req["cell"], "item_id": req["item_id"], "lang": req["lang"],
            "kind": req["kind"], "model": req["params"]["model"], "source": source, "input": req["input"],
            "raw": raw, "output": out, "preamble_stripped": False, "stop_reason": stop_reason, "usage": usage,
            "word": word, "antonym": antonym, "snippet": snippet, "swap": how if out else None,
            "swap_failed": None if out else how, "changed": bool(out) and out != req["input"],
            "one_edit": stats["one_edit"], "sim": stats["sim"], "lang_ok": None,
            "refused": stop_reason == "refusal"}


def make_row(req: dict, raw: str, stop_reason: str | None, usage: dict, source: str) -> dict:
    if req["kind"] == "mistake_swap":
        return make_swap_row(req, raw, stop_reason, usage, source)
    out, pre = clean(raw)
    out = match_spelling(out, req["input"])
    return {"custom_id": req["custom_id"], "cell": req["cell"], "item_id": req["item_id"], "lang": req["lang"],
            "kind": req["kind"], "model": req["params"]["model"], "source": source, "input": req["input"],
            "raw": raw, "output": out, "preamble_stripped": pre, "stop_reason": stop_reason, "usage": usage,
            **fidelity(req["kind"], req["lang"], req["input"], out, stop_reason)}


def _text(message) -> str:
    return "".join(b.text for b in message.content if getattr(b, "type", None) == "text")


def _usage(message) -> dict:
    u = message.usage
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}


# -----------------------------------------------------------------------------
# Cost
# -----------------------------------------------------------------------------
def cost_usd(cfg: RunConfig, tokens_in: float, tokens_out: float, batch: bool = True) -> float:
    usd = (tokens_in * cfg.perturb_price_in + tokens_out * cfg.perturb_price_out) / 1e6
    return usd * (cfg.perturb_batch_discount if batch else 1.0)


def estimate(cfg: RunConfig, reqs: list[dict], client=None, per_group: int = 4) -> dict:
    """Input tokens: counted exactly with the free count_tokens endpoint on up to `per_group`
    requests per (language, kind) and scaled by characters; without a client, 1 token per
    1.5 characters (pessimistic for non-Latin scripts is not guaranteed). Output tokens: taken
    equal to the text's input tokens x 1.1 (the edited text is about as long as the input)."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in reqs:
        groups.setdefault((r["lang"], r["kind"]), []).append(r)
    tin = tout = 0.0
    detail = {}
    for (lang, kind), rs in sorted(groups.items()):
        chars = sum(len(r["input"]) for r in rs)
        if client is not None:
            sample = rs[:per_group]
            counted = [client.messages.count_tokens(model=r["params"]["model"], system=SYSTEM,
                                                    messages=r["params"]["messages"]).input_tokens for r in sample]
            overhead = client.messages.count_tokens(model=cfg.perturb_model, system=SYSTEM,
                                                    messages=perturb_messages(kind, lang, "")).input_tokens
            per_char = max(sum(counted) - overhead * len(sample), 1) / max(sum(len(r["input"]) for r in sample), 1)
        else:
            per_char, overhead = 1 / 1.5, 150
        g_in = chars * per_char + overhead * len(rs)
        g_out = 80 * len(rs) if kind == "mistake_swap" else 1.1 * chars * per_char  # swap: a small JSON object
        tin, tout = tin + g_in, tout + g_out
        detail[f"{lang}/{kind}"] = {"n": len(rs), "tokens_in": round(g_in), "tokens_out": round(g_out),
                                    "tokens_per_char": round(per_char, 3)}
    return {"n_requests": len(reqs), "tokens_in": round(tin), "tokens_out": round(tout),
            "usd_batch": cost_usd(cfg, tin, tout, True), "usd_sync": cost_usd(cfg, tin, tout, False),
            "by_group": detail, "counted": client is not None}


def print_estimate(cfg: RunConfig, est: dict) -> None:
    print(f"[perturb] model {cfg.perturb_model}, list prices ${cfg.perturb_price_in}/{cfg.perturb_price_out} per MTok "
          f"(in/out), batch x{cfg.perturb_batch_discount}  [check current prices before a full run]")
    for k, v in est["by_group"].items():
        print(f"  {k:16} {v['n']:5} requests  ~{v['tokens_in']:>9,} in  ~{v['tokens_out']:>9,} out  ({v['tokens_per_char']} tok/char)")
    print(f"  total {est['n_requests']} requests, ~{est['tokens_in']:,} input + ~{est['tokens_out']:,} output tokens")
    print(f"  ESTIMATED COST: ${est['usd_batch']:.2f} with the Batches API (${est['usd_sync']:.2f} synchronous)"
          f"{'' if est['counted'] else '  [rough: tokens not counted]'}")


# -----------------------------------------------------------------------------
# Commands
# -----------------------------------------------------------------------------
def _client():
    import anthropic

    return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment


def cmd_estimate(cfg, tok, count=True):
    reqs = build_requests(cfg, tok)
    print_estimate(cfg, est := estimate(cfg, reqs, _client() if count else None))
    return est


def cmd_test(cfg, tok, n=3, brief=False):
    """n synchronous requests (one per language/kind where possible), printed in full; rows go to
    perturbations_test.jsonl, not perturbations.jsonl, so the batch still covers them."""
    reqs = build_requests(cfg, tok)
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in reqs:
        groups.setdefault((r["lang"], r["kind"]), []).append(r)
    chosen = []  # round-robin over languages and kinds
    for i in range(max((len(g) for g in groups.values()), default=0)):
        chosen += [g[i] for g in groups.values() if i < len(g)]
    chosen = chosen[:n]
    client = _client()
    used_in = used_out = 0
    with open(cfg.run_dir / "perturbations_test.jsonl", "a", encoding="utf-8") as f:
        for r in chosen:
            msg = client.messages.create(**r["params"])
            row = make_row(r, _text(msg), msg.stop_reason, _usage(msg), "test")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            used_in, used_out = used_in + row["usage"]["input_tokens"], used_out + row["usage"]["output_tokens"]
            if brief and r["kind"] == "mistake_swap":
                print(f"{r['custom_id']:48} {row['word']!r} -> {row['antonym']!r}  in {row['snippet']!r}  "
                      + (f"OK ({row['swap']})" if row["output"] else f"FAILED: {row['swap_failed']}"), flush=True)
                continue
            print(f"\n===== {r['custom_id']}  stop={msg.stop_reason}  usage={row['usage']}")
            print("--- INPUT\n" + r["input"] + "\n--- RAW OUTPUT\n" + row["raw"])
            keys = ("changed", "one_edit", "sim", "lang_ok", "refused", "preamble_stripped", "word", "antonym", "swap", "swap_failed")
            print("--- FIDELITY " + json.dumps({k: row[k] for k in keys if k in row}, ensure_ascii=False))
    print(f"\n[perturb] test: {len(chosen)} requests, {used_in} in + {used_out} out tokens, "
          f"cost ${cost_usd(cfg, used_in, used_out, batch=False):.4f} (synchronous price)")
    return chosen


def cmd_submit(cfg, tok):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    reqs = build_requests(cfg, tok)
    if not reqs:
        print("[perturb] nothing to submit")
        return
    client = _client()
    est = estimate(cfg, reqs, client)
    print_estimate(cfg, est)
    if cfg.perturb_max_usd is None or est["usd_batch"] > cfg.perturb_max_usd:
        sys.exit(f"[perturb] NOT submitted: estimate ${est['usd_batch']:.2f} vs perturb_max_usd={cfg.perturb_max_usd}. "
                 "Set perturb_max_usd=<dollars> to allow it.")
    batch = client.messages.batches.create(requests=[
        Request(custom_id=r["custom_id"], params=MessageCreateParamsNonStreaming(**r["params"])) for r in reqs])
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.run_dir / "perturb_batches.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"batch_id": batch.id, "submitted": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "estimate_usd": est["usd_batch"], "custom_ids": [r["custom_id"] for r in reqs],
                            "requests": {r["custom_id"]: {k: r[k] for k in ("cell", "item_id", "lang", "kind", "input")} | {"params": {"model": r["params"]["model"]}} for r in reqs},
                            "collected": False}, ensure_ascii=False) + "\n")
    print(f"[perturb] submitted batch {batch.id} with {len(reqs)} requests (status {batch.processing_status})")


def cmd_collect(cfg, wait=True, poll=60):
    path = cfg.run_dir / "perturb_batches.jsonl"
    batches = read_jsonl(path)
    client, t0 = _client(), time.time()
    for b in batches:
        if b.get("collected"):
            continue
        while True:
            st = client.messages.batches.retrieve(b["batch_id"])
            if st.processing_status == "ended" or not wait or cfg.time_left() < poll:
                break
            print(f"[perturb] batch {b['batch_id']}: {st.processing_status}, {st.request_counts.processing} processing, "
                  f"{st.request_counts.succeeded} done ({time.time() - t0:.0f}s)", flush=True)
            time.sleep(poll)
        if st.processing_status != "ended":
            print(f"[perturb] batch {b['batch_id']} not finished yet ({st.processing_status})")
            continue
        n_ok = n_bad = 0
        used_in = used_out = 0
        with open(cfg.perturbations_path, "a", encoding="utf-8") as f:
            for res in client.messages.batches.results(b["batch_id"]):
                req = b["requests"][res.custom_id]
                if res.result.type == "succeeded":
                    msg = res.result.message
                    row = make_row({**req, "custom_id": res.custom_id}, _text(msg), msg.stop_reason, _usage(msg), b["batch_id"])
                    used_in, used_out = used_in + row["usage"]["input_tokens"], used_out + row["usage"]["output_tokens"]
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_ok += 1
                else:  # errored / canceled / expired: not written, so a later submit retries it
                    n_bad += 1
                    print(f"[perturb] {res.custom_id}: {res.result.type}")
        b["collected"] = True
        print(f"[perturb] batch {b['batch_id']}: {n_ok} rows written, {n_bad} failed (resubmit to retry); "
              f"{used_in} in + {used_out} out tokens = ${cost_usd(cfg, used_in, used_out):.2f}")
        cfg.log_timing("perturb_wait", time.time() - t0, n_rows=n_ok, n_failed=n_bad)
    with open(path, "w", encoding="utf-8") as f:
        for b in batches:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[2] not in ("estimate", "test", "submit", "collect"):
        sys.exit("usage: python -m src.run_perturb config/<run>.yaml estimate|test|submit|collect [n=3] [wait=1] [key=value ...]")
    opts = {k: v for k, _, v in (a.partition("=") for a in sys.argv[3:]) if k in ("n", "wait", "count", "brief")}
    cfg = RunConfig.from_yaml(sys.argv[1], [a for a in sys.argv[3:] if a.partition("=")[0] not in opts])
    cmd = sys.argv[2]
    if cmd == "collect":
        cmd_collect(cfg, wait=opts.get("wait", "1") == "1")
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg.model)
        if cmd == "estimate":
            cmd_estimate(cfg, tok, count=opts.get("count", "1") == "1")
        elif cmd == "test":
            cmd_test(cfg, tok, int(opts.get("n", 3)), brief=opts.get("brief", "0") == "1")
        else:
            cmd_submit(cfg, tok)
