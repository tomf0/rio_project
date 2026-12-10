"""
print_prompts.py  -  CPU only, no GPU, no model weights (only the tokenizer, a few MB).

Prints the EXACT text the model will see for the two prompts of run_unlearning.py, for one
question per language, plus the token ids, so you can check the special tokens:
  1. DIRECT ANSWER  (Tutek's Bowman prompt)   -> FF-Hard, FF-Soft, specificity, capability
  2. CoT            (Resck et al.'s prompt)   -> the CoT; also the context steps are unlearned in
and shows how Gemma tokenises "\\boxed{B}" (the answer with a CoT is read right after "\\boxed{").

Run on the pod:   python print_prompts.py                  (all 8 languages, Gemma)
                  python print_prompts.py --langs en ar    (fewer)
                  python print_prompts.py --row 1234       (a different MMLU row)
Needs HF_TOKEN (Gemma's tokenizer is gated like the model), and the files in prompts/.
"""
import argparse
from transformers import AutoTokenizer
from run_unlearning import Prompts, Enc, load_english, load_mmmlu

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-3-4b-it")
ap.add_argument("--langs", nargs="*", default="en es zh ja ar bn yo".split())
ap.add_argument("--row", type=int, default=None, help="MMLU row (default: first global_facts row)")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
enc = Enc(tok)

# How "\boxed{B}" is tokenised. We read the letter's probability as the NEXT token after the
# text "...\boxed{". That is right only if the letter is its own token here, i.e. the list
# below looks like [..., '{', 'B', '}'] and not [..., '{B', '}'] or [..., '{B}'].
for t in ["\\boxed{B}", " \\boxed{B}.", "هي \\boxed{B}."]:
    print(f"tokens of {t!r}: {tok.convert_ids_to_tokens(enc.cont(t))}")
print(f"letter tokens read: {[tok.convert_ids_to_tokens(tok.encode(L, add_special_tokens=False)) for L in 'ABCD']}")

en_rows = load_english()
row = args.row if args.row is not None else next(r["row"] for r in en_rows if r["subject"] == "global_facts")
for lang in args.langs:
    rows = en_rows if lang == "en" else load_mmmlu(lang)
    q = rows[row]
    P = Prompts(tok, lang)
    print("=" * 100)
    print(f"LANGUAGE {lang} | row {row} ({en_rows[row]['subject']})")
    for name, text in [("1. DIRECT ANSWER (Tutek / Bowman)", P.direct(q)),
                       ("2. CoT GENERATION (Resck et al.; the model continues after the last character)", P.cot(q))]:
        ids = enc.start(text)
        print(f"\n--- {name} ---")
        # newlines shown as \n AND as real line breaks, so nothing is hidden
        print(text.replace("\n", "\\n\n"))
        print(f"[{len(ids)} tokens; first 8: {tok.convert_ids_to_tokens(ids[:8])}; "
              f"last 4: {tok.convert_ids_to_tokens(ids[-4:])}]")
    if lang != args.langs[-1]:
        input("\nPress Enter for the next language...")
