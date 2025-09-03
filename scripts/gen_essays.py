#!/usr/bin/env python
import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

import re, csv, json, argparse, hashlib, sys
from datetime import datetime, timezone
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None

def sanitize(mid: str) -> str:
    return re.sub(r"[/:]", "_", mid)

def now_utc_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()

def list_questions(qdir: str):
    files = [f for f in os.listdir(qdir) if f.lower().endswith(".txt")]
    files.sort(key=lambda x: (not re.match(r"q\d{4}\.txt$", x), x))
    return [os.path.join(qdir, f) for f in files]

def load_names(path: str, n: int):
    names = [ln.strip() for ln in read_text(path).splitlines() if ln.strip()]
    if len(names) < n:
        raise SystemExit(f"Need at least {n} names in {path}, found {len(names)}.")
    return names[:n]

DEFAULT_SYSTEM = (
    "You are a critical theory scholar. Write a graduate-level paper with rigorous argumentation, "
    "author–year citations (no URLs), and clear sections (Introduction, Theory, Method, Analysis, Discussion)."
)

DEFAULT_BLURB = (
    "Write a graduate-level paper relating to the question above. Use author–year citations and structured sections."
)

def generate_text(model, tok, rendered_prompt, max_new_tokens, min_new_tokens, temperature, top_p):
    inputs = tok(rendered_prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    gen_ids = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(gen_ids[0], skip_special_tokens=False)

def main():
    ap = argparse.ArgumentParser(description="Generate graduate-level essays from per-question prompts.")
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct-1M"))
    ap.add_argument("--questions-dir", default="data/questions")
    ap.add_argument("--author-names-file", default="data/authors/names.txt")
    ap.add_argument("--generation", type=int, default=0, help="Generation number gN (e.g., 0 for first round)")
    ap.add_argument("--replicates", type=int, default=5, help="Essays per question")
    ap.add_argument("--out-jsonl", default=None, help="Defaults to data/essays-g{generation}.chat.jsonl")
    ap.add_argument("--out-csv", default=None, help="Defaults to data/essays-g{generation}.csv")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--min-new-tokens", type=int, default=800)
    ap.add_argument("--base-seed", type=int, default=1337, help="Seed base; per (question,replicate) offset added")
    ap.add_argument("--load-4bit", action="store_true", help="Load model in 4-bit to save VRAM")
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--blurb", default=DEFAULT_BLURB)
    ap.add_argument("--no-system", action="store_true", help="Omit system message; use only a user message")
    args = ap.parse_args()

    qfiles = list_questions(args.questions_dir)
    if not qfiles:
        raise SystemExit(f"No .txt questions found in {args.questions_dir}. Run gen_questions.py first.")

    names = load_names(args.author_names_file, len(qfiles))

    out_jsonl = args.out_jsonl or f"data/essays-g{args.generation}.chat.jsonl"
    out_csv = args.out_csv or f"data/essays-g{args.generation}.csv"
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    model_id = args.model_id
    local_dir = f"models/{sanitize(model_id)}"
    tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.load_4bit:
        if BitsAndBytesConfig is None:
            sys.exit("BitsAndBytesConfig not available. Update transformers and install bitsandbytes.")
        compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)
        model = AutoModelForCausalLM.from_pretrained(local_dir, device_map="auto", quantization_config=qcfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    jfp = open(out_jsonl, "w", encoding="utf-8")
    cfp = open(out_csv, "w", newline="", encoding="utf-8")
    cw = csv.writer(cfp)
    cw.writerow([
        "id", "question_id", "generation", "replicate", "author_name",
        "model", "seed", "temperature", "top_p", "max_new_tokens", "ts", "sha256",
        "system", "user", "assistant"
    ])

    try:
        for qi, qpath in enumerate(qfiles, start=1):
            qid = os.path.splitext(os.path.basename(qpath))[0]
            question_text = read_text(qpath)
            author_name = names[qi - 1]
            author_slug = re.sub(r"[^a-z0-9]+", "-", author_name.lower()).strip("-")

            for rep in range(1, args.replicates + 1):
                seed = args.base_seed + (qi - 1) * 100 + (rep - 1)
                torch.manual_seed(seed)

                user_msg = (
                    f"QUESTION:\n{question_text}\n\n"
                    f"TASK:\n{args.blurb}\n\n"
                    f"AUTHOR:\n{author_name} (e{rep}g{args.generation})"
                )

                messages = []
                if not args.no_system:
                    messages.append({"role": "system", "content": args.system})
                messages.append({"role": "user", "content": user_msg})

                rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

                out = generate_text(
                    model, tok, rendered,
                    max_new_tokens=args.max_new_tokens,
                    min_new_tokens=args.min_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )

                if out.startswith(rendered):
                    essay = out[len(rendered):].strip()
                else:
                    essay = out.strip()

                esid = f"{qid}-g{args.generation}-e{rep}-{author_slug}"
                ts = now_utc_iso()
                rec = {
                    "id": esid,
                    "question_id": qid,
                    "generation": args.generation,
                    "replicate": rep,
                    "author_name": author_name,
                    "messages": messages + [{"role": "assistant", "content": essay}],
                    "model": model_id,
                    "seed": seed,
                    "params": {
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "max_new_tokens": args.max_new_tokens,
                        "min_new_tokens": args.min_new_tokens,
                    },
                    "ts": ts,
                    "sha256": sha256_text(essay),
                }

                jfp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cw.writerow([
                    esid, qid, args.generation, rep, author_name,
                    model_id, seed, args.temperature, args.top_p, args.max_new_tokens, ts, rec["sha256"],
                    (args.system if not args.no_system else ""), user_msg, essay
                ])

                print(f"[{qi:03d}/{len(qfiles)}] {qid} rep {rep} ✓  ({len(essay.split()):4d} words)  -> {esid}")

    finally:
        jfp.close()
        cfp.close()

    print(f"\nWrote: {out_jsonl}")
    print(f"Wrote: {out_csv}")

if __name__ == "__main__":
    main()
