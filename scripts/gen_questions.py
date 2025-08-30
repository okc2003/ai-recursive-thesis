#!/usr/bin/env python
import os, re, csv, json, time, argparse, hashlib, sys
from datetime import datetime, timezone
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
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

def ensure_parent(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def strip_prompt_prefix(generated: str, rendered_prompt: str) -> str:
    # Some chat templates echo the prompt; trim if present
    if generated.startswith(rendered_prompt):
        return generated[len(rendered_prompt):]
    return generated

DEFAULT_USER_PROMPT = (
    "Generate a graduate-level research question on any topic in the critical theory world. "
    "The proposal should include the question and context around it: why it matters and directions to take the question. "
    "Your final product should read like a short research proposal."
)

def main():
    ap = argparse.ArgumentParser(description="Generate proposal-style research questions (one file per question).")
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID","Qwen/Qwen2.5-7B-Instruct-1M"))
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--out-jsonl", default="data/questions.chat.jsonl")
    ap.add_argument("--out-csv",   default="data/questions.csv")
    ap.add_argument("--out-dir",   default="data/questions")  # per-question .txt files
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens", type=int, default=280)
    ap.add_argument("--min-new-tokens", type=int, default=180)
    ap.add_argument("--base-seed", type=int, default=42, help="Seed for q0001; q000n uses base_seed + (n-1)")
    ap.add_argument("--load-4bit", action="store_true", help="Load model in 4-bit (reduces VRAM)")
    ap.add_argument("--user-prompt", default=DEFAULT_USER_PROMPT, help="Override the user instruction text")
    ap.add_argument("--user-prompt-file", default=None, help="Path to a file whose contents are the user prompt")
    args = ap.parse_args()

    # user prompt source
    if args.user_prompt_file:
        with open(args.user_prompt_file, "r", encoding="utf-8") as f:
            user_instruction = f.read().strip()
    else:
        user_instruction = args.user_prompt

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
    pipe = pipeline("text-generation", model=model, tokenizer=tok, device_map="auto")

    # outputs
    ensure_parent(args.out_jsonl); ensure_parent(args.out_csv); os.makedirs(args.out_dir, exist_ok=True)
    jsonl_fp = open(args.out_jsonl, "w", encoding="utf-8")
    csv_fp = open(args.out_csv, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_fp)
    csv_writer.writerow([
        "id","model","seed","temperature","top_p","max_new_tokens","ts","sha256",
        "user","assistant"
    ])

    try:
        for i in range(1, args.count + 1):
            qid = f"q{i:04d}"
            seed = args.base_seed + (i - 1)
            torch.manual_seed(seed)

            # single-message (user-only) chat
            messages = [{"role": "user", "content": user_instruction}]
            rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

            out = pipe(
                rendered,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                eos_token_id=tok.eos_token_id,
            )[0]["generated_text"]

            assistant_text = strip_prompt_prefix(out, rendered).strip()
            # If the model numbers items, drop leading "1." etc.
            assistant_text = re.sub(r"^\s*\d+\s*[\.\)]\s*", "", assistant_text).strip()

            # Write the per-question .txt (to feed into essay generation later)
            qpath = os.path.join(args.out_dir, f"{qid}.txt")
            with open(qpath, "w", encoding="utf-8") as qf:
                qf.write(assistant_text + "\n")

            ts = now_utc_iso()
            rec = {
                "id": qid,
                "messages": [
                    {"role":"user","content":user_instruction},
                    {"role":"assistant","content":assistant_text},
                ],
                "model": model_id,
                "seed": seed,
                "params": {
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_new_tokens": args.max_new_tokens,
                    "min_new_tokens": args.min_new_tokens,
                },
                "ts": ts,
                "sha256": sha256_text(assistant_text),
            }
            jsonl_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            csv_writer.writerow([
                qid, model_id, seed, args.temperature, args.top_p, args.max_new_tokens, ts,
                rec["sha256"], user_instruction, assistant_text
            ])

            print(f"[{i:03d}/{args.count}] {qid} ✓  ({len(assistant_text.split()):4d} words) -> {qpath}")

    finally:
        jsonl_fp.close()
        csv_fp.close()

    print(f"\nWrote: {args.out_jsonl}")
    print(f"Wrote: {args.out_csv}")
    print(f"Per-question files in: {args.out_dir}")

if __name__ == "__main__":
    main()
