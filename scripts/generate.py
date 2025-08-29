#!/usr/bin/env python
import argparse, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID","meta-llama/Llama-3.1-8B-Instruct"))
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    model_id = args.model_id
    sanitized = model_id.replace("/", "__").replace(":", "__")
    local_dir = f"models/{sanitized}"

    tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    gen = pipeline("text-generation", model=model, tokenizer=tok, device_map="auto")
    out = gen(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=tok.eos_token_id,
    )[0]["generated_text"]
    print(out)

if __name__ == "__main__":
    main()
