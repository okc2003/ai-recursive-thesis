#!/usr/bin/env python
import argparse, os, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
try:
    # For 4-bit loading
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None

def sanitize(mid: str) -> str:
    return re.sub(r"[/:]", "_", mid)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID","Qwen/Qwen2.5-7B-Instruct-1M"))
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=None, help="Set torch.manual_seed for reproducibility")
    ap.add_argument("--load-4bit", action="store_true", help="Load model in 4-bit (reduces VRAM)")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model_id = args.model_id
    local_dir = f"models/{sanitize(model_id)}"

    tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.load_4bit:
        if BitsAndBytesConfig is None:
            raise SystemExit("BitsAndBytesConfig not available. Update transformers and ensure bitsandbytes is installed.")
        compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)
        model = AutoModelForCausalLM.from_pretrained(local_dir, device_map="auto", quantization_config=qcfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    # If a chat template exists (instruct models), use it for better behavior
    prompt_text = args.prompt
    if getattr(tok, "chat_template", None):
        messages = [
            {"role": "system", "content": "You are a critical theory scholar who writes graduate-level work with rigorous argumentation."},
            {"role": "user", "content": args.prompt},
        ]
        prompt_text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    gen = pipeline("text-generation", model=model, tokenizer=tok, device_map="auto")
    out = gen(
        prompt_text,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=tok.eos_token_id,
    )[0]["generated_text"]
    print(out)

if __name__ == "__main__":
    main()

