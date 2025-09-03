#!/usr/bin/env python
import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"
os.environ["TRANSFORMERS_NO_VISION"] = "1"

import json, math, argparse, re
from dataclasses import dataclass
from typing import Dict, List
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    Trainer, TrainingArguments, set_seed
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def sanitize(mid: str) -> str:
    return re.sub(r"[/:]", "_", mid)

# ---------- Data ----------
class ChatJsonlDataset(Dataset):
    """
    Expects each line like:
      {"messages":[{"role":"system",...},{"role":"user",...},{"role":"assistant","content":"..."}], ...}
    We build inputs = chat_template(system+user with generation_prompt=True) + assistant + eos,
    and labels = -100 for prompt tokens, assistant tokens for loss.
    """
    def __init__(self, path: str, tok: AutoTokenizer, max_len: int = 2048):
        self.path = path
        self.tok = tok
        self.max_len = max_len
        self.rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                msgs = rec["messages"]
                # keep only last exchange (system optional) for SFT
                # find last assistant and the user right before it
                # but our data already stores single-turn; just trust it:
                self.rows.append(msgs)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        msgs = self.rows[idx]

        # split out assistant text
        assert msgs[-1]["role"] == "assistant"
        assistant_text = msgs[-1]["content"]

        # context is everything up to (but not including) assistant
        context_msgs = msgs[:-1]

        prompt = self.tok.apply_chat_template(
            context_msgs, add_generation_prompt=True, tokenize=False
        )
        # tokenize prompt and assistant
        prompt_ids = self.tok(prompt, add_special_tokens=False).input_ids
        assistant_ids = self.tok(assistant_text + self.tok.eos_token, add_special_tokens=False).input_ids

        input_ids = prompt_ids + assistant_ids
        # truncate from the left if too long (keep the assistant part)
        if len(input_ids) > self.max_len:
            overflow = len(input_ids) - self.max_len
            # try to drop from prompt first
            if overflow < len(prompt_ids):
                prompt_ids = prompt_ids[overflow:]
            else:
                # worst case, cut into assistant segment
                cut = overflow - len(prompt_ids)
                prompt_ids = []
                assistant_ids = assistant_ids[cut:]
            input_ids = prompt_ids + assistant_ids

        # build labels: ignore prompt tokens
        labels = [-100] * len(prompt_ids) + assistant_ids
        attn_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels":    torch.tensor(labels,    dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }

@dataclass
class PadCollator:
    tok: AutoTokenizer
    def __call__(self, batch):
        return self.tok.pad(
            batch,
            padding=True,
            return_tensors="pt"
        )

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="QLoRA SFT on chat JSONL (assistant-only loss).")
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID","Qwen/Qwen2.5-7B-Instruct-1M"))
    ap.add_argument("--data-train", default="data/sft/train.jsonl")
    ap.add_argument("--data-valid", default="data/sft/valid.jsonl")
    ap.add_argument("--out-dir", default="outputs/lora-g0")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    args = ap.parse_args()

    set_seed(args.seed)

    local_dir = f"models/{sanitize(args.model_id)}"
    tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant_cfg = None
    if args.load_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            device_map="auto",
            dtype=torch.bfloat16 if args.bf16 and torch.cuda.is_available() else None,
            quantization_config=quant_cfg,
       )
    model.config.use_cache = False

    # ✨ NEW: prepare for k-bit training when using 4-bit
    if args.load_4bit:
        # also enables gradient checkpointing via the helper if you pass the flag
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        # for full precision path, keep your previous checkpointing enable
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    # LoRA target modules (your list is fine)
    target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    lcfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=target_modules
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # LoRA target modules for Qwen/LLaMA-like arch
    target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    lcfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=target_modules
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    train_ds = ChatJsonlDataset(args.data_train, tok, max_len=args.max_len)
    valid_ds = ChatJsonlDataset(args.data_valid, tok, max_len=args.max_len)
    collate = PadCollator(tok)

    os.makedirs(args.out_dir, exist_ok=True)
    targs = TrainingArguments(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=min(2, args.batch_size),
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=args.warmup_ratio,
        logging_steps=20,
        save_strategy="epoch",
        eval_strategy="epoch",
        lr_scheduler_type="cosine",
        bf16=args.bf16,
        fp16=args.fp16 and not args.bf16,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=targs,
        data_collator=collate,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tok,
    )

    trainer.train()
    # save only adapters (small!)
    model.save_pretrained(os.path.join(args.out_dir, "adapter"))
    tok.save_pretrained(args.out_dir)
    print(f"Saved LoRA adapter to {os.path.join(args.out_dir, 'adapter')}")
    print("Done.")

if __name__ == "__main__":
    main()
