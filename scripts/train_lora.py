#!/usr/bin/env python
import os, re, argparse, yaml, torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from transformers import BitsAndBytesConfig  # modern 4-bit
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

def sanitize(mid: str) -> str:
    import re
    return re.sub(r"[/:]", "_", mid)

def load_text_dataset(path):
    # Treat each line/paragraph as one example
    return load_dataset("text", data_files={"train": path})

def build_lora_cfg(cfg):
    l = cfg["lora"]
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=int(l["r"]),
        lora_alpha=int(l["alpha"]),
        lora_dropout=float(l["dropout"]),
        target_modules=list(l["target_modules"]),
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    # Coerce numeric types from YAML (defensive)
    max_steps = int(cfg["max_steps"])
    per_device_train_batch_size = int(cfg["per_device_train_batch_size"])
    gradient_accumulation_steps = int(cfg["gradient_accumulation_steps"])
    learning_rate = float(cfg["learning_rate"])
    warmup_ratio = float(cfg.get("warmup_ratio", 0.0))
    qlora = bool(cfg.get("qlora", True))

    model_id = cfg["model_id"]
    local_dir = f"models/{sanitize(model_id)}"
    data_file = cfg["data_file"]
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if qlora:
        # Modern 4-bit path (replaces deprecated load_in_4bit flag)
        compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            device_map="auto",
            quantization_config=quant_cfg,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    peft_cfg = build_lora_cfg(cfg)
    model = get_peft_model(model, peft_cfg)

    ds = load_text_dataset(data_file)

    def tok_fn(batch):
        return tok(batch["text"], truncation=True, padding="max_length", max_length=1024)

    ds = ds.map(tok_fn, batched=True, remove_columns=["text"])
    ds.set_format(type="torch")
    collator = DataCollatorForLanguageModeling(tok, mlm=False)

    targs = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        max_steps=max_steps,
        logging_steps=10,
        save_steps=100,
        save_strategy="steps",
        bf16=torch.cuda.is_available(),
        fp16=False,  # prefer bf16 on Ampere+
        optim="adamw_torch",
        report_to="none",
    )

    trainer = Trainer(model=model, args=targs, train_dataset=ds["train"], data_collator=collator)
    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"Saved LoRA adapters to {out_dir}")

if __name__ == "__main__":
    main()
