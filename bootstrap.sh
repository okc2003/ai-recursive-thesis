#!/usr/bin/env bash
set -euo pipefail

# Always operate from the script’s directory (repo root)
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PROJECT_NAME="${PROJECT_NAME:-ai-recursive-thesis}"

# If we're already in the project root, don't create a nested folder
if [[ "$(basename "$PWD")" != "$PROJECT_NAME" ]]; then
  echo "==> Creating project: $PROJECT_NAME"
  mkdir -p "$PROJECT_NAME"
  cd "$PROJECT_NAME"
else
  echo "==> Using existing project directory: $PWD"
fi

echo "==> README"
cat > README.md <<'EOF'
# AI Recursive Thesis

This project will be used for experimenting with LLMs:
- question generation
- essay production
- fine-tuning

EOF

echo "==> .gitignore"
cat > .gitignore <<'EOF'
# Python / venv
.venv/
__pycache__/
.ipynb_checkpoints/

# Build & caches
dist/
build/
*.egg-info/
*.pytest_cache/

# Data & models (not committed)
data/
models/

# Logs & backups
logs/
backups/

# OS cruft
.DS_Store
Thumbs.db
EOF

echo "==> Project directories"
mkdir -p \
  src \
  scripts \
  configs/train \
  tests \
  notebooks \
  data/raw \
  data/processed \
  models \
  logs \
  backups \
  scripts/hooks

# ensure empty dirs are tracked by git later
for d in src scripts configs tests notebooks data/raw data/processed models logs backups scripts/hooks; do
  touch "$d/.gitkeep"
done

echo "==> Initializing git repository"

# initialize only if not already a repo
if [ ! -d ".git" ]; then
  git init -q
  git config init.defaultBranch main
  git add .
  git commit -m "Initial project bootstrap"
else
  echo "Git repo already initialized, skipping."
fi

echo "==> .gitattributes"
cat > .gitattributes <<'EOF'
# Normalize text files and use LF line endings (good for Linux/macOS; fine on Windows with modern tools)
* text=auto eol=lf

# Common text formats
*.sh    text eol=lf
*.py    text eol=lf
*.md    text eol=lf
*.txt   text eol=lf
*.yaml  text eol=lf
*.yml   text eol=lf
*.json  text eol=lf
*.ipynb text eol=lf
*.csv   text eol=lf
*.tsv   text eol=lf

# Treat these as binary (no end-of-line conversions)
*.png   binary
*.jpg   binary
*.jpeg  binary
*.gif   binary
*.bin   binary
*.pt    binary
*.pth   binary
*.tar.gz binary
*.zip   binary
*.xz    binary
*.bz2   binary
EOF

echo "==> Python environment scaffolding"

# 1) Editable dependency list (keep this small; we'll lock exact versions)
cat > requirements.in <<'EOF'
# Core stack (we'll lock exact versions with pip-tools)
transformers
accelerate
datasets
peft
bitsandbytes
sentencepiece
huggingface_hub
trl
evaluate
scikit-learn
numpy
pandas
tqdm
pyyaml
pytest

# IMPORTANT:
# We intentionally do NOT pin/install torch here because it depends on your CUDA.
# We’ll add a separate step to install the correct PyTorch wheel for your GPU later.
EOF

# 2) One-shot setup script: creates venv, locks deps, installs them, and records a frozen snapshot
cat > scripts/setup_python.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

echo "==> Creating virtual environment (.venv)"
python3 -m venv .venv
source .venv/bin/activate

echo "==> Upgrading pip + wheel"
python -m pip install --upgrade pip wheel

echo "==> Installing pip-tools"
pip install pip-tools

echo "==> Compiling locked requirements (requirements.lock) from requirements.in"
pip-compile -q -o requirements.lock requirements.in

echo "==> Installing pinned dependencies"
pip install -q -r requirements.lock

echo "==> Freezing exact environment snapshot"
pip freeze > requirements.freeze.txt

echo
echo "Python env ready."
echo "Activate it with:  source .venv/bin/activate"
echo "To (re)install deps: pip install -r requirements.lock"
EOF
chmod +x scripts/setup_python.sh

echo "==> Torch resolver script (CUDA-aware installer)"

cat > scripts/resolve_torch.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

# Activate venv
source .venv/bin/activate

echo "==> Checking for NVIDIA GPU..."
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected."
  echo "Installing torch with CUDA 12.1 support..."
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
else
  echo "No NVIDIA GPU found. Installing CPU-only torch."
  pip install torch torchvision torchaudio
fi
EOF
chmod +x scripts/resolve_torch.sh

echo "==> Model downloader (HF) + minimal generator"

# HF model downloader with checksums
cat > scripts/hf_download_model.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate

MODEL_ID="${MODEL_ID:-meta-llama/Llama-3.1-8B-Instruct}"
REVISION="${REVISION:-main}"
HF_TOKEN="${HF_TOKEN:-}"

# ensure CLI exists
if ! command -v huggingface-cli >/dev/null 2>&1; then
  pip install -q huggingface_hub
fi

SANITIZED_ID="$(echo "$MODEL_ID" | tr '/:' '__')"
DEST_DIR="models/${SANITIZED_ID}"
mkdir -p "$DEST_DIR"

AUTH=()
[[ -n "$HF_TOKEN" ]] && AUTH=(--token "$HF_TOKEN")

echo "==> Downloading $MODEL_ID@$REVISION to $DEST_DIR"
huggingface-cli download "$MODEL_ID" \
  --revision "$REVISION" \
  --local-dir "$DEST_DIR" \
  --local-dir-use-symlinks False \
  "${AUTH[@]}"

echo "==> Writing checksums"
(find "$DEST_DIR" -type f -print0 | sort -z | xargs -0 sha256sum) > "$DEST_DIR/checksums.sha256"
echo "OK: $(wc -l < "$DEST_DIR/checksums.sha256") files checksummed"
EOF
chmod +x scripts/hf_download_model.sh

# Minimal local-generation script (Transformers)
cat > scripts/generate.py <<'EOF'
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
EOF
chmod +x scripts/generate.py

echo "==> LoRA trainer + config"

# Minimal LoRA config (YAML)
cat > configs/train/lora.yaml <<'EOF'
# Base model id you downloaded (TinyLlama is fast to test)
model_id: TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Path to your training text file (one example per line or paragraphs)
data_file: data/finetune_corpus.txt

# Output directory for LoRA adapters
output_dir: outputs/lora-run-001

# Training params
max_steps: 100
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 2e-4
warmup_ratio: 0.03

# LoRA hyperparams
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  # Good defaults for Llama-family models; fine for TinyLlama, too
  target_modules: ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]

# Use 4-bit QLoRA to save VRAM? (true/false)
qlora: true
EOF

# Tiny starter corpus so the script runs (replace with your own later)
mkdir -p data
cat > data/finetune_corpus.txt <<'EOF'
### Instruction:
Write three research questions about the politics of welfare policy discourse in the United States.

### Output:
1) How do media frames around “deservingness” shape public support for welfare benefits across partisan identities?
2) What rhetorical strategies do legislators use to justify expansions or cuts to social assistance since 1996?
3) How has social media altered agenda-setting for welfare debates during recessionary shocks?

### Instruction:
Draft a short abstract (3–4 sentences) for a paper on AI-generated essays and bias in welfare policy narratives.

### Output:
We examine whether large language models reproduce historical biases in welfare policy narratives. Using prompts that vary target populations and policy frames, we quantify sentiment and stereotype diffusion. We then evaluate fine-tuning techniques to mitigate artifacts while preserving task performance. Results inform ethical deployment of AI in policy communication.
EOF

# LoRA trainer (supports full LoRA or QLoRA)
cat > scripts/train_lora.py <<'EOF'
#!/usr/bin/env python
import os, re, argparse, yaml, torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, TrainingArguments,
                          Trainer, DataCollatorForLanguageModeling)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

def sanitize(mid: str) -> str:
    return re.sub(r"[/:]", "_", mid)

def load_text_dataset(path):
    # Treat each line (or paragraph) as one training example
    return load_dataset("text", data_files={"train": path})

def build_lora_cfg(cfg):
    l = cfg["lora"]
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=l["r"],
        lora_alpha=l["alpha"],
        lora_dropout=l["dropout"],
        target_modules=l["target_modules"],
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    model_id = cfg["model_id"]
    local_dir = f"models/{sanitize(model_id)}"
    data_file = cfg["data_file"]
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    qlora = bool(cfg.get("qlora", True))

    tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if qlora:
        # 4-bit load to reduce VRAM (works well for 8B on a 24GB card)
        model = AutoModelForCausalLM.from_pretrained(
            local_dir,
            load_in_4bit=True,
            device_map="auto",
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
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
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg.get("warmup_ratio", 0.0),
        max_steps=cfg["max_steps"],
        logging_steps=10,
        save_steps=100,
        save_strategy="steps",
        bf16=torch.cuda.is_available(),
        fp16=False,  # prefer bf16 on modern GPUs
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
EOF
chmod +x scripts/train_lora.py

#!/usr/bin/env python
import argparse, os, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig

def sanitize(mid: str) -> str:
    return re.sub(r"[/:]", "_", mid)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model-id", default=os.environ.get("MODEL_ID","meta-llama/Llama-3.1-8B-Instruct"))
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--load-4bit", action="store_true", help="Load model in 4-bit (QLoRA-style) to reduce VRAM")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model_id = args.model_id
    local_dir = f"models/{sanitize(model_id)}"

    tok = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.load_4bit:
        compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)
        model = AutoModelForCausalLM.from_pretrained(local_dir, device_map="auto", quantization_config=qcfg)
    else:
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

echo "Done."


