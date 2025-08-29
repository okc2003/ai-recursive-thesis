#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME="${PROJECT_NAME:-ai-recursive-thesis}"

echo "==> Creating project: $PROJECT_NAME"
mkdir -p "$PROJECT_NAME"
cd "$PROJECT_NAME"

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


echo "Done."


