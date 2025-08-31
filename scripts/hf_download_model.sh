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
