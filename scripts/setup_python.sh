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
