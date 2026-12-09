#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! python3 -c 'import sys; assert sys.version_info[:2] == (3, 12)' ; then
  echo 'This project uses Ubuntu 24.04 Python 3.12. Do not replace system Python.' >&2
  exit 1
fi
if ! nvidia-smi; then
  echo 'Fix the Ubuntu NVIDIA driver before installing/running the GPU environment.' >&2
  exit 1
fi
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pip check
mkdir -p reports
.venv/bin/python -m pip freeze > reports/environment-lock.txt
printf '%s\n' 'Installed. Next: source .venv/bin/activate && rob535 doctor'
