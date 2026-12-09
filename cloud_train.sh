#!/usr/bin/env bash
# One-command training on a cloud Linux GPU box (AWS Deep Learning AMI, Ubuntu).
# Usage:  bash cloud_train.sh [extra train.py args]     e.g. bash cloud_train.sh --steps 100000
# Safe to re-run: training resumes from checkpoints/main_last.pt.
set -euo pipefail
cd "$(dirname "$0")"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
unset UV_PROJECT_ENVIRONMENT            # use .venv on Linux
uv sync

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
accum=1; [ "$mem" -lt 40000 ] && accum=2  # 48 GB cards fit batch 128 at once; 24 GB cards split it in two

uv run pytest -q tests

mkdir -p logs
# When training ends (or crashes), power the machine off so it stops spending credits.
# Disk and checkpoints survive a stop; start the instance again to download them.
cmd="uv run train.py --compile --accum $accum --steps 100000 $*; sudo shutdown -h +15"
PYTHONUNBUFFERED=1 nohup bash -c "$cmd" >> logs/train_main.txt 2>&1 &
echo "training started (pid $!), accum=$accum. Watch it with:  tail -f logs/train_main.txt"
echo "the machine powers itself off 15 min after training ends (cancel with: sudo shutdown -c)"
