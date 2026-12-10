#!/bin/bash
# Забрать артефакты из qwarium в локальную llm-grpo (кроме venv/checkpoints-мусора).
set -e
Q="grpo-h100.perimeter.mlc"
DIR=/qwarium/home/v.a.lapikov/llm-grpo
HERE="$(cd "$(dirname "$0")" && pwd)"
rsync -az --exclude 'venv' --exclude '__pycache__' --exclude 'ckpt_smoke' \
  --exclude 'checkpoint-*' --exclude '*.pyc' "$Q:$DIR/" "$HERE/"
echo "pulled to $HERE"
