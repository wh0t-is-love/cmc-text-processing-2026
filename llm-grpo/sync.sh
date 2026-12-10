#!/bin/bash
# Синхронизация кода в qwarium. Данные/логи/чекпоинты живут на qwarium и
# обратно не затираются (только code/ и README).
# Использование: ./sync.sh [команда для запуска на qwarium]
set -e
Q="grpo-h100.perimeter.mlc"
DIR=/qwarium/home/v.a.lapikov/llm-grpo
rsync -az --delete --exclude '.DS_Store' --exclude '__pycache__' --exclude '*.pyc' \
  "$(dirname "$0")/code/" "$Q:$DIR/code/"
rsync -az "$(dirname "$0")/sync.sh" "$Q:$DIR/"
if [ -n "$1" ]; then
  ssh -l v.a.lapikov "$Q" "cd $DIR && mkdir -p logs experiments && export HF_HOME=/qwarium/home/v.a.lapikov/hf_cache && bash -c '$*'"
fi
