#!/bin/bash
# finalize.sh <l1|l3> — финализация и упаковка сдачи ДЗ GRPO.
#   l1: eval + графики + ноутбук demo.ipynb    -> submit_l1/
#   l3: eval + графики + ноутбук demo_topics.ipynb -> submit_l3/
# Запуск из каталога проекта на vm-shared:
#   ./finalize.sh l3
set -euo pipefail
LVL="${1:?укажите уровень: l1 или l3}"
cd "$(dirname "$0")"
PY=./venv/bin/python

last_ckpt() {  # $1 = каталог с чекпоинтами
    if [ -d "$1/final" ]; then echo "$1/final"; return; fi
    ls -dv "$1"/checkpoint-* 2>/dev/null | tail -1
}

if [ "$LVL" = "l1" ]; then
    ADAPTER=$(last_ckpt checkpoints)
    echo "== Ур.1: adapter=$ADAPTER"
    [ -n "${ADAPTER:-}" ] || { echo "нет чекпоинтов Ур.1"; exit 1; }
    $PY -I eval_poems.py --adapter "$ADAPTER" --tag trained --out logs/eval_trained_l1.jsonl
    $PY -I plot_metrics.py
    $PY -I make_notebook.py
    NB=demo.ipynb; SUB=submit_l1; PLOTS=plots
    CODE="num_poetry.py make_data.py train_grpo.py eval_poems.py plot_metrics.py make_notebook.py"
    DATA="data/train_prompts.jsonl data/test_prompts.jsonl"
    LOGS="logs/history.jsonl logs/reward_log.jsonl logs/run.log logs/run_resumed.log logs/eval_baseline.jsonl logs/eval_trained_l1.jsonl"
elif [ "$LVL" = "l3" ]; then
    ADAPTER=$(last_ckpt checkpoints_topics)
    echo "== Ур.3: adapter=$ADAPTER"
    [ -n "${ADAPTER:-}" ] || { echo "нет чекпоинтов Ур.3"; exit 1; }
    $PY -I eval_poem_topics.py --adapter "$ADAPTER" --n 100 --tag trained --out logs/eval_trained_l3.jsonl
    $PY -I plot_topics.py
    $PY -I make_notebook_topics.py
    NB=demo_topics.ipynb; SUB=submit_l3; PLOTS=plots_topics
    CODE="poem_text.py test_poem_text.py make_data_topics.py train_grpo_topics.py eval_poem_topics.py plot_topics.py make_notebook_topics.py"
    DATA="data/train_topics.jsonl data/test_topics.jsonl"
    LOGS="logs/history_topics.jsonl logs/reward_log_topics.jsonl logs/run_topics.log logs/run_topics_resumed.log logs/eval_baseline_topics.jsonl logs/eval_trained_l3.jsonl"
else
    echo "неизвестный уровень: $LVL"; exit 1
fi

# --- исполнить ноутбук (генерации сохранятся внутри) ---
if ./venv/bin/python -c "import nbclient" 2>/dev/null; then
    $PY -I - "$NB" <<'EOF'
import sys, nbformat
from nbclient import NotebookClient
nb = nbformat.read(sys.argv[1], as_version=4)
NotebookClient(nb, timeout=3600, kernel_name="python3").execute()
nbformat.write(nb, sys.argv[1])
print("notebook исполнен:", sys.argv[1])
EOF
else
    echo "ПРЕДУПРЕЖДЕНИЕ: nbclient не установлен — ноутбук не исполнен (pip install nbclient)"
fi

# --- пакет сдачи ---
echo "== упаковка $SUB"
rm -rf "$SUB"; mkdir -p "$SUB/code" "$SUB/data" "$SUB/logs" "$SUB/plots" "$SUB/model"
cp $CODE "$SUB/code/"
cp $DATA "$SUB/data/" 2>/dev/null || true
cp $LOGS "$SUB/logs/" 2>/dev/null || true
cp "$PLOTS"/*.png "$SUB/plots/" 2>/dev/null || true
cp "$NB" "$SUB/"
cp REWARD.md "$SUB/" 2>/dev/null || true
# модель: LoRA-адаптер (десятки МБ) + конфиг
cp "$ADAPTER"/*.safetensors "$ADAPTER"/*.json "$SUB/model/" 2>/dev/null || true

if command -v zip >/dev/null 2>&1; then
    zip -qr "${SUB}.zip" "$SUB"
else
    # zip не установлен — стандартный zip через python zipfile (deflate, те же имена путей)
    $PY -I - "${SUB}.zip" "$SUB" <<'EOF'
import os, sys, zipfile
out, root = sys.argv[1], sys.argv[2]
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            zf.write(p, os.path.relpath(p, "."))
            n += 1
with zipfile.ZipFile(out) as chk:  # проверка строго после закрытия на запись
    assert chk.testzip() is None, "битый архив"
    assert len(chk.namelist()) == n, "не все файлы в архиве"
print(f"запаковано через zipfile: {out} ({n} файлов)")
EOF
fi
echo "ГОТОВО: ${SUB}.zip ($(du -sh ${SUB}.zip | cut -f1))"
