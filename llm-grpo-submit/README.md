# llm-grpo — ДЗ №2 Уровень 3: GRPO учит LLM писать стихи на заданную тему

**Итог:** Qwen2.5-1.5B-Instruct + LoRA, чистый GRPO (TRL), reward спроектирован
с нуля и откалиброван на корпусе классики. Held-out тест (102 темы, кластерный
сплит, k=4): reward 0.540 -> 0.643 (+19%), рифма 0.036 -> 0.488, тема
0.753 -> 0.873, осмысленность по LLM-судье 0.505 -> 0.548, разнообразие 0.912.

- **REPORT.pdf** — полный отчёт в PDF (LaTeX, как ВКР: титульник, оглавление,
  все таблицы, кривые обучения, литература). **REPORT.md** — то же текстом.
- **REWARD.md** — проектирование функции вознаграждения (8 компонент,
  калибровка, юнит-тесты).
- **demo.ipynb** — исполненная демонстрация + ячейка «протестируй
  сам» (впиши тему в `MY_TOPICS` и перезапусти).
- **model/** — LoRA-адаптер финальной модели. База: `Qwen/Qwen2.5-1.5B-Instruct`
  (качается с HuggingFace автоматически).
- **EXPERIMENTS.md** — журнал всех прогонов (2×H100 GPU-кластер).
- **plots/** — кривые обучения; **logs/** — истории и eval-выборки.

## Запуск

Окружение: python 3.12, torch, transformers, trl>=1.18, peft, datasets,
pymorphy3, ruaccent, scikit-learn, nbformat. На GPU-кластер (H100):

```bash
./sync.sh                      # залить код на GPU-кластер
# данные (один раз):
PYTHONPATH=code ./venv/bin/python code/prep_corpus.py corpus/russianPoetryWithTheme.csv data
PYTHONPATH=code ./venv/bin/python code/make_topics.py data
PYTHONPATH=code ./venv/bin/python code/calibrate_reward.py
# этап 1 — форма (700 шагов):
PYTHONPATH=code ./venv/bin/python code/train_grpo.py \
  --model Qwen/Qwen2.5-1.5B-Instruct --out ckpt_v3 --run-name l3_15b_v3 --max-steps 700
# этап 2 — LLM-судья и метр (шаги 701–950):
mkdir -p ckpt_v33 && cp -a ckpt_v3/checkpoint-700 ckpt_v33/ && \
PYTHONPATH=code ./venv/bin/python code/train_grpo.py \
  --model Qwen/Qwen2.5-1.5B-Instruct --out ckpt_v33 --run-name l3_15b_v33_polish \
  --resume --max-steps 950 --lr 2e-5 --rw-topic 0.18 --rw-meter 0.28 \
  --rw-rhyme 0.18 --rw-sense 0.12 --rw-coh 0.04 --rw-flu 0.03 \
  --rw-div 0.08 --rw-fmt 0.09
# оценка до/после (102 темы, k=4):
PYTHONPATH=code ./venv/bin/python code/eval_poems.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --n 102 --k 4 --tag base
PYTHONPATH=code ./venv/bin/python code/eval_poems.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter ckpt_v33/final --n 102 --k 4 --tag trained
PYTHONPATH=code ./venv/bin/python code/plot_metrics.py l3_15b_v33_polish
```

Локально ноутбук: `pip install -r requirements.txt` (torch, transformers,
peft, trl, nbformat), затем открыть `demo.ipynb` из корня `llm-grpo-submit/`.
Пути к весам настраиваются сами: база скачивается с HuggingFace, LoRA-адаптер -
из `model/` рядом с ноутбуком. Устройство выбирается автоматически: cuda, mps
(Apple Silicon) или cpu.

## Структура

```
code/            # весь код (данные, reward, обучение, оценка, графики)
data/            # темы (train/test), корпус, калибровка
model/           # LoRA-адаптер финальной модели
logs/            # истории обучения + eval jsonl + summaries
plots/           # кривые обучения всех прогонов
demo.ipynb       # исполненный demo-ноутбук
EXPERIMENTS.md   # журнал экспериментов
REPORT.md        # полный отчёт
REWARD.md        # проектирование reward
```
