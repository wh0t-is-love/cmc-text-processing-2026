# -*- coding: utf-8 -*-
"""Собирает demo-ноутбук (исполняет его с финальным адаптером на GPU-кластере).

Ячейки: загрузка модели, примеры на тестовых темах, сравнение до/после
(выключение/включение LoRA-адаптера), интерактивная ячейка «постреляй сам».
"""
import json
import os
import sys

import nbformat as nbf

ADAPTER = sys.argv[1] if len(sys.argv) > 1 else "model"
BASE = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-1.5B-Instruct"
OUT = sys.argv[3] if len(sys.argv) > 3 else "notebooks/demo.ipynb"

nb = nbf.v4.new_notebook()
C = lambda src: nbf.v4.new_code_cell(src)  # noqa: E731
M = lambda src: nbf.v4.new_markdown_cell(src)  # noqa: E731

nb.cells = [
    M(f"""# GRPO: учим LLM писать стихотворения (Уровень 3)

Базовая модель: **{BASE}** · метод: **GRPO (TRL)** + LoRA · адаптер: `{ADAPTER}`

Модель обучена с нуля RL-методом GRPO на 2200 темах; reward спроектирован
из компонент: соответствие теме (e5 + лексика), ритм (5 силлабо-тонических
размеров через ruaccent), рифма (фонетические ключи), осмысленность
(LLM-судья Qwen2.5-3B), беглость (LM-перплексия), разнообразие и формат.
Подробности — в `REPORT.md`.

**Как пострелять самому:** в последней ячейке введи свою тему (или несколько
через запятую) — модель сгенерирует варианты.
"""),
    C("""import torch, sys, os, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from prompts import build_prompt, extract_poem

BASE = %r
ADAPTER = %r

tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda()
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()
print("модель загружена")""" % (BASE, ADAPTER)),
    C("""def gen(topic, k=1, adapter=True, temperature=0.9, max_new=128):
    \"\"\"Сгенерировать стих на тему (k вариантов).\"\"\"
    prompt = build_prompt(topic)
    text = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    enc = tok([text] * k, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        if adapter:
            out = model.generate(**enc, do_sample=temperature > 0,
                                 temperature=max(temperature, 1e-3), top_p=0.95,
                                 max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
        else:
            with model.disable_adapter():
                out = model.generate(**enc, do_sample=temperature > 0,
                                     temperature=max(temperature, 1e-3), top_p=0.95,
                                     max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
    return [extract_poem(tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True))
            for o in out]"""),
    M("## Примеры генераций на темах из тестового набора\n"
      "(темы из held-out кластеров — модель их не видела при обучении)"),
    C("""test_topics = [json.loads(l)["topic"] for l in open("data/test_topics.jsonl", encoding="utf-8")]
import random; random.seed(7)
for topic in random.sample(test_topics, 8):
    p = gen(topic, k=1)[0]
    print(f"### Тема: «{topic}»\\n" + p + "\\n")"""),
    M("## До / после RL-обучения\n"
      "Одна и та же модель с выключенным (база) и включённым (после GRPO) адаптером:"),
    C("""for topic in ["маяк и одиночество", "зима и письмо", "море и память", "часы и прощание"]:
    print(f"### Тема: «{topic}»\\n**База (без GRPO):**")
    print(gen(topic, k=1, adapter=False)[0] + "\\n**После GRPO:**")
    print(gen(topic, k=1, adapter=True)[0] + "\\n")"""),
    M("## Постреляй сам\n"
      "Впиши свою тему в переменную `MY_TOPICS` (или несколько через запятую) "
      "и перезапусти ячейку:"),
    C("""# === ПОСТРЕЛЯЙ САМ: впиши свою тему (или несколько через запятую) ===
MY_TOPICS = "ночная дорога, первый снег, маяк и надежда"  # <- замени на свою!
# В интерактивном Jupyter можно и так: MY_TOPICS = input("Тема: ") or MY_TOPICS
topics = [t.strip() for t in MY_TOPICS.split(",") if t.strip()]
for topic in topics:
    print(f"### Тема: «{topic}»")
    for p in gen(topic, k=3, temperature=1.0):
        print(p + "\\n---")"""),
]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
nbf.write(nb, OUT)
print("notebook saved:", OUT)

if "--execute" in sys.argv:
    from nbclient import NotebookClient
    nb = nbf.read(OUT, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3").execute()
    nbf.write(nb, OUT)
    print("notebook executed:", OUT)
