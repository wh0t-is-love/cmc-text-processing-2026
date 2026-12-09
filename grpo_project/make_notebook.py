# -*- coding: utf-8 -*-
"""Собирает demo.ipynb — ноутбук с демонстрацией генераций и «стрельбой» по модели.

  ./venv/bin/python -I make_notebook.py
"""

import nbformat as nbf
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def _adapter():
    """final после полного прогона, иначе последний checkpoint-N."""
    if os.path.exists("checkpoints/final"):
        return "checkpoints/final"
    cks = sorted(
        (d for d in os.listdir("checkpoints") if d.startswith("checkpoint-")),
        key=lambda d: int(d.split("-")[1]),
    ) if os.path.isdir("checkpoints") else []
    return f"checkpoints/{cks[-1]}" if cks else ""

ADAPTER = _adapter()

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

nb.cells = [
    md("""# GRPO: учим LLM писать стихотворения из чисел
### Демонстрация модели до и после RL-обучения

Ноутбук показывает генерации базовой Qwen2.5-0.5B-Instruct и модели после
GRPO на одном и том же тестовом множестве, считает метрики
(покрытие чисел, ритм, рифма — см. `REWARD.md`) и позволяет
**самим пострелять в модель**: меняйте числа в последней ячейке и запускайте её.

Требования: `transformers`, `peft`, `torch`; модель до 1 ГБ — работает и на CPU."""),

    code("""import os, sys, json, torch
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"      # база до обучения
""" + f"ADAPTER     = {ADAPTER!r}" + """
sys.path.insert(0, os.path.dirname(os.path.abspath(".")))

from transformers import AutoModelForCausalLM, AutoTokenizer
from num_poetry import analyze
from make_data import SYSTEM_PROMPT, USER_TMPL

torch.set_num_threads(os.cpu_count() or 8)

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)

model = base
if ADAPTER and os.path.exists(ADAPTER):
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, ADAPTER)
print("Модель загружена" + (" (+ LoRA)" if model is not base else " (только база)"))"""),

    code('''@torch.no_grad()
def write_poem(numbers, model=model, temperature=0.7, max_new=96):
    """Стихотворение по набору чисел. numbers: список int или строка '17, 30, 48'."""
    if isinstance(numbers, str):
        numbers = [int(x) for x in numbers.replace(",", " ").split()]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TMPL.format(nums=", ".join(map(str, numbers)))},
    ]
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    out = model.generate(enc, max_new_tokens=max_new, do_sample=temperature > 0,
                         temperature=max(temperature, 1e-5), top_p=0.9,
                         pad_token_id=tok.pad_token_id)
    poem = tok.decode(out[0][enc.shape[1]:], skip_special_tokens=True)
    s = analyze(poem, numbers)   # метрики: покрытие, ритм, рифма, reward
    return poem.strip(), s


def show(numbers, temperature=0.7):
    poem, s = write_poem(numbers, temperature=temperature)
    print(f"числа: {numbers} | reward={s['reward']:.3f} "
          f"(покрытие={s['cov']:.2f}, ритм={s['rhythm']:.2f}, рифма={s['rhyme']:.2f})")
    print(poem)
    print("-" * 50)


# золотой пример из условия — ориентир качества
print("Эталон из условия задания (reward по нашей функции):")
print("-" * 50)
print("17 30 48\\n140 10 01\\n126 138\\n140 3 501")
from num_poetry import CLASSIC, CLASSIC_NUMBERS, analyze as _a
print("reward =", _a(CLASSIC, CLASSIC_NUMBERS)["reward"])'''),

    md("""## Генерации модели на тестовых промптах
Сравните сами: ниже базовая модель и модель после GRPO на одинаковых наборах чисел."""),

    code("""test = [json.loads(l) for l in open("data/test_prompts.jsonl")][:5]

for r in test:
    numbers = r["numbers"]
    poem_b, s_b = write_poem(numbers, model=base)
    print(f"\\n### числа: {numbers}")
    print(f"БАЗА   reward={s_b['reward']:.3f}:"); print(poem_b.strip()[:200])
    if model is not base:
        poem_t, s_t = write_poem(numbers, model=model)
        print(f"GRPO   reward={s_t['reward']:.3f}:"); print(poem_t.strip()[:200])
    print("=" * 60)"""),

    md("""## Постреляйте в модель сами
Меняйте числа (любые от 0 до 999, 4–7 штук — как в обучении) и запускайте ячейку:"""),

    code("""show([17, 30, 48, 501])        # свой набор чисел
# show("42, 100, 7, 555")       # можно и строкой
# show([2, 3, 5, 7, 11], temperature=1.0)  # и погорячее"""),

    code("""# финальная сводка метрик до/после на тестовом множестве (если есть вычисленные логи)
import os
for tag in ("baseline", "final"):
    p = f"logs/eval_{tag}.jsonl"
    if os.path.exists(p):
        rows = [json.loads(l) for l in open(p)]
        if not rows: continue
        ms = {}
        for r in rows:
            for k, v in r["comps"].items():
                if isinstance(v, (int, float)):
                    ms.setdefault(k, []).append(v)
        print(f"{tag:9s}", " ".join(f"{k}={sum(v)/len(v):.3f}" for k, v in ms.items()))"""),
]

nb.metadata = {
    "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, "demo.ipynb")
print("demo.ipynb создан")
