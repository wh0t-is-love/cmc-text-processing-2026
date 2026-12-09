# -*- coding: utf-8 -*-
"""Собирает demo_topics.ipynb — демонстрация Ур.3 (стихи на заданную тему).

  ./venv/bin/python -I make_notebook_topics.py
"""

import nbformat as nbf
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

def _adapter():
    """final после полного прогона, иначе последний checkpoint-N."""
    if os.path.exists("checkpoints_topics/final"):
        return "checkpoints_topics/final"
    cks = sorted(
        (d for d in os.listdir("checkpoints_topics") if d.startswith("checkpoint-")),
        key=lambda d: int(d.split("-")[1]),
    ) if os.path.isdir("checkpoints_topics") else []
    return f"checkpoints_topics/{cks[-1]}" if cks else ""

ADAPTER = _adapter()

nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

nb.cells = [
    md("""# GRPO: учим LLM писать полноценные стихотворения на заданную тему
### Уровень 3 · демонстрация модели до и после RL-обучения

Ноутбук показывает генерации базовой Qwen2.5-0.5B-Instruct и модели после
GRPO на одном и том же тестовом множестве тем, считает метрики
(тема, ритм, рифма, связность, разнообразие — см. `REWARD.md`) и позволяет
**самим пострелять в модель**: меняйте тему в последней ячейке и запускайте её.

Требования: `transformers`, `peft`, `torch`; модель до 1 ГБ — работает и на CPU."""),

    code("""import os, sys, json, torch
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"        # база до обучения
""" + f"ADAPTER     = {ADAPTER!r}" + """
sys.path.insert(0, os.getcwd())

from transformers import AutoModelForCausalLM, AutoTokenizer
from poem_text import analyze_batch
from make_data_topics import SYSTEM_PROMPT, USER_TMPL

torch.set_num_threads(os.cpu_count() or 8)

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)

model = base
if ADAPTER and os.path.exists(ADAPTER):
    from peft import PeftModel
    model = PeftModel.from_pretrained(base, ADAPTER)
    model = model.merge_and_unload()
print("модель загружена")"""),

    code("""def gen(m, topic, max_new=160, temperature=0.7):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TMPL.format(topic=topic)}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    torch.manual_seed(42)
    out = m.generate(ids, max_new_tokens=max_new, temperature=temperature,
                     do_sample=temperature > 0, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

# тестовые темы (не использовались при обучении)
test_topics = [json.loads(l)["topic"] for l in open("data/test_topics.jsonl")]
DEMO = test_topics[:6]
print("темы:", *DEMO, sep="\\n- ")"""),

    md("""## До и после обучения

Одна и та же тема, одинаковый seed. Слева — база, справа — после GRPO."""),

    code("""rows = []
for topic in DEMO:
    p_base = gen(base, topic)
    p_trained = gen(model, topic)
    cb = analyze_batch([p_base], [topic])[0]
    ct = analyze_batch([p_trained], [topic])[0]
    rows.append((topic, p_base, p_trained, cb, ct))
    print("=" * 70)
    print(f"Тема: {topic}")
    print(f"--- база (reward {cb['reward']:.2f}: ритм {cb['rhythm']:.2f}, рифма {cb['rhyme']:.2f}, тема {cb['topic']:.2f})")
    print(p_base)
    print(f"--- после GRPO (reward {ct['reward']:.2f}: ритм {ct['rhythm']:.2f}, рифма {ct['rhyme']:.2f}, тема {ct['topic']:.2f})")
    print(p_trained)"""),

    code("""import numpy as np
keys = ["reward", "topic", "rhythm", "rhyme", "coh", "div", "fmt"]
print(f"{'метрика':<10} {'база':>8} {'после':>8} {'прирост':>8}")
for k in keys:
    b = np.mean([r[3][k] for r in rows]); t = np.mean([r[4][k] for r in rows])
    print(f"{k:<10} {b:8.3f} {t:8.3f} {t - b:+8.3f}")"""),

    md("""## Постреляйте сами

Поменяйте тему (и при желании temperature) и запустите ячейку."""),

    code("""TOPIC = "первый снег"
TEMPERATURE = 0.8
print(gen(model, TOPIC, temperature=TEMPERATURE))"""),
]

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nbf.write(nb, "demo_topics.ipynb")
print("demo_topics.ipynb")
