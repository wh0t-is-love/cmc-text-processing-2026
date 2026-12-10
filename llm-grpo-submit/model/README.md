---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
language: ru
tags:
- grpo
- lora
- poetry
- trl
---

# Qwen2.5-1.5B-Instruct LoRA для стихов на заданную тему

Адаптер обучен чистым GRPO (TRL, LoRA r=32) на 2200 темах. Финальная версия:
700 шагов с reward v3 + 250 шагов polish с reward v3.3 (LLM-судья и усиленный метр).

Held-out тест (102 темы, k=4): reward 0.643, тема 0.873, рифма 0.488,
осмысленность 0.548, метр 0.521, разнообразие 0.912.

Загрузка:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16"
)
model = PeftModel.from_pretrained(base, "model")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
```

Ограничение: модель улучшает форму и метрики, но всё ещё может выдавать
грамматически несогласованные строки; это задокументировано в `REPORT.md`.
