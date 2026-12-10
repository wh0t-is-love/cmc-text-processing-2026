# -*- coding: utf-8 -*-
"""Единый шаблон промптов для Уровня 3 (стихи на заданную тему).

Один и тот же шаблон используется в обучении, eval и ноутбуке —
чтобы base/trained сравнивались в одинаковых условиях.
"""

SYSTEM = (
    "Ты — русский поэт. Напиши короткое стихотворение на заданную тему.\n"
    "Требования:\n"
    "- 4–8 строк, только текст стихотворения: без заголовка, нумерации и пояснений;\n"
    "- стихотворение должно раскрывать тему и быть связным по смыслу;\n"
    "- выдерживай единый стихотворный размер (ямб, хорей, дактиль, амфибрахий или анапест);\n"
    "- рифмуй строки по схеме AABB или ABAB;\n"
    "- избегай повторов одних и тех же слов и оборотов.\n"
    "Пример на тему «маяк»:\n"
    "Горит маяк во мгле ночной,\n"
    "Чтоб каждый шёл за ним домой.\n"
    "А волны бьются о причал,\n"
    "Как будто кто-то их качал."
)


def build_prompt(topic: str):
    """Conversational prompt для TRL / transformers."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Тема: «{topic}»."},
    ]


def extract_poem(text: str) -> str:
    """Достаём стихотворение из ответа модели (убираем обёртки/пояснения)."""
    t = text.strip()
    # отбрасываем распространённые префиксы
    for pref in ("Стихотворение:", "Вот стихотворение:", "Стихи:"):
        if t.lower().startswith(pref.lower()):
            t = t[len(pref):].strip().lstrip("*").strip()
    # убираем markdown-обёртки
    if t.startswith("```"):
        t = t.strip("`").strip()
    # если модель добавила пояснение после стиха — берём блок до пустой строки,
    # где достаточно строк
    blocks = [b.strip() for b in t.split("\n\n") if b.strip()]
    blocks = [b for b in blocks if sum(1 for ln in b.splitlines() if ln.strip()) >= 3]
    if blocks:
        t = blocks[0]
    # маркдаун-звёздочки в строках
    t = "\n".join(ln.strip().strip("*").strip() for ln in t.splitlines())
    t = "\n".join(ln for ln in t.splitlines() if ln.strip())
    return t.strip()
