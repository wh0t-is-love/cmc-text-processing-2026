# -*- coding: utf-8 -*-
"""Подготовка корпуса классической русской поэзии.

Источник: Georgii/russianPoetry (корпус poecor — классика до ~1930-х,
public domain). Корпус нужен для:
  1) калибровки reward (настоящие стихи должны получать высокий балл);
  2) майнинга тем;
  3) юнит-тестов reward.

Выход: data/poems.jsonl  — целые короткие стихотворения (4..24 строки)
        data/quatrains.jsonl — строфы 4 строки (калибровка метра/рифмы)
"""
import csv
import json
import re
import sys
import unicodedata
from collections import Counter

CSV = sys.argv[1] if len(sys.argv) > 1 else "corpus/russianPoetryWithTheme.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data"

CYR = re.compile(r"^[а-яёА-ЯЁ\- ]+$")
BAD_MARKUP = re.compile(r"[<>{}\[\]|_#=]|https?://|www\.|@" )


def norm_line(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = s.replace("ё", "ё").replace("\xa0", " ")
    # типографские кавычки/дефисы к обычным
    s = s.replace("«", '"').replace("»", '"').replace("„", '"').replace("“", '"')
    s = s.replace("—", "-").replace("–", "-").replace("−", "-").replace("‑", "-")
    s = s.replace("…", "...")
    return s.strip()


def ok_line(ln: str) -> bool:
    n = len(ln)
    if not (6 <= n <= 80):
        return False
    letters = [c for c in ln if c.isalpha()]
    if len(letters) < 4:
        return False
    cyr = sum(1 for c in letters if "CYRILLIC" in unicodedata.name(c, ""))
    if cyr / max(1, len(letters)) < 0.95:
        return False
    if BAD_MARKUP.search(ln):
        return False
    words = re.findall(r"[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*", ln)
    if len(words) < 2:
        return False
    # мусорные повторы одного слова
    if max(Counter(w.lower() for w in words).values()) > len(words) * 0.7:
        return False
    return True


def clean_poem(text: str):
    lines = [norm_line(l) for l in text.splitlines()]
    lines = [l for l in lines if l]
    # выбрасываем строки-заголовки (в конце нет пунктуации/все слова с заглавной)
    if len(lines) > 4:
        first = lines[0]
        words = re.findall(r"[а-яёА-ЯЁ]+", first)
        if words and all(w[0].isupper() for w in words) and not re.search(r"[,.!?;:]$", first):
            lines = lines[1:]
    # римские цифры строф и служебные строки
    lines = [l for l in lines if not re.fullmatch(r"[IVXLC]+\.?", l)]
    lines = [l for l in lines if ok_line(l)]
    if len(lines) < 4:
        return None
    poem = "\n".join(lines)
    # слишком длинные слова (транслит/мусор)
    if max((len(w) for w in re.findall(r"[а-яёА-ЯЁ]+", poem)), default=0) > 25:
        return None
    return poem


def stanza_split(lines):
    """Разбиваем на строфы по признаку «строка-предложение заканчивается» + пустых нет.
    В корпусе строфы уже разделены пустыми строками -> эвристика по знакам конца."""
    st, cur = [], []
    for ln in lines:
        cur.append(ln)
        if re.search(r"[.!?…:;]$", ln) and len(cur) >= 4:
            st.append(cur)
            cur = []
    if len(cur) >= 4:
        st.append(cur)
    return st


def main():
    poems, quats = [], []
    seen = set()
    authors = Counter()
    with open(CSV, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            try:
                year = int(float(row.get("date_from") or 0))
            except (TypeError, ValueError):
                year = 0
            text = row.get("text") or ""
            author = (row.get("author") or "").strip()
            if not author or year < 1750 or year > 1930:
                continue
            p = clean_poem(text)
            if not p:
                continue
            key = hash(p)
            if key in seen:
                continue
            seen.add(key)
            authors[author] += 1
            themes = [row.get(f"themes/item/{i}", "") for i in range(4)]
            themes = [t.strip().lower() for t in themes if t and t.strip()]
            poems.append({"author": author, "year": year, "text": p, "themes": themes})
            if 4 <= p.count("\n") + 1 <= 24:
                for st in stanza_split(p.splitlines()):
                    if len(st) in (4,):
                        # строфа с рифмой на концах (грубая проверка: последние 3 буквы)
                        ends = [re.sub(r"[^а-яё]", "", ln.split()[-1].lower()) for ln in st if ln.split()]
                        if len(ends) == 4 and (ends[0][-2:] == ends[1][-2:] or ends[0][-2:] == ends[2][-2:]):
                            quats.append({"author": author, "year": year, "text": "\n".join(st)})

    import os
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/poems.jsonl", "w", encoding="utf-8") as f:
        for p in poems:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(f"{OUT}/quatrains.jsonl", "w", encoding="utf-8") as f:
        for q in quats:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"poems: {len(poems)}, quatrains: {len(quats)}")
    print("top authors:", authors.most_common(25))


if __name__ == "__main__":
    main()
