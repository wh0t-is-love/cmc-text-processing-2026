# -*- coding: utf-8 -*-
"""Юнит-тесты poem_text: ритм/рифма на классике (Пушкин/Есенин/Чуковский),
проза и мусор — низко; фонетика рифм, метры, тема эмбеддингами.

Прогон (vm-shared): ./venv/bin/python -I -m pytest test_poem_text.py -x -q
"""

import sys
from collections import Counter

import pytest

sys.path.insert(0, ".")
from poem_text import (
    W, METERS, analyze, analyze_batch, diversity_scores, embed, line_profile,
    line_rhythm, parse_poem, rhyme_key, word_stress, accentuate, _rhyme_pair,
)

# ---- классика (короткие цитаты для калибровки метрик) ----

# Пушкин, «Евгений Онегин» — ямб, ABAB
PUSHKIN = (
    "Мой дядя самых честных правил,\n"
    "Когда не в шутку занемог,\n"
    "Он уважать себя заставил\n"
    "И лучше выдумать не мог."
)

# Пушкин, «Зимнее утро» — ямб, про зиму/утро
PUSHKIN_WINTER = (
    "Мороз и солнце; день чудесный!\n"
    "Еще ты дремлешь, друг прелестный —\n"
    "Пора, красавица, проснись:\n"
    "Открой сомкнуты негой взоры\n"
    "Навстречу северной Авроры,\n"
    "Звездою севера явись!"
)

# Есенин, «Берёза» — хорей, про зиму
ESENIN = (
    "Белая берёза\n"
    "Под моим окном\n"
    "Принакрылась снегом,\n"
    "Точно серебром."
)

# Чуковский, «Муха-Цокотуха» — дольник с дактильными строками, AABB
CHUKOVSKY = (
    "Муха по полю пошла,\n"
    "Муха денежку нашла.\n"
    "Пошла муха на базар\n"
    "И купила самовар."
)

PROSE = (
    "GRPO — метод обучения языковых моделей с подкреплением.\n"
    "Награда вычисляется по каждой генерации.\n"
    "Группа генераций сравнивается между собой.\n"
    "Так модель учится писать лучше."
)

JUNK = "ыыы лор ???\n123 456\n...\n!!!!!"

MY_POEM = (
    "Горит маяк во мгле ночной,\n"
    "Чтоб каждый шёл за ним домой.\n"
    "А волны бьются о причал,\n"
    "Как будто кто-то их качал."
)


# ------------------------------- базовый разбор --------------------------------

def test_parse_poem():
    lines, raw, junk = parse_poem("строка один\n\nстрока два\n123\n   \n!!!")
    assert len(lines) == 2 and raw == 6 and junk == 2  # "123" и "!!!"; пустая — не мусор


def test_word_stress():
    # д+ядя: 2 слога, ударение на 1-й гласной (0-индекс)
    n, pos, known = word_stress("д+ядя")
    assert (n, pos, known) == (2, [0], True)
    # ё = ударение
    n, pos, known = word_stress("берёза")
    assert (n, pos[0], known) == (3, 1, True)
    # монослог без метки: known=False
    n, pos, known = word_stress("как")
    assert (n, pos, known) == (1, [0], False)


def test_rhyme_tavto():
    # тавтологическая рифма «дом/дом» хуже настоящей «ком/дом» (v2: жёстче —
    # шаблонный коллапс «василёк на мосте / василёк на мосте» не должен окупаться)
    assert _rhyme_pair(("ом", "ком"), ("ом", "дом")) == 1.0
    assert _rhyme_pair(("ом", "дом"), ("ом", "дом")) == 0.15
    assert _rhyme_pair(("ом", "ком"), ("ам", "там")) == 0.0


def test_rhyme_keys():
    assert rhyme_key("ночн+ой") == rhyme_key("дом+ой")       # точная мужская
    assert rhyme_key("дуб") == rhyme_key("суп")              # оглушение б -> п
    assert rhyme_key("занемог") == rhyme_key("мог")           # г -> к
    assert rhyme_key("принакр+ылась") != rhyme_key("серебр+ом")
    assert rhyme_key("мёд") == rhyme_key("лёд")              # ё -> о
    # ударение не на последней гласной
    assert rhyme_key("заст+авил") == rhyme_key("пр+авил")


def test_line_rhythm_iamb():
    n, stresses, _ = line_profile(accentuate("Мой дядя самых честных правил"))
    r, m = line_rhythm(stresses, n)
    assert m == "iamb" and r > 0.8


def test_line_rhythm_prose():
    n, stresses, _ = line_profile(accentuate("Группа генераций сравнивается между собой"))
    r, _ = line_rhythm(stresses, n)
    assert r < 0.4


# ------------------------------- классика vs мусор -----------------------------

def test_pushkin_rhythm_rhyme():
    s = analyze(PUSHKIN, "дядя")
    assert s["rhythm"] > 0.7, s
    assert s["rhyme"] > 0.8, s
    assert s["n_lines"] == 4


def test_esenin_rhythm_rhyme():
    s = analyze(ESENIN, "берёза")
    assert s["rhythm"] > 0.6, s
    assert s["rhyme"] >= 0.5, s


def test_chukovsky_rhythm_rhyme():
    s = analyze(CHUKOVSKY, "муха")
    assert s["rhythm"] > 0.5, s
    assert s["rhyme"] > 0.8, s


def test_prose_low():
    # проза: отдельные строки случайно метричны, но размер скачет и рифмы нет
    # (разделение с Пушкиным ~0.97: 0.41 против 0.97)
    s = analyze(PROSE, "обучение моделей")
    assert s["rhythm"] < 0.5, s
    assert s["rhyme"] < 0.2, s


def test_junk_low():
    # кириллический мусор одной строкой: тема не при чем, ритм пустой,
    # рифмы нет; гейт за 1 строку ополовинивает
    s = analyze(JUNK, "маяк")
    assert s["n_lines"] == 1, s
    assert s["topic"] < 0.1, s
    assert s["reward"] < 0.25, s


def test_my_poem_high():
    # пример из системного промпта: чистый ямб, точные рифмы AABB, весь о маяке
    s = analyze(MY_POEM, "маяк")
    assert s["rhythm"] > 0.7, s
    assert s["rhyme"] > 0.9, s
    assert s["reward"] > 0.6, s


def test_format_gate():
    one_line = analyze("Одна-единственная строка стиха", "строка")
    assert one_line["n_lines"] == 1
    assert one_line["reward"] < 0.5  # гейт 0.5 за <4 строк


# ----------------------------------- тема -------------------------------------

def test_topic_embedding():
    # зимнее стихотворение ближе к теме «зима», чем к теме «маяк»
    s_winter = analyze(PUSHKIN_WINTER, "зима")
    s_far = analyze(PUSHKIN_WINTER, "старый маяк")
    assert s_winter["topic"] > s_far["topic"] + 0.1, (s_winter, s_far)
    # про берёзу — тема берёза/зима
    s = analyze(ESENIN, "берёза")
    assert s["topic"] > 0.3, s


def test_coherence():
    # связность = «каждая строка держит тему»: у Онегина с темой «дядя»
    # строки семантически тянутся к теме, у набора случайных строк — нет
    good = analyze(PUSHKIN, "дядя")["coh"]
    bad = analyze("Велосипед в тумане\nЗабытый поезд спит\nТри апельсина в тишине\n"
                  "Мятная прохлада", "слон")["coh"]
    assert good > bad, (good, bad)


# ------------------------------ разнообразие -----------------------------------

def test_diversity_copy_penalized():
    texts = [MY_POEM, MY_POEM, MY_POEM]
    divs = diversity_scores(texts)
    assert all(d < 0.2 for d in divs), divs
    varied = [PUSHKIN, ESENIN, CHUKOVSKY, MY_POEM]
    divs = diversity_scores(varied)
    assert all(d > 0.6 for d in divs), divs


def test_analyze_batch_consistent():
    solo = analyze(MY_POEM, "маяк")
    batch = analyze_batch([MY_POEM], ["маяк"])[0]
    for k in ("topic", "rhythm", "rhyme", "coh", "fmt", "reward"):
        assert abs(solo[k] - batch[k]) < 1e-4, (k, solo[k], batch[k])


def test_weights_sum():
    assert abs(sum(W.values()) - 1.0) < 1e-9
