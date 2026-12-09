# -*- coding: utf-8 -*-
"""Юнит-тесты num_poetry: произношение, рифмы, ритм, классический пример."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from num_poetry import (
    analyze, line_profile, line_rhythm, number_syls, parse_poem,
    poem_rhyme, rhyme_key, token_syls, valid_token, CLASSIC, CLASSIC_NUMBERS,
)


def syl(n):
    """(число слогов, позиции ударений) для числа."""
    s = number_syls(n)
    return len(s), [i + 1 for i, (_, st) in enumerate(s) if st]


def test_pron_numbers():
    # (число, слоги, ударения)
    cases = [
        (1, 2, [2]),            # о-ДИН
        (8, 2, [1]),            # ВО-семь
        (10, 2, [1]),           # ДЕ-сять
        (11, 4, [2]),           # о-ДИН-на-дцать
        (14, 4, [2]),           # че-ТЫР-на-дцать
        (17, 3, [2]),           # сем-НА-дцать
        (20, 2, [1]),           # ДВА-дцать
        (40, 2, [1]),           # СО-рок
        (50, 3, [3]),           # пять-де-СЯТ
        (70, 3, [2]),           # семь-ДЕ-сят
        (90, 4, [1, 3]),        # ДЕ-вя-НО-сто
        (100, 1, [1]),          # СТО
        (300, 2, [2]),          # три-СТА
        (400, 4, [2]),          # че-ТЫ-ре-ста
        (800, 3, [1, 3]),       # ВО-семь-СОТ
        (126, 4, [1, 2, 4]),    # СТО ДВА-дцать ШЕСТЬ
        (140, 3, [1, 2]),       # СТО СО-рок
        (501, 4, [2, 4]),       # пять-СОТ о-ДИН
    ]
    for n, n_syl, stresses in cases:
        got_syl, got_st = syl(n)
        assert got_syl == n_syl, (n, got_syl, n_syl)
        assert got_st == stresses, (n, got_st, stresses)


def test_rhyme_keys():
    assert rhyme_key(number_syls(48)) == "осемь"
    assert rhyme_key(number_syls(138)) == "осемь"      # сорок восемь ~ сто тридцать восемь
    assert rhyme_key(number_syls(1)) == "ин"
    assert rhyme_key(number_syls(501)) == "ин"         # пятьсот один ~ один
    assert rhyme_key(token_syls("01")) == "ин"          # ноль один
    assert rhyme_key(number_syls(40)) == "орок"
    assert rhyme_key(number_syls(500)) == "от"         # пять-СОТ
    assert rhyme_key(number_syls(800)) == "от"         # восемь-СОТ
    assert rhyme_key(number_syls(8)) != rhyme_key(number_syls(800))


def test_classic_poem():
    comps = analyze(CLASSIC, CLASSIC_NUMBERS)
    assert comps["cov"] == 1.0
    assert comps["rhyme"] == 1.0, comps            # восемь/восемь, один/один (ABAB)
    assert comps["rhythm"] >= 0.9, comps          # сглаженные интервалы ударов
    assert comps["line_len"] == 1.0, comps        # 9/8/9/8 слогов — в пределах ±1
    assert comps["reward"] >= 0.85, comps


def test_rhythm_lines():
    # идеальный ямб: ударения через один слог
    assert line_rhythm([2, 4, 6, 8])[0] == 1.0
    # хорей с запуском: 1,2,4,6,8 -> сглаживается до 2,4,6,8
    assert line_rhythm([1, 2, 4, 6, 8])[0] > 0.9
    # хаос: 1,3,4,9
    assert line_rhythm([1, 3, 4, 9])[0] < 0.6


def test_parse_poem():
    lines, junk, bad = parse_poem("Вот стихотворение:\n17 30 48\nтекст\n140, 10, 01\n\n")
    assert lines == [["17", "30", "48"], ["140", "10", "01"]]
    assert junk == 2
    assert bad == 0
    # невалидные токены внутри строки считаются, но не ломают разбор
    lines, junk, bad = parse_poem("17 30 48 x\n140 10")
    assert bad == 1


def test_valid_token():
    assert valid_token("17") and valid_token("01") and valid_token("00")
    assert valid_token("999")
    assert not valid_token("1000")
    assert not valid_token("017")
    assert not valid_token("abc")
    assert valid_token("17,")
    assert not valid_token("-5")


def test_missing_numbers_punished():
    text = "40 40 40 40\n40 40 40 40\n40 40 40 40\n40 40 40 40"
    comps = analyze(text, [17, 30, 48])
    assert comps["cov"] == 0.0
    assert comps["diversity"] < 0.2
    assert comps["reward"] < 0.5


def test_garbage_low_reward():
    comps = analyze("просто текст без чисел", [17, 30])
    assert comps["reward"] == 0.0


def test_short_poem_discount():
    one_line = analyze("17 30 48", [17, 30, 48])
    four_lines = analyze("17 30 48\n140 10 01\n126 138\n140 3 501", [17, 30, 48])
    assert four_lines["reward"] > one_line["reward"]


def test_rhyme_schemes():
    # AABB
    assert poem_rhyme(["ин", "ин", "осемь", "осемь"]) == 1.0
    # ABAB
    assert poem_rhyme(["осемь", "ин", "осемь", "ин"]) == 1.0
    # нет рифмы
    assert poem_rhyme(["орок", "осемь", "от", "сто"]) < 0.5


def test_line_profile():
    n, st, key = line_profile(["140", "10", "01"])
    assert n == 8, n          # сто сорок(3) + десять(2) + ноль один(3)
    assert st == [1, 2, 4, 6, 8], st
    assert key == "ин"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"OK {fn.__name__}")
    print(f"{len(fns)} tests passed")
