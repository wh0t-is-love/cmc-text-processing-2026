# -*- coding: utf-8 -*-
"""
Числовая поэзия: произношение чисел по-русски + метрики стиха (ядро reward-функции).

Все метрики считаются программно из таблицы произношения чисел 0..999:
  - слоги каждого числа при прочтении вслух;
  - позиции ударений внутри числа;
  - рифменный ключ = от последнего ударного гласного до конца числа.

Формат чисел в стихотворении: "0".."999" без ведущих нулей, плюс двузначные
с ведущим нулём "01".."09" (читается «ноль один» ... «ноль девять») и "00".
"""

import itertools
import re
from collections import Counter

VOWELS = set("аеёиоуыэюя")
PUNCT = ",.;:!?«»\"'()[]{}/|*+—–"

# Атомарные числительные: int -> [(слог, ударный?), ...]
# Ударение как в нормативном чтении числа вслух (составные числа сохраняют
# ударение каждой части, что и слышно при чтении: «сто́ со́рок де́сять ноль оди́н»).
WORDS = {
    # единицы
    0: [("ноль", True)],
    1: [("о", False), ("дин", True)],
    2: [("два", True)],
    3: [("три", True)],
    4: [("че", True), ("ты", False), ("ре", False)],
    5: [("пять", True)],
    6: [("шесть", True)],
    7: [("семь", True)],
    8: [("во", True), ("семь", False)],
    9: [("де", True), ("вять", False)],
    # 11-19 (ударение на «-надцать»)
    11: [("о", False), ("дин", True), ("на", False), ("дцать", False)],
    12: [("две", False), ("над", True), ("цать", False)],
    13: [("три", False), ("над", True), ("цать", False)],
    14: [("че", False), ("тыр", True), ("на", False), ("дцать", False)],
    15: [("пят", False), ("над", True), ("цать", False)],
    16: [("шест", False), ("над", True), ("цать", False)],
    17: [("сем", False), ("над", True), ("цать", False)],
    18: [("во", False), ("сем", True), ("над", False), ("цать", False)],
    19: [("де", False), ("вят", True), ("над", False), ("цать", False)],
    # десятки
    10: [("де", True), ("сять", False)],
    20: [("два", True), ("дцать", False)],
    30: [("три", True), ("дцать", False)],
    40: [("со", True), ("рок", False)],
    50: [("пять", False), ("де", False), ("сят", True)],
    60: [("шесть", False), ("де", False), ("сят", True)],
    70: [("семь", False), ("де", True), ("сят", False)],
    80: [("во", True), ("семь", False), ("де", True), ("сят", False)],
    90: [("де", True), ("вя", False), ("но", True), ("сто", False)],
    # сотни
    100: [("сто", True)],
    200: [("две", True), ("сти", False)],
    300: [("три", False), ("ста", True)],
    400: [("че", False), ("ты", True), ("ре", False), ("ста", False)],
    500: [("пять", False), ("сот", True)],
    600: [("шесть", False), ("сот", True)],
    700: [("семь", False), ("сот", True)],
    800: [("во", True), ("семь", False), ("сот", True)],
    900: [("де", True), ("вять", False), ("сот", True)],
}


def _parts(n):
    """Разложение числа на атомарные числительные: 121 -> [100, 20, 1]."""
    if n < 20:
        return [n]
    if n < 100:
        tens = n // 10 * 10
        return [tens] + ([n % 10] if n % 10 else [])
    out = [n // 100 * 100]
    rest = n % 100
    if rest:
        out += _parts(rest)
    return out


def clean_token(tok):
    """Обрезает пунктуацию по краям токена."""
    return tok.strip(PUNCT).strip()


def valid_token(tok):
    """Токен — допустимое «число» из стихотворения?"""
    t = clean_token(tok)
    if not t or not t.isdigit():
        return False
    if len(t) > 3 or (len(t) >= 2 and t[0] == "0" and len(t) != 2):
        return False
    return int(t) <= 999


def token_value(tok):
    """Числовое значение токена ('01' == 1)."""
    t = clean_token(tok)
    return int(t)


def token_syls(tok):
    """Слоги токена: [(слог, ударный?), ...]. Токен должен быть валиден."""
    t = clean_token(tok)
    if len(t) >= 2 and t[0] == "0":
        syls = list(WORDS[0])
        syls += list(WORDS[0]) if t[1] == "0" else list(WORDS[int(t[1])])
        return syls
    return number_syls(int(t))


def number_syls(n):
    """Слоги числа 0..999 (без ведущих нулей)."""
    out = []
    for p in _parts(n):
        out += list(WORDS[p])
    return out


def rhyme_key(syls):
    """Рифменный ключ: последний ударный слог -> (гласный + всё, что после него)."""
    idx = max(i for i, (_, st) in enumerate(syls) if st)
    syl = syls[idx][0]
    vi = next(i for i, ch in enumerate(syl) if ch in VOWELS)
    tail = syl[vi:]
    for s, _ in syls[idx + 1:]:
        tail += s
    return tail


def line_profile(tokens):
    """Профиль строки: (число слогов, позиции ударений (1-индекс), рифменный ключ)."""
    syls = []
    for t in tokens:
        syls += token_syls(t)
    n = len(syls)
    stresses = [i + 1 for i, (_, st) in enumerate(syls) if st]
    key = rhyme_key(syls) if syls else ""
    return n, stresses, key


def _interpretation_score(stresses, k):
    """Доля интервалов, равных моде, при отбрасывании k ударений.

    Читатель стиха сглаживает редкие «записки» (сдвинутые ударения у соседних
    слов), поэтому лучшая интерпретация ищется по вариантам с 0-2 отброшенными
    ударами (за каждое отброшенное — штраф).
    """
    pc = stresses
    d = [b - a for a, b in zip(pc, pc[1:])]
    if not d:
        return 0.0, None
    m, cnt = Counter(d).most_common(1)[0]
    frac = cnt / len(d)
    if m > 3:      # редкие удары — звучит как проза
        frac *= 0.3
    elif m == 1:   # сплошные ударения — «пулемётная» речь
        frac *= 0.5
    if len(pc) == 2 and m >= 2:  # два удара ещё не задают ритм
        frac *= 0.7
    frac -= 0.05 * k
    return frac, m


def line_rhythm(stresses):
    """Ритмичность строки: лучший вариант прочтения (0..1, mode интервала)."""
    if len(stresses) <= 1:
        return 0.2, None
    best = (0.0, None)
    seen = set()
    max_drop = max(1, len(stresses) // 3)
    for k in (0, 1, 2):
        if len(stresses) - k < 2 or k > max_drop:
            break
        for sub in itertools.combinations(stresses, len(stresses) - k):
            if sub in seen:
                continue
            seen.add(sub)
            sc, m = _interpretation_score(sub, k)
            if sc > best[0]:
                best = (sc, m)
    return best


def parse_poem(text):
    """Разбор вывода модели.

    Возвращает (lines, junk_lines, n_bad_tokens):
      lines      — список строк-списков валидных чисел;
      junk_lines — «словесные» строки (пояснения, проза);
      n_bad_tokens — невалидные токены внутри числовых строк.
    """
    lines, junk, bad = [], 0, 0
    for raw in text.replace("\r", "").split("\n"):
        toks = raw.strip().split()
        if not toks:
            continue
        good = [clean_token(t) for t in toks if valid_token(t)]
        if good and len(good) * 2 >= len(toks):
            bad += len(toks) - len(good)
            lines.append(good)
        else:
            junk += 1
    return lines[:12], junk, bad


def _rhyme_pair(a, b):
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a[0] == b[0]:  # ассонанс: ударный гласный совпадает
        return 0.4
    return 0.0


def poem_rhyme(keys):
    """Рифменность: лучшая из схем AABB / ABAB по ключам концов строк."""
    if len(keys) < 2:
        return 0.0
    n2 = len(keys) - (len(keys) % 2)
    aabb = [_rhyme_pair(keys[i], keys[i + 1]) for i in range(0, n2, 2)]
    abab = []
    for i in range(0, n2, 2):
        if i + 2 < n2:
            abab.append(_rhyme_pair(keys[i], keys[i + 2]))
        if i + 3 < n2:
            abab.append(_rhyme_pair(keys[i + 1], keys[i + 3]))
    scores = [sum(p) / len(p) for p in (aabb, abab) if p]
    return max(scores) if scores else 0.0


# Веса компонент вознаграждения (сумма = 1.0; разнообразие — отдельный множитель)
W = {
    "cov": 0.32,        # покрытие заданных чисел
    "cov_bonus": 0.05,  # бонус за покрытие всех
    "rhythm": 0.27,     # регулярность межударных интервалов
    "rhyme": 0.21,      # рифма концов строк (AABB или ABAB)
    "line_len": 0.10,   # ровность длины строк (в слогах, ±1 от медианы)
    "fmt": 0.05,        # аккуратность токенов (без мусора)
}


def analyze(text, required):
    """Полный анализ стихотворения из чисел + суммарный reward (0..1).

    required — список обязательных чисел (int).
    """
    lines, junk, bad = parse_poem(text)
    comps = {
        "cov": 0.0, "cov_all": 0.0, "rhythm": 0.0, "rhyme": 0.0,
        "line_len": 0.0, "diversity": 0.0, "fmt": 1.0, "n_lines": len(lines),
    }
    if not lines:
        comps["reward"] = 0.0
        return comps

    all_vals = [token_value(t) for line in lines for t in line]
    req = set(required or [])
    covered = len(req & set(all_vals))
    comps["cov"] = covered / len(req) if req else 1.0
    comps["cov_all"] = 1.0 if comps["cov"] == 1.0 else 0.0

    # ритм по строкам + согласованность моды интервала между строками
    rhythms, modes = [], []
    prof = []
    for line in lines:
        n_syl, stresses, key = line_profile(line)
        prof.append((n_syl, key))
        r, m = line_rhythm(stresses)
        rhythms.append(r)
        modes.append(m)
    comps["rhythm"] = 0.7 * (sum(rhythms) / len(rhythms))
    ms = [m for m in modes if m]
    if ms:
        top = Counter(ms).most_common(1)[0]
        cons = top[1] / len(ms) if len(ms) > 1 else 0.6
        comps["rhythm"] += 0.3 * cons

    # рифма
    keys = [k for _, k in prof]
    comps["rhyme"] = poem_rhyme(keys)

    # ровность длины строк (в слогах): доля в пределах ±1 от медианы
    n_syls = [n for n, _ in prof]
    med = sorted(n_syls)[len(n_syls) // 2]
    comps["line_len"] = sum(1 for s in n_syls if abs(s - med) <= 1) / len(n_syls)

    # разнообразие: доля уникальных чисел (спам одним числом не должен окупаться)
    uniq_frac = len(set(all_vals)) / len(all_vals)
    comps["diversity"] = uniq_frac
    rep_mult = 0.4 + 0.6 * min(1.0, uniq_frac * 1.2)

    # аккуратность: доля валидных токенов
    comps["fmt"] = len(all_vals) / (len(all_vals) + bad)

    total = (
        W["cov"] * comps["cov"]
        + W["cov_bonus"] * comps["cov_all"]
        + W["rhythm"] * comps["rhythm"]
        + W["rhyme"] * comps["rhyme"]
        + W["line_len"] * comps["line_len"]
        + W["fmt"] * comps["fmt"]
    )

    # штрафы-множители
    junk_mult = max(0.5, 1.0 - 0.15 * junk)                 # словесный мусор
    nl = len(lines)
    if nl < 4:
        lines_mult = {1: 0.5, 2: 0.75, 3: 0.9}.get(nl, 0.5)
    elif nl <= 8:
        lines_mult = 1.0
    elif nl <= 10:
        lines_mult = 0.9
    else:
        lines_mult = 0.7
    comps["reward"] = round(total * junk_mult * lines_mult * rep_mult, 4)
    comps["junk_lines"] = junk
    return comps


CLASSIC = "17 30 48\n140 10 01\n126 138\n140 3 501"
CLASSIC_NUMBERS = [17, 30, 48, 140, 10, 1, 126, 138, 501]
