# -*- coding: utf-8 -*-
"""
Стихи на тему: метрики стиха — ядро reward-функции Уровня 3 ДЗ GRPO.

Компоненты (веса в сумме дают 1.0):
  - тема       0.30  контрастивный косинус тема↔стих (multilingual-e5-base):
                     cos(тема, стих) - средний cos к 20 чужим темам
  - ритм       0.30  силлабо-тоника: ямб/хорей/дактиль/амфибрахий/анапест,
                     ударения через ruaccent (модель medium_poetry), ё = ударение
  - рифма      0.20  фонетические ключи от последнего ударного гласного,
                     оглушение конечных согласных, схема AABB или ABAB;
                     множится на (0.25 + 0.75*ритм): «рифма без ритма» не окупается
  - связность  0.10  «каждая строка держит тему»: среднее худшей половины строк
                     по контрастивному косинусу к теме (эмбеддинги e5)
  - разнообразие 0.05 доля биграмм стиха, не повторённых в остальных генерациях группы
  - формат     0.05  ровность длины строк (в слогах, ±1 от медианы)

Ударения и эмбеддинги — тяжёлые модели: грузятся лениво, один раз на процесс.
ruaccent.process_all принимает только строку (на список — TypeError).
"""

import re
from collections import Counter

E5_MODEL = "intfloat/multilingual-e5-base"
VOWELS = set("аеёиоуыэюя")
RU_LETTER = re.compile(r"[а-яё]", re.IGNORECASE)
# слово с ударными метками ruaccent: буквы, '+', дефис
_WORD_RE = re.compile(r"[а-яё\+]+(?:-[а-яё\+]+)*", re.IGNORECASE)
# оглушение конечных звонких согласных: дуб ~ суп
_DEVOICE_RE = re.compile(r"[бвгдджз]+(?=[ьъ]?$)")

# Силлабо-тонические метры: позиция слога (1-индекс) -> сильная?
METERS = {
    "iamb": lambda p: p % 2 == 0,
    "trochee": lambda p: p % 2 == 1,
    "dactyl": lambda p: p % 3 == 1,
    "amphibrach": lambda p: p % 3 == 2,
    "anapest": lambda p: p % 3 == 0,
}

# Контрастные негативы для темы: разнородные «не-темы». Эмбеддинги e5 сжаты
# (косинус всего 0.75-0.86 для любых текстов), поэтому тема оценивается не
# абсолютным косинусом (мусор близок ко всему!), а превышением над средним
# косинусом к негативам. Иначе «ыыы» получало бы 1.0 за тему.
NEG_TOPICS = [
    "бухгалтерский отчёт", "рецепт борща", "расписание электричек", "котёл отопления",
    "инструкция по сборке", "штраф за парковку", "прогноз урожая пшеницы", "футбольный матч",
    "интернет-магазин одежды", "техническое задание", "квартплата", "таможенная декларация",
    "гарантийный талон", "договор аренды", "прайс-лист", "заявление на отпуск",
    "акт сверки", "напольная плитка", "автомобильные шины", "строительный песок",
]

# Калибровки «сырого значения -> балл 0..1» (подогнаны по классике и мусору,
# эмбеддер e5-base: у связанных пар контраст +0.035..+0.083, у чужих <= +0.005)
TOPIC_LO, TOPIC_HI = 0.005, 0.07    # cos(тема, стих) - cos(негативы, стих)
COH_LO, COH_HI = -0.015, 0.012     # то же по строкам: среднее худшей половины
DIV_LO, DIV_HI = 0.55, 0.85       # доля уникальных биграмм

W = {
    "topic": 0.27,
    "rhythm": 0.30,
    "rhyme": 0.20,
    "coh": 0.08,
    "div": 0.10,
    "fmt": 0.05,
}


def _cal(x, lo, hi):
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


# ----------------------------- ударения (ruaccent) -----------------------------

_ACC = None


def accentuate(text):
    """Текст с '+' перед ударной гласной; ё = ударение (без плюса)."""
    global _ACC
    if _ACC is None:
        from ruaccent import RUAccent
        _ACC = RUAccent()
        _ACC.load(omograph_model_size="medium_poetry")
    return _ACC.process_all(text)


def word_stress(word):
    """(число слогов, позиции ударений 0-инд, известны ли ударения).

    Монослоги без метки: позиция 0, known=False (в метре пропускаются —
    односложное слово может встать и на сильную, и на слабую долю).
    """
    low = word.lower()
    core = low.replace("+", "")
    n = sum(1 for ch in core if ch in VOWELS)
    if n == 0:
        return 0, [], False
    if n == 1:
        # монослог: единственная гласная; в метре свободен (known=False),
        # в рифменном ключе — гласная 0
        return n, [0], False
    if "+" in low:
        before = low[:low.index("+")].replace("+", "")
        return n, [sum(1 for ch in before if ch in VOWELS)], True
    if "ё" in core:
        before = core[:core.index("ё")]
        return n, [sum(1 for ch in before if ch in VOWELS)], True
    # ruaccent не пометил многосложное слово: для рифмы берём последнюю гласную
    return n, [n - 1], False


def rhyme_key(word):
    """Фонетический ключ последнего слова строки: от ударной гласной до конца.

    Оглушение конечных звонких (дуб~суп, год~кот), ё в ключе -> о (мёд~лёд).
    """
    low = word.lower()
    core = low.replace("+", "")
    n, pos, _ = word_stress(low)
    if n == 0:
        return None
    # позиция (pos[0]-я по счёту) ударной гласной -> её буквенный индекс;
    # мусорный токен может дать pos[0] за пределами списка (ruaccent ставит
    # '+' после последней гласной, напр. «на+») — ключа нет, слово не рифмуется
    vowel_idx = [i for i, ch in enumerate(core) if ch in VOWELS]
    if not vowel_idx or pos[0] >= len(vowel_idx):
        return None
    key = core[vowel_idx[pos[0]]:]
    key = _DEVOICE_RE.sub(lambda m: m.group(0).translate(str.maketrans("бвгджз", "пфктшс")), key)
    return key.replace("ё", "о")


def line_profile(line_acc):
    """Разбор строки с метками ruaccent -> (n_syl, ударения(1-инд), (ключ, слово)).

    Ударения — только известные (многосложные слова); монослоги свободны.
    Рифменный ключ — от последнего слова строки (кортеж: ключ + само слово
    для штрафа тавтологической рифмы «маяк/маяк»).
    """
    n_syl, stresses, key = 0, [], None
    for w in _WORD_RE.findall(line_acc):
        wn, pos, known = word_stress(w)
        if wn == 0:
            continue
        n_syl += wn
        if known:
            stresses += [n_syl - wn + p + 1 for p in pos]
        key = (rhyme_key(w), w.lower().replace("+", ""))
    return n_syl, stresses, key


def line_rhythm(stresses, n_syl):
    """Лучший из 5 метров: точность (ударения на сильных долях) * полнота схемы.

    Пиррихии (пропущенные сильные доли) допустимы — штраф через recall.
    """
    if not stresses or n_syl < 4:
        return 0.0, None
    best, best_name = 0.0, None
    for name, is_strong in METERS.items():
        hits = [s for s in stresses if is_strong(s)]
        if not hits:
            continue
        # precision^2: ударение на слабой доле сильно портит метр (проза ~0.5-0.6)
        precision = len(hits) / len(stresses)
        # span-recall: покрытые сильные доли между первым и последним ударением
        # (пиррихии в начале/конце строки не штрафуются)
        first, last = min(hits), max(hits)
        expected = sum(1 for p in range(first, last + 1) if is_strong(p))
        recall = len(hits) / max(1, expected)
        # 3+ пропущенных сильных доли подряд — подозрение на прозу (двойной пиррихий
        # ещё допустим, тройной — уже нет)
        idx = [sum(1 for p in range(1, h + 1) if is_strong(p)) for h in hits]
        gaps = [b - a for a, b in zip(idx, idx[1:])]
        long_gap_mult = 0.75 ** sum(max(0, g - 2) for g in gaps)
        # меньше двух ударений — слабое свидетельство метра
        weak_mult = min(1.0, len(hits) / 2)
        score = precision ** 2 * (0.4 + 0.6 * recall) * long_gap_mult * weak_mult
        if score > best:
            best, best_name = score, name
    return best, best_name


# ------------------------------ эмбеддинги (e5) --------------------------------

_E5 = None
_NEG_EMB = None


def _e5():
    global _E5
    if _E5 is None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(E5_MODEL)
        model = AutoModel.from_pretrained(E5_MODEL)
        model.eval()
        _E5 = (tok, model)
    return _E5


def _neg_emb():
    """Эмбеддинги контрастных негативов (кэш на процесс)."""
    global _NEG_EMB
    if _NEG_EMB is None:
        _NEG_EMB = embed(NEG_TOPICS, "query: ")
    return _NEG_EMB


def embed(texts, prefix):
    """Нормализованные mean-pooled эмбеддинги (e5 требует префиксы query:/passage:)."""
    import torch
    tok, model = _e5()
    enc = tok([prefix + t for t in texts], padding=True, truncation=True,
              max_length=256, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).float()
    emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
    return torch.nn.functional.normalize(emb, dim=1)


# ------------------------------- разбор стиха ----------------------------------

def _rhyme_pair(a, b):
    """Рифма двух концов: (ключ, слово). Тавтология «маяк/маяк» — только 0.6."""
    if not a or not b or not a[0] or not b[0]:
        return 0.0
    if a[0] == b[0]:
        return 1.0 if a[1] != b[1] else 0.15
    if a[0][0] == b[0][0]:  # ассонанс: ударный гласный совпадает
        return 0.4
    return 0.0


def poem_rhyme(pairs):
    """Рифменность: лучшая из схем AABB / ABAB по ключам концов строк."""
    if len(pairs) < 2:
        return 0.0
    n2 = len(pairs) - (len(pairs) % 2)
    aabb = [_rhyme_pair(pairs[i], pairs[i + 1]) for i in range(0, n2, 2)]
    abab = []
    for i in range(0, n2, 2):
        if i + 2 < n2:
            abab.append(_rhyme_pair(pairs[i], pairs[i + 2]))
        if i + 3 < n2:
            abab.append(_rhyme_pair(pairs[i + 1], pairs[i + 3]))
    scores = [sum(p) / len(p) for p in (aabb, abab) if p]
    return max(scores) if scores else 0.0


def parse_poem(text):
    """Непустые строки с кириллицей -> (строки, n_исходных, n_мусорных)."""
    raw = [l.strip() for l in str(text).splitlines()]
    lines, junk = [], 0
    for l in raw:
        if not l:
            continue
        if not RU_LETTER.search(l):
            junk += 1
            continue
        lines.append(l)
    return lines, len(raw), junk


def _bigrams(text):
    words = re.findall(r"[а-яё]+", str(text).lower())
    return list(zip(words, words[1:]))


def diversity_scores(texts):
    """Доля биграмм текста, которых нет в остальных текстах группы (0..1).

    Внутригрупповая метрика GRPO: точная копия соседа -> 0, уникальный стих -> 1.
    Одиночный текст без группы -> разнообразие биграмм внутри самого стиха.
    """
    if len(texts) == 1:
        bg = _bigrams(texts[0])
        uniq = len(set(bg)) / len(bg) if bg else 0.0
        return [_cal(uniq, DIV_LO, DIV_HI)]
    all_bg = [set(_bigrams(t)) for t in texts]
    out = []
    for i, bg in enumerate(all_bg):
        others = set().union(*(all_bg[:i] + all_bg[i + 1:]))
        own = _bigrams(texts[i])
        if not own:
            out.append(0.0)
            continue
        uniq = sum(1 for g in own if g not in others) / len(own)
        out.append(_cal(uniq, DIV_LO, DIV_HI))
    return out


# ------------------------------- анализ стиха ----------------------------------

def _reward_parts(comps):
    """Сборка итога из компонентов (gate по числу строк, рифма требует ритм)."""
    if comps["n_lines"] == 0:
        comps["reward"] = 0.0
        return comps
    rhyme_eff = comps["rhyme"] * (0.25 + 0.75 * comps["rhythm"])
    total = (
        W["topic"] * comps["topic"]
        + W["rhythm"] * comps["rhythm"]
        + W["rhyme"] * rhyme_eff
        + W["coh"] * comps["coh"]
        + W["div"] * comps["div"]
        + W["fmt"] * comps["fmt"]
    )
    # повторы внутри стиха (шаблонный коллапс: одинаковые строки/биграммы)
    lines = comps.get("_lines") or []
    if len(lines) >= 2:
        lu = len(set(lines)) / len(lines)
        bg = [g for l in lines for g in _bigrams(l)]
        bu = len(set(bg)) / len(bg) if bg else 1.0
        rep = 0.5 * min(1.0, lu / 0.75) + 0.5 * min(1.0, bu / 0.75)
    else:
        rep = 1.0
    comps["rep"] = round(rep, 4)
    rep_mult = 0.4 + 0.6 * rep
    nl = comps["n_lines"]
    if nl < 4:
        gate = {1: 0.5, 2: 0.75, 3: 0.9}.get(nl, 0.0)
    elif nl <= 12:
        gate = 1.0
    else:
        gate = 0.7
    junk_mult = max(0.5, 1.0 - 0.1 * comps["junk_lines"])
    comps["reward"] = round(total * gate * junk_mult * rep_mult, 4)
    return comps


def _scansion(lines, acc_lines):
    """Ритм, рифма, слоговая ровность по строкам с метками ruaccent."""
    prof = [line_profile(a) for a in acc_lines]
    rhythms, meters, keys, n_syls = [], [], [], []
    for (n, stresses, key), raw in zip(prof, lines):
        # исключаем шумовые «строки»-прелюдии из 1-2 слов: только стихотворные
        if n < 4:
            rhythms.append(0.0)
            meters.append(None)
        else:
            r, m = line_rhythm(stresses, n)
            rhythms.append(r)
            meters.append(m)
        keys.append(key)
        n_syls.append(n)
    rhythm = sum(rhythms) / len(rhythms) if rhythms else 0.0
    ms = [m for m in meters if m]
    if len(ms) > 1:
        cons = Counter(ms).most_common(1)[0][1] / len(ms)
    else:
        cons = 0.6 if ms else 0.0
    rhythm = 0.7 * rhythm + 0.3 * cons

    rhyme = poem_rhyme([k for k in keys if k]) if len(keys) >= 2 else 0.0

    med = sorted(n_syls)[len(n_syls) // 2]
    fmt = sum(1 for s in n_syls if abs(s - med) <= 1) / len(n_syls)
    return rhythm, rhyme, fmt, n_syls


def analyze(text, topic, div=None):
    """Полный анализ одного стихотворения + reward (0..1).

    div — готовая оценка разнообразия от группы GRPO (иначе — биграммы внутри стиха).
    """
    return analyze_batch([text], [topic], divs=None if div is None else [div])[0]


def analyze_batch(texts, topics, group_ids=None, divs=None):
    """Анализ группы генераций (эмбеддинги считаются пакетно, e5-base).

    texts — стихи; topics — тема каждого (в GRPO внутри группы тема одна);
    group_ids — номер группы GRPO на каждый стих (разнообразие считается
    внутри своей группы; None -> внутри самого стиха); divs — готовые оценки.

    Тема: cos(тема, стих) минус средний cos к негативам (у e5 все косинусы
    сжаты в 0.75-0.86, абсолютное значение не различает мусор и текст по теме).
    Связность: то же по строкам, среднее худшей половины — стих «держит тему»
    каждой строкой, а не парой строк со словом из темы.
    """
    import torch

    topics = list(topics) if topics is not None else [None] * len(texts)
    uniq_topics = [t for t in dict.fromkeys(topics) if t]
    topic_emb = {t: e for t, e in zip(uniq_topics, embed(uniq_topics, "query: "))} \
        if uniq_topics else {}
    neg = _neg_emb()

    if divs is None:
        if group_ids is None:
            divs = [diversity_scores([t])[0] for t in texts]
        else:
            divs = [None] * len(texts)
            for gid in dict.fromkeys(group_ids):
                idx = [i for i, g in enumerate(group_ids) if g == gid]
                scores = diversity_scores([texts[i] for i in idx])
                for i, s in zip(idx, scores):
                    divs[i] = s

    # фаза 1: разбор без эмбеддингов
    parsed = []
    for i, text in enumerate(texts):
        lines, _, junk = parse_poem(text)
        acc = accentuate("\n".join(lines)) if lines else ""
        acc_lines = acc.split("\n") if lines else []
        if lines and len(acc_lines) != len(lines):  # ruaccent слил строки
            acc_lines = [accentuate(l) for l in lines]
        comps = {
            "topic": 0.0, "rhythm": 0.0, "rhyme": 0.0, "coh": 0.0,
            "div": divs[i], "fmt": 0.0, "n_lines": len(lines), "junk_lines": junk,
            "_lines": lines,
        }
        if lines:
            rhythm, rhyme, fmt, n_syls = _scansion(lines, acc_lines)
            comps["rhythm"], comps["rhyme"], comps["fmt"] = rhythm, rhyme, fmt
        parsed.append(comps)

    # фаза 2: пакетные эмбеддинги (стих целиком + все строки)
    full_idx = [i for i, c in enumerate(parsed) if c["n_lines"] > 0]
    if full_idx:
        poem_emb = embed(["\n".join(parsed[i]["_lines"]) for i in full_idx], "passage: ")
        all_lines = [l for i in full_idx for l in parsed[i]["_lines"]]
        line_emb = embed(all_lines, "passage: ")
        offsets = {}
        k = 0
        for i in full_idx:
            offsets[i] = k
            k += len(parsed[i]["_lines"])
        neg_poem = poem_emb @ neg.T                       # (n_poems, n_neg)
        neg_line = line_emb @ neg.T                        # (n_lines, n_neg)
        for j, i in enumerate(full_idx):
            t = topics[i]
            if t not in topic_emb:
                parsed[i]["coh"] = 1.0                      # тема не задана — мерить нечем
                continue
            q = topic_emb[t]
            ct = float(poem_emb[j] @ q) - float(neg_poem[j].mean())
            parsed[i]["topic"] = _cal(ct, TOPIC_LO, TOPIC_HI)
            lo, n = offsets[i], parsed[i]["n_lines"]
            le = line_emb[lo:lo + n]
            cl = (le @ q) - neg_line[lo:lo + n].mean(1)
            weak = cl.sort().values[: max(1, n // 2)]
            parsed[i]["coh"] = _cal(float(weak.mean()), COH_LO, COH_HI) if n >= 2 else 1.0

    results = []
    for c in parsed:
        _reward_parts(c)          # rep считается по _lines — до очистки
        c.pop("_lines", None)
        results.append(c)
    return results
