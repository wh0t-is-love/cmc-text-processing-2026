# -*- coding: utf-8 -*-
"""Юнит-тесты reward: классика — высокие метр/рифма, проза — низкие,
мусор — околонулевой итог, шаблон — пониженный формат.
"""
import json
import math
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from reward import (PoemReward, bigrams, extract_lines, is_strong,
                    line_meter_score, line_profile, pair_rhyme,
                    phonetic_key, poem_meter, rhyme_score)

PUSHKIN = "Мороз и солнце; день чудесный!\nЕщё ты дремлешь, друг прелестный —\nПора, красавица, проснись:\nОткрой сомкнуты негой взоры\nНавстречу северной Авроры,\nЗвездою севера явись!"
ESENIN = "Нивы сжаты, рощи голы,\nОт воды туман и сырость.\nКолесом за сини горы\nСолнце тихое скатилось."
EXAMPLE = "Горит маяк во мгле ночной,\nЧтоб каждый шёл за ним домой.\nА волны бьются о причал,\nКак будто кто-то их качал."
PROSE = "Сегодня утром я пошёл в магазин и купил хлеб, молоко и яблоки.\nПотом вернулся домой и приготовил завтрак.\nЗа окном светило солнце и пели птицы.\nДень обещал быть тёплым и спокойным."
GARBAGE = "ыыы ыы ыыы ыы\nааа аа ааа аа\nооо оо ооо оо\nууу уу ууу уу"
TEMPLATE = "Василёк на мосте,\nПомни память, вдруг.\nВасилёк на мосте,\nПомни память, вдруг."

TEXTS = [
    ("зимнее утро", PUSHKIN), ("осень", ESENIN), ("маяк", EXAMPLE),
    ("магазин", PROSE), ("мусор", GARBAGE), ("василёк и память", TEMPLATE),
]


def test_extract_lines():
    assert len(extract_lines(EXAMPLE)) == 4
    assert len(extract_lines(PUSHKIN)) == 6


def test_line_profile():
    # ruaccent: '+' НЕПОСРЕДСТВЕННО ПЕРЕД ударной гласной
    # "Гор+ит ма+як во мгле ночн+ой" = горИт маЯк ночнОй
    n, st = line_profile("Гор+ит ма+як во мгле ночн+ой")
    assert n == 8
    assert set(st) == {2, 4, 8}, st
    n, st = line_profile("Н+ивы сж+аты, р+ощи г+олы")
    assert n == 8
    assert set(st) == {1, 3, 5, 7}, st


def test_meter_patterns():
    n, st = line_profile("Гор+ит ма+як во мгле ночн+ой")
    assert line_meter_score(n, st, "iamb") > 0.8, line_meter_score(n, st, "iamb")
    n, st = line_profile("Н+ивы сж+аты, р+ощи г+олы")
    assert line_meter_score(n, st, "trochee") > 0.8
    assert line_meter_score(n, st, "iamb") < line_meter_score(n, st, "trochee")
    # ё всегда ударная: василЁк (слог 3), мостЕ (слог 6)
    n, st = line_profile("Василёк на мост+е")
    assert n == 6
    assert set(st) == {3, 6}, st


def test_rhyme_pairs():
    k1, s1, _w = phonetic_key("Гор+ит ма+як во мгле ночн+ой")
    k2, s2, _w = phonetic_key("Чтоб к+аждый шёл за ним дом+ой")
    assert pair_rhyme(k1, s1, k2, s2) >= 0.85, (k1, k2)
    k3, s3, _w = phonetic_key("А в+олны бьются о прич+ал")
    assert pair_rhyme(k1, s1, k3, s3) < 0.2
    # оглушение: «дуб» ~ «суп»
    ka, sa, _w = phonetic_key("ст+арый дуб")
    kb, sb, _w = phonetic_key("гор+ячий суп")
    assert pair_rhyme(ka, sa, kb, sb) >= 0.85, (ka, kb)


def test_rhyme_scheme():
    acc = ["Гор+ит ма+як во мгле ночн+ой", "Чтоб к+аждый шёл за ним дом+ой",
           "А в+олны бьются о прич+ал", "Как б+удто кт+о-то их кач+ал"]
    r, sch = rhyme_score(acc)
    assert r >= 0.85 and sch == "AABB", (r, sch)
    # грамматическая рифма глаголов ослаблена
    verb_rhyme = ["Он на п+ричале леж+ит", "И на волнах гл+ядит"]
    kv = [phonetic_key(l) for l in verb_rhyme]
    v = pair_rhyme(kv[0][0], kv[0][1], kv[1][0], kv[1][1], kv[0][2], kv[1][2])
    noun_rhyme = ["Гор+ит маяк во мгле ночн+ой", "Чтоб к+аждый шёл за ним дом+ой"]
    kn = [phonetic_key(l) for l in noun_rhyme]
    n_ = pair_rhyme(kn[0][0], kn[0][1], kn[1][0], kn[1][1], kn[0][2], kn[1][2])
    assert v < 0.6 < n_, (v, n_)
    # тавтологическая рифма не считается
    taut = ["Сн+ег лет+ит на звёзд", "Д+ождь ид+ёт на звёзд",
            "В+етер д+ует на звёзд", "С+олнце св+етит на звёзд"]
    rt, _ = rhyme_score(taut)
    assert rt < 0.15, rt
    # салат без глаголов — fmt почти нулевой
    from reward import PoemReward
    salad = ["Луна и весна", "Вокруг и сердца", "Огонь и луна", "Зима и весна"]
    rw = PoemReward.__new__(PoemReward)
    rw._morph = None
    vf = PoemReward.verb_fraction(rw, [salad])
    assert vf[0] <= 0.25, vf


def test_bigrams():
    assert bigrams(TEMPLATE) == bigrams(TEMPLATE)
    assert not (bigrams(EXAMPLE) & bigrams(PROSE))


def test_llm_judge_padding_and_score(monkeypatch):
    """LLM-судья должен использовать left-padding и ожидание оценки 0..9.

    Регрессия на реальный баг: при right-padding logits[:, -1] относится к
    pad-токену, а не к первому токену ответа.
    """
    from reward import LLMJudge

    class Batch(dict):
        def to(self, device):
            return self

    class Tok:
        padding_side = "right"
        pad_token = "<pad>"
        eos_token = "</s>"

        def encode(self, s, add_special_tokens=False):
            return [int(s)]

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            return f"SYS={msgs[0]['content']} USER={msgs[1]['content']} ASSISTANT:"

        def __call__(self, texts, return_tensors=None, padding=None,
                     truncation=None, max_length=None):
            assert padding is True and truncation is True and max_length == 448
            # левый паддинг: короткий текст получает pad слева
            ids = [[0] * 6 + [1] for _ in texts]
            return Batch(input_ids=torch.tensor(ids),
                         attention_mask=torch.ones((len(ids), len(ids[0])),
                                                   dtype=torch.int64))

    class Model:
        call = 0

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **enc):
            n, seq = enc["input_ids"].shape
            vocab = 10
            logits = torch.full((n, seq, vocab), -10.0)
            # каждой строке назначаем свою цифру: 0, 3, 9
            for row, digit in enumerate((0, 3, 9)[self.call:self.call + n]):
                logits[row, -1, digit] = 20.0
            self.call += n
            return SimpleNamespace(logits=logits)

    tok, model = Tok(), Model()
    import transformers
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda name: tok))
    monkeypatch.setattr(
        transformers, "AutoModelForCausalLM",
        SimpleNamespace(from_pretrained=lambda name, dtype: model))
    judge = LLMJudge("mock", device="cpu")
    assert judge.tok.padding_side == "left"
    scores = judge.score(["a", "bb", "ccc"], ["x", "yy", "zzz"], batch=2)
    assert scores == pytest.approx([0.0, 1 / 3, 1.0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda")
def test_full_reward():
    topics = []
    try:
        topics = [json.loads(l)["topic"] for l in open("data/train_topics.jsonl", encoding="utf-8")]
    except FileNotFoundError:
        topics = ["море", "зима", "дорога", "маяк", "письмо", "сад"]
    rw = PoemReward(topics, log_path=None, with_lm=True, num_generations=16)
    d = []
    for topic, txt in TEXTS:
        rw([txt], topic=topic)
        d.append(rw.last_details[0])
        print(topic, "->", {k: d[-1][k] for k in ("reward", "meter", "rhyme", "topic", "flu")})
    pushkin, esenin, example, prose, garbage, template = d
    # классика: высокий метр и рифма
    assert pushkin["meter"] > 0.55 and pushkin["rhyme"] > 0.25, pushkin
    assert esenin["meter"] > 0.55
    assert example["meter"] > 0.6 and example["rhyme"] > 0.7
    # проза: без рифмы
    assert prose["rhyme"] < 0.2
    assert prose["meter"] < 0.55
    # мусор: почти ноль
    assert garbage["reward"] < 0.28
    # шаблон: пониженный формат из-за повторов строк
    assert template["fmt"] < 0.9
    # реальность слов у классики высокая
    assert pushkin["real"] > 0.85
    # тема: правильная тема выше чужой
    assert example["topic"] > garbage["topic"]
