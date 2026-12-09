# -*- coding: utf-8 -*-
"""Генерация промптов для задачи «числовые стихотворения» (Уровень 1).

Вход модели: набор чисел, которые обязаны войти в стихотворение.
Выход: стихотворение из чисел (ритм + рифма при чтении вслух).
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from num_poetry import CLASSIC_NUMBERS

SYSTEM_PROMPT = (
    "Ты — поэт, который пишет стихотворения только из чисел. Числа читаются "
    "по-русски вслух: 140 = «сто сорок», 17 = «семнадцать», 501 = «пятьсот один», "
    "01 = «ноль один». Стихотворение звучит ритмично и рифмуется, когда ударения "
    "идут через один слог, а числа на концах пар строк срифмованы. Пример:\n"
    "17 30 48\n"
    "140 10 01\n"
    "126 138\n"
    "140 3 501\n"
    "Правила: 4-8 строк по 1-6 чисел в строке, числа от 0 до 999, все заданные "
    "числа обязательно входят в стихотворение, рифмуй чётные строки с нечётными "
    "(схема ABAB или AABB). Ответ — только стихотворение из чисел, без слов и пояснений."
)

USER_TMPL = "Напиши стихотворение из чисел, обязательно включив числа: {nums}."


def sample_numbers(rng, exclude=frozenset()):
    """k чисел: в основном двузначные/трёхзначные, иногда однозначные."""
    k = rng.randint(4, 7)
    nums = set()
    while len(nums) < k:
        v = rng.randint(1, 9) if rng.random() < 0.25 else rng.randint(10, 999)
        if v not in exclude:
            nums.add(v)
    out = list(nums)
    rng.shuffle(out)
    return out


def make_row(rng, exclude=frozenset()):
    nums = sample_numbers(rng, exclude)
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TMPL.format(nums=", ".join(map(str, nums)))},
        ],
        "numbers": nums,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2500)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    # тест не должен требовать числа из примера в системном промпте
    classic = frozenset(CLASSIC_NUMBERS)

    test = [make_row(rng, exclude=classic) for _ in range(args.n_test)]
    train = [make_row(rng) for _ in range(args.n_train)]

    for name, rows in (("test", test), ("train", train)):
        path = os.path.join(args.out_dir, f"{name}_prompts.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{path}: {len(rows)} промптов")


if __name__ == "__main__":
    main()
