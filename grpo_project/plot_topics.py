# -*- coding: utf-8 -*-
"""Графики обучения Ур.3 из logs/history_topics.jsonl + покомпонентный reward.

Рисует: суммарную награду, длину ответов, энтропию, KL и компоненты награды
(тема, ритм, рифма, связность, разнообразие, формат). PNG в plots_topics/.

  ./venv/bin/python -I plot_topics.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("plots_topics", exist_ok=True)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def smooth(xs, k=10):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - k + 1)
        out.append(sum(xs[lo:i + 1]) / (i - lo + 1))
    return out


def plot_series(ax, xs, series, ylabel, title):
    for name, ys in series:
        ax.plot(xs, smooth(ys), label=name)
    ax.set_xlabel("шаг GRPO")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()


def main():
    hist = read_jsonl("logs/history_topics.jsonl")
    comp = read_jsonl("logs/reward_log_topics.jsonl")
    if not hist:
        print("logs/history_topics.jsonl пуст — строить нечего")
        return

    steps = [i + 1 for i in range(len(hist))]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    plot_series(axes[0][0], steps,
                [("reward", [h.get("reward", 0) for h in hist])],
                "reward", "Награда (скользящее среднее, окно 10)")
    plot_series(axes[0][1], steps,
                [("длина ответа, токены", [h.get("completions/mean_length", 0) for h in hist])],
                "токены", "Длина ответов")
    plot_series(axes[1][0], steps,
                [("энтропия", [h.get("entropy", 0) for h in hist])],
                "entropy", "Энтропия предсказаний")
    plot_series(axes[1][1], steps,
                [("KL к базовой модели", [h.get("kl", 0) for h in hist])],
                "KL", "KL-дивергенция")
    fig.suptitle("GRPO: стихотворения на тему (Qwen2.5-0.5B + LoRA, CPU)")
    fig.tight_layout()
    fig.savefig("plots_topics/training_curves.png", dpi=140)
    print("plots_topics/training_curves.png")

    if comp:
        fig, ax = plt.subplots(figsize=(10, 5))
        cs = [i + 1 for i in range(len(comp))]
        plot_series(ax, cs,
                    [(k, [c.get(k, 0) for c in comp])
                     for k in ("topic", "rhythm", "rhyme", "coh", "div", "fmt")],
                    "значение компоненты", "Компоненты награды (среднее по группе)")
        fig.tight_layout()
        fig.savefig("plots_topics/reward_components.png", dpi=140)
        print("plots_topics/reward_components.png")


if __name__ == "__main__":
    main()
