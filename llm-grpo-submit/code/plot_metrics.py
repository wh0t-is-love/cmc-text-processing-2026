# -*- coding: utf-8 -*-
"""Графики обучения: reward + компоненты, длина, энтропия, KL, доля нулевого std.
Выход: plots/<run>_training.png, plots/<run>_components.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = sys.argv[1] if len(sys.argv) > 1 else "l3_15b_main"
hist = [json.loads(l) for l in open(f"logs/history_{run}.jsonl", encoding="utf-8")]
rwd = [json.loads(l) for l in open(f"logs/reward_{run}.jsonl", encoding="utf-8")]

os_makedirs = __import__("os").makedirs
os_makedirs("plots", exist_ok=True)

h = [r for r in hist if "reward" in r]
steps = [r["step"] for r in h]


def smooth(xs, k=15):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - k)
        out.append(sum(xs[lo:i + 1]) / (i + 1 - lo))
    return out


fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle(f"GRPO обучение: {run}", fontsize=14)
axes[0][0].plot(steps, smooth([r["reward"] for r in h]), color="tab:blue")
axes[0][0].set_title("reward (сглаж.)")
axes[0][1].plot(steps, smooth([r.get("completions/mean_length", 0) for r in h]), color="tab:green")
axes[0][1].set_title("длина генераций (токены)")
axes[0][2].plot(steps, smooth([r.get("entropy", 0) for r in h]), color="tab:orange")
axes[0][2].set_title("энтропия")
axes[1][0].plot(steps, smooth([r.get("kl", 0) for r in h]), color="tab:red")
axes[1][0].set_title("KL к базовой модели")
axes[1][1].plot(steps, smooth([r.get("frac_reward_zero_std", 0) for r in h]), color="tab:purple")
axes[1][1].set_title("доля групп с нулевым std reward")
axes[1][2].plot(steps, smooth([r.get("grad_norm", 0) for r in h]), color="tab:gray")
axes[1][2].set_title("grad norm")
for ax in axes.flat:
    ax.set_xlabel("шаг")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"plots/{run}_training.png", dpi=130)
print("saved plots/%s_training.png" % run)

if rwd:
    cs = [r.get("call", i) for i, r in enumerate(rwd)]
    keys = ["reward", "topic", "coh", "meter", "rhyme", "sense", "flu", "div", "fmt"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in keys:
        if k in rwd[0]:
            ax.plot(cs, smooth([r[k] for r in rwd], 10), label=k)
    ax.set_xlabel("батч генерации")
    ax.set_ylabel("компонента reward")
    ax.set_title(f"Компоненты reward: {run}")
    ax.legend(ncol=2)
    ax.grid(alpha=0.3)
    fig.savefig(f"plots/{run}_components.png", dpi=130)
    print("saved plots/%s_components.png" % run)
