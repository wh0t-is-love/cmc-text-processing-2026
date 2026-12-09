# -*- coding: utf-8 -*-
"""GRPO-обучение: учим LLM писать числовые стихотворения (Уровень 1).

CPU-конфигурация (vm-shared, 8 ядер, без GPU): модель Qwen2.5-0.5B-Instruct
+ LoRA, fp32, короткие генерации. Вознаграждение — num_poetry.analyze().

Запуск (см. CLAUDE.md зоны):
  nohup nice -n 15 ./venv/bin/python -I train_grpo.py --resume > logs/run.log 2>&1 &
"""

import argparse
import json
import os
import sys

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from num_poetry import analyze


class HistoryCallback(TrainerCallback):
    """Все логи тренера -> jsonl (награда, длина, KL, энтропия и пр.)."""

    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            logs = {k: (float(v) if isinstance(v, (int, float)) else v)
                    for k, v in logs.items()}
            with open(self.path, "a") as f:
                f.write(json.dumps(logs, ensure_ascii=False) + "\n")


class PoemReward:
    """Reward-функция: анализирует генерации, пишет покомпонентную статистику."""

    def __init__(self, log_path):
        self.f = open(log_path, "a", 1)
        self.n = 0

    def __call__(self, completions, numbers=None, **kwargs):
        self.n += 1
        rewards, stats = [], []
        for comp, nums in zip(completions, numbers or []):
            text = comp[-1]["content"] if isinstance(comp, list) else str(comp)
            s = analyze(text, nums)
            rewards.append(s["reward"])
            stats.append(s)
        keys = ("reward", "cov", "rhythm", "rhyme", "line_len", "diversity", "n_lines")
        mean = {k: sum(s.get(k, 0) for s in stats) / len(stats) for k in keys}
        self.f.write(json.dumps(
            {"call": self.n, "n_comp": len(completions),
             **{k: round(v, 4) for k, v in mean.items()}}, ensure_ascii=False) + "\n")
        return rewards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="data/train_prompts.jsonl")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--max-steps", type=int, default=350)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.02,
                    help="KL-коэффициент к базовой модели (0 = без KL)")
    ap.add_argument("--num-generations", type=int, default=8,
                    help="генераций на промпт (размер группы GRPO)")
    ap.add_argument("--batch", type=int, default=4,
                    help="completions в микро-батче (CPU-память)")
    ap.add_argument("--grad-accum", type=int, default=4,
                    help="итого completions/шаг = batch * grad_accum")
    ap.add_argument("--max-completion", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 8)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    rows = [json.loads(l) for l in open(args.data)]
    ds = Dataset.from_list(rows)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)

    peft_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    cfg = GRPOConfig(
        output_dir=args.out,
        seed=args.seed,
        bf16=False,  # CPU-обучение: fp32 (bf16 требует GPU в transformers)
        use_cpu=True,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        logging_steps=1,
        save_steps=25,
        save_total_limit=12,
        beta=args.beta,
        temperature=args.temperature,
        max_completion_length=args.max_completion,
        mask_truncated_completions=True,
        log_completions=True,
        num_completions_to_print=1,
        report_to=[],
    )

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        reward_funcs=[PoemReward(os.path.join(args.log_dir, "reward_log.jsonl"))],
        peft_config=peft_cfg,
        processing_class=tok,
        callbacks=[HistoryCallback(os.path.join(args.log_dir, "history.jsonl"))],
    )

    trainer.train(resume_from_checkpoint=True if args.resume else None)
    trainer.save_model(os.path.join(args.out, "final"))
    print("DONE")


if __name__ == "__main__":
    main()
