# -*- coding: utf-8 -*-
"""GRPO-обучение Уровня 3: LLM учится писать стихи на заданную тему.

GPU-конфигурация (H100 80GB): bf16, LoRA (по умолчанию) или full fine-tune,
батч из completions с группой GRPO num_generations, KL к базовой модели,
полное логирование компонент reward + метрик тренера в jsonl.

Запуск (на GPU-кластере):
  PYTHONPATH=code nohup ./venv/bin/python -I code/train_grpo.py \
      --model Qwen/Qwen2.5-1.5B-Instruct --out ckpt_l3_main \
      > logs/train_main.log 2>&1 &
"""
import argparse
import json
import os
import sys
import time

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward import PoemReward


class HistoryCallback(TrainerCallback):
    """Логи тренера -> jsonl: reward, entropy, kl, длина генераций, lr."""

    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        logs = {k: (float(v) if isinstance(v, (int, float)) else v)
                for k, v in logs.items()}
        logs["step"] = state.global_step
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(logs, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default="data/train_topics.jsonl")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.04,
                    help="KL-коэффициент к базовой модели (0 = без KL)")
    ap.add_argument("--num-generations", type=int, default=16,
                    help="генераций на промпт (размер группы GRPO)")
    ap.add_argument("--gen-batch", type=int, default=64,
                    help="completions в generation-батче (кратно num_generations)")
    ap.add_argument("--batch", type=int, default=16,
                    help="completions в микро-батче обучения")
    ap.add_argument("--grad-accum", type=int, default=4,
                    help="итого completions/шаг = batch*grad_accum")
    ap.add_argument("--max-completion", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--full", action="store_true", help="полный FT вместо LoRA")
    ap.add_argument("--init-adapter", default=None,
                    help="LoRA-адаптер для продолжения (polish-run)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--num-iterations", type=int, default=1,
                    help="сколько оптимизационных проходов на батч генераций (TRL)")
    ap.add_argument("--rw-topic", type=float, default=0.20)
    ap.add_argument("--rw-meter", type=float, default=0.24)
    ap.add_argument("--rw-rhyme", type=float, default=0.18)
    ap.add_argument("--rw-sense", type=float, default=0.12)
    ap.add_argument("--rw-flu", type=float, default=0.04)
    ap.add_argument("--rw-coh", type=float, default=0.05)
    ap.add_argument("--rw-div", type=float, default=0.09)
    ap.add_argument("--rw-fmt", type=float, default=0.08)
    ap.add_argument("--no-judge", action="store_true", help="без LLM-судьи")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    run = args.run_name

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    ds = Dataset.from_list(rows)
    topics = [r["topic"] for r in rows]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print("init adapter:", args.init_adapter)

    weights = dict(topic=args.rw_topic, meter=args.rw_meter,
                   rhyme=args.rw_rhyme, sense=args.rw_sense, flu=args.rw_flu,
                   coh=args.rw_coh, div=args.rw_div, fmt=args.rw_fmt)
    reward_fn = PoemReward(
        topics,
        log_path=os.path.join(args.log_dir, f"reward_{run}.jsonl"),
        num_generations=args.num_generations,
        calib_path="data/reward_calibration.json",
        lm_model="Qwen/Qwen2.5-0.5B",
        weights=weights,
        with_judge=not args.no_judge,
    )
    reward_fn.accent.warmup()

    peft_cfg = None
    if args.init_adapter:
        peft_cfg = None
    elif not args.full:
        from peft import LoraConfig
        peft_cfg = LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )

    cfg = GRPOConfig(
        output_dir=args.out,
        seed=args.seed,
        run_name=run,
        bf16=True,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        generation_batch_size=args.gen_batch,
        num_generations=args.num_generations,
        num_iterations=args.num_iterations,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=15,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=4,
        save_only_model=True,
        beta=args.beta,
        temperature=args.temperature,
        top_p=1.0,
        max_completion_length=args.max_completion,
        mask_truncated_completions=True,
        log_completions=True,
        num_completions_to_print=2,
        loss_type="dapo",
        report_to=[],
        gradient_checkpointing=True,
    )

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        train_dataset=ds,
        reward_funcs=[reward_fn],
        peft_config=peft_cfg,
        processing_class=tok,
    )
    cb = HistoryCallback(os.path.join(args.log_dir, f"history_{run}.jsonl"))
    trainer.add_callback(cb)

    t0 = time.time()
    try:
        trainer.train(resume_from_checkpoint=True if args.resume else None)
    except BaseException as e:
        import traceback
        with open(os.path.join(args.log_dir, "crash.txt"), "w") as f:
            traceback.print_exc(file=f)
            f.write(f"\nEXC TYPE: {type(e).__name__}\n")
        raise
    trainer.save_model(os.path.join(args.out, "final"))
    print(f"DONE in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
